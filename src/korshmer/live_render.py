import contextlib
import threading
import weakref
from concurrent.futures import Future

import numpy as np

from korshmer.audio_processing.stem_session import clip_layers
from korshmer.audio_processors import (
    CC_CHORUS_SEND,
    CC_EXPRESSION,
    CC_REVERB_SEND,
    CC_VOLUME,
    DRUM_CHANNEL,
    EXPRESSION_EVENT,
    PITCH_BEND_CENTER,
    RENDER_SAMPLE_RATE,
    RENDER_TARGET_RMS_DB,
    TAIL_SECONDS,
    _played_events,
    _prepared_events,
    _SharedSynth,
    effect_sends,
    limited_render,
    read_soundfont_kits,
)

LIVE_GAIN_DB = 16.0
MAX_LEVEL_CHANGE_DB = 24.0
START_SECONDS = 0.2
STUDIO_GLUE = (-18.0, 2.0, 10.0, 120.0)
STUDIO_MAKEUP_DB = 2.8
STUDIO_ROOM = (0.25, 0.12, 150.0)
STUDIO_WARMTH = ((180.0, 1.5), (9000.0, -1.5))


class StudioSound:
    def __init__(self, rate):
        from pedalboard import (
            Compressor,
            Gain,
            HighpassFilter,
            HighShelfFilter,
            LowShelfFilter,
            Pedalboard,
            Reverb,
        )

        threshold, ratio, attack, release = STUDIO_GLUE
        size, self.wet, cut_hz = STUDIO_ROOM
        (low_hz, low_db), (high_hz, high_db) = STUDIO_WARMTH
        self.rate = int(rate)
        self.board = Pedalboard(
            [
                Compressor(
                    threshold_db=threshold,
                    ratio=ratio,
                    attack_ms=attack,
                    release_ms=release,
                ),
                LowShelfFilter(cutoff_frequency_hz=low_hz, gain_db=low_db),
                HighShelfFilter(cutoff_frequency_hz=high_hz, gain_db=high_db),
                Gain(gain_db=STUDIO_MAKEUP_DB),
            ]
        )
        self.room = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=cut_hz),
                Reverb(room_size=size, wet_level=1.0, dry_level=0.0),
            ]
        )

    def process(self, left, right):
        stereo = np.stack([left, right]).astype(np.float32)
        out = self.board.process(stereo, self.rate, reset=False)
        out = out + self.wet * self.room.process(out, self.rate, reset=False)
        return out[0], out[1]


CHANNELS = 2
PROBE_HOLD_SECONDS = 0.6
PROBE_TAIL_SECONDS = 0.6
PROBE_VELOCITIES = (127, 96, 64, 32)
PROBE_PITCH_SHARES = (10, 50, 90)
PROBE_POWER_SECONDS = 0.05
PROBE_CACHE_SIZE = 256
SILENT_POWER = 1e-20
CC_FULL = 127
CC_DEFAULT_VOLUME = 100
CONTROL_POWER_EXPONENT = 4.0
DRUM_BANK = 128
_probes: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


PROBE_DECAY_FROM = 0.5


class NoteProbe:
    def __init__(self, loudest, pitches, energies, rate):
        power = np.mean(np.asarray(loudest, np.float64) ** 2, axis=1)
        self.rate = rate
        self.hold = min(int(PROBE_HOLD_SECONDS * rate), power.shape[0])
        self.energy = np.concatenate([[0.0], np.cumsum(power)])
        window = max(1, int(PROBE_POWER_SECONDS * rate))
        self.power = np.convolve(power, np.ones(window) / window, mode="same")
        held = max(float(self.power[max(self.hold - 1, 0)]), SILENT_POWER)
        released = float(self.energy[-1] - self.energy[self.hold])
        self.release = released / held
        early = max(float(self.power[int(PROBE_DECAY_FROM * self.hold)]), held)
        span = self.hold - int(PROBE_DECAY_FROM * self.hold)
        self.decay = max(0.0, np.log(early / held) / max(span, 1))
        energies = np.maximum(np.asarray(energies, np.float64), SILENT_POWER)
        middle = len(pitches) // 2
        self.pitches = np.asarray(pitches, np.float64)
        self.velocities = np.log(np.array(PROBE_VELOCITIES[::-1], np.float64))
        self.shares = np.log(energies[:, ::-1] / energies[middle, 0])

    def _share(self, velocity, pitch):
        at_velocity = np.array(
            [
                np.interp(np.log(max(velocity, 1)), self.velocities, row)
                for row in self.shares
            ]
        )
        if self.pitches.size == 1:
            return float(at_velocity[0])
        return float(np.interp(pitch, self.pitches, at_velocity))

    def note_energy(self, seconds, velocity=PROBE_VELOCITIES[0], pitch=None):
        frames = max(0, int(seconds * self.rate))
        inside = min(frames, self.hold)
        at = float(self.power[max(inside - 1, 0)]) if inside else 0.0
        energy = float(self.energy[inside])
        if frames > self.hold:
            extra = frames - self.hold
            if self.decay > 0:
                fading = np.exp(-self.decay * extra)
                energy += at * (1.0 - fading) / (1.0 - np.exp(-self.decay))
                at *= fading
            else:
                energy += extra * at
        energy += at * self.release
        middle = self.pitches[len(self.pitches) // 2]
        share = self._share(velocity, middle if pitch is None else pitch)
        return energy * float(np.exp(share))


class _ChannelLog:
    def __init__(self, fs):
        self._fs = fs
        self.sounds = {}
        self.volumes = {}

    def program_select(self, channel, sfid, bank, program):
        self.sounds[channel] = (bank, program)
        return self._fs.program_select(channel, sfid, bank, program)

    def cc(self, channel, number, value):
        if number == CC_VOLUME:
            self.volumes[channel] = value
        return self._fs.cc(channel, number, value)

    def __getattr__(self, name):
        return getattr(self._fs, name)


def control_power(value, full=CC_FULL):
    return (max(float(value), 0.0) / full) ** CONTROL_POWER_EXPONENT


def _probe_audio(synth, sound, pitch, velocity):
    fs, sfid, _ = synth
    bank, program = sound
    is_drum = bank == DRUM_BANK
    channel = DRUM_CHANNEL if is_drum else 0
    fs.program_select(channel, sfid, bank, program)
    reverb, chorus = effect_sends(program, is_drum)
    fs.cc(channel, CC_REVERB_SEND, reverb)
    fs.cc(channel, CC_CHORUS_SEND, chorus)
    fs.cc(channel, CC_VOLUME, CC_DEFAULT_VOLUME)
    fs.cc(channel, CC_EXPRESSION, CC_FULL)
    fs.pitch_bend(channel, PITCH_BEND_CENTER)
    events = [
        (0.0, "noteon", channel, pitch, velocity, 0),
        (PROBE_HOLD_SECONDS, "noteoff", channel, pitch, 0, 0),
    ]
    return _played_events(
        fs, events, RENDER_SAMPLE_RATE, tail_seconds=PROBE_TAIL_SECONDS
    )


def _make_probe(synth, sound, pitches):
    grid = [
        [
            _probe_audio(synth, sound, pitch, velocity)
            for velocity in PROBE_VELOCITIES
        ]
        for pitch in pitches
    ]
    if any(take is None or not len(take) for row in grid for take in row):
        return None
    energies = [
        [float(np.sum(np.square(take, dtype=np.float64))) for take in row]
        for row in grid
    ]
    loudest = grid[len(pitches) // 2][0]
    return NoteProbe(loudest, pitches, energies, RENDER_SAMPLE_RATE)


def _remembered(fs, key, make):
    known = _probes.setdefault(fs, {})
    if key in known:
        return known[key], False
    if len(known) >= PROBE_CACHE_SIZE:
        known.clear()
    known[key] = make()
    return known[key], True


def played_notes(events):
    expression = {}
    sounding = {}
    notes = []
    for time, kind, channel, value, velocity, note_id in events:
        if kind == EXPRESSION_EVENT:
            for held in sounding.values():
                if held[0] == channel:
                    held[5] += (time - held[4]) * expression.get(channel, 1.0)
                    held[4] = time
            expression[channel] = control_power(value)
        elif kind == "noteon":
            sounding[note_id] = [channel, value, velocity, time, time, 0.0]
        elif kind == "noteoff" and note_id in sounding:
            channel, pitch, velocity, start, last, weight = sounding.pop(
                note_id
            )
            level = expression.get(channel, 1.0)
            weight += (time - last) * level
            length = time - start
            share = weight / length if length > 0 else level
            notes.append((channel, pitch, velocity, length, share))
    return notes


def _channel_parts(notes, sounds):
    parts = {}
    for note in notes:
        sound = sounds.get(note[0])
        if sound is not None:
            parts.setdefault((note[0], sound), []).append(note)
    for (_, sound), found in parts.items():
        if sound[0] == DRUM_BANK:
            by_pitch = {}
            for note in found:
                by_pitch.setdefault(note[1], []).append(note)
            for pitch, group in sorted(by_pitch.items()):
                yield sound, (pitch,), group
            continue
        heard = np.array([note[1] for note in found])
        pitches = sorted(
            {int(round(np.percentile(heard, s))) for s in PROBE_PITCH_SHARES}
        )
        yield sound, tuple(pitches), found


def prepared_with_power(synth, instruments, bpm, synth_key):
    fs, sfid, kits = synth
    log = _ChannelLog(fs)
    events = _prepared_events(log, sfid, instruments, bpm, kits)
    if events is None:
        return None, 0.0
    notes = played_notes(events)
    total = 0.0
    probed = False
    for sound, pitches, group in _channel_parts(notes, log.sounds):
        probe, made = _remembered(
            fs,
            (synth_key, sound, pitches),
            lambda sound=sound, pitches=pitches: _make_probe(
                synth, sound, pitches
            ),
        )
        probed = probed or made
        if probe is None:
            continue
        for channel, pitch, velocity, length, share in group:
            volume = log.volumes.get(channel, CC_DEFAULT_VOLUME)
            total += (
                probe.note_energy(length, velocity, pitch)
                * share
                * control_power(volume, CC_DEFAULT_VOLUME)
            )
    if probed:
        events = _prepared_events(fs, sfid, instruments, bpm, kits)
    return events, total


def notes_gain_db(energy, frames):
    if frames <= 0 or energy <= 0:
        return LIVE_GAIN_DB
    level = 10.0 * np.log10(max(energy / frames, SILENT_POWER))
    gain = RENDER_TARGET_RMS_DB - level
    return float(
        np.clip(
            gain,
            LIVE_GAIN_DB - MAX_LEVEL_CHANGE_DB,
            LIVE_GAIN_DB + MAX_LEVEL_CHANGE_DB,
        )
    )


class LiveSynth:
    def __init__(self):
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._key = None
        self._future = None

    def preload(self, fluid_dir, sf3_path, sample_rate=RENDER_SAMPLE_RATE):
        key = (str(fluid_dir), str(sf3_path), int(sample_rate))
        with self._lock:
            if self._key == key and self._future is not None:
                return self._future
            earlier = self._future
            self._key = key
            self._future = _in_background(
                _loaded_synth, fluid_dir, sample_rate, sf3_path
            )
            future = self._future
        if earlier is not None:
            _close_when_done(earlier)
        return future

    @contextlib.contextmanager
    def using(self, fluid_dir, sf3_path, sample_rate=RENDER_SAMPLE_RATE):
        shared, kits = self.preload(fluid_dir, sf3_path, sample_rate).result()
        with self._render_lock, shared.pass_synth() as synth:
            yield synth, shared.sfid, kits

    def release(self):
        with self._lock:
            earlier, self._future, self._key = self._future, None, None
        if earlier is not None:
            _close_when_done(earlier)


def _in_background(function, *args):
    future = Future()

    def run():
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(function(*args))
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=run, name="live-synth").start()
    return future


def _loaded_synth(fluid_dir, sample_rate, sf3_path):
    shared = _SharedSynth(fluid_dir, sample_rate, sf3_path)
    with shared.pass_synth():
        pass
    return shared, read_soundfont_kits(sf3_path)


def _close_when_done(future):
    def close(done):
        if done.cancelled() or done.exception() is not None:
            return
        done.result()[0].close()

    future.add_done_callback(close)


LIVE_SYNTH = LiveSynth()


class LiveRender:
    def __init__(self, midi, bpm, clips=(), sample_rate=RENDER_SAMPLE_RATE):
        self.instruments = [
            inst for inst in getattr(midi, "instruments", ()) if inst.notes
        ]
        self.bpm = float(bpm)
        self.clips = list(clips or ())
        self.sample_rate = int(sample_rate)
        self.audio = None
        self.rendered = 0
        self.gain_db = LIVE_GAIN_DB

    def run(
        self,
        synth,
        fluid_dir,
        sf3_path,
        stop_callback=None,
        on_start=None,
    ):
        rate = self.sample_rate
        layers = clip_layers(self.clips, rate)
        clips_end = max(
            (offset + len(data) for offset, data in layers), default=0
        )
        if not self.instruments:
            self._allocate(clips_end, layers)
            self._finish(0, on_start, started=False)
            return self.audio if len(self.audio) else None
        with synth.using(fluid_dir, sf3_path, rate) as (fs, sfid, kits):
            if sfid == -1:
                raise RuntimeError(f"Could not load SoundFont: {sf3_path}")
            events, energy = prepared_with_power(
                (fs, sfid, kits),
                self.instruments,
                self.bpm,
                (str(sf3_path), rate),
            )
            notes_end = 0
            if events is not None:
                notes_end = int(events[-1][0] * rate) + int(TAIL_SECONDS * rate)
            self._allocate(max(notes_end, clips_end), layers)
            if events is None:
                self._finish(0, on_start, started=False)
                return self.audio if len(self.audio) else None
            self.gain_db = notes_gain_db(energy, notes_end)
            gain = np.float32(10 ** (self.gain_db / 20.0))
            start_frames = min(int(START_SECONDS * rate), len(self.audio))
            started = False
            studio = StudioSound(rate)

            def on_chunk(at, left, right):
                nonlocal started
                stop = min(at + len(left), len(self.audio))
                if stop <= at:
                    return
                region = self.audio[at:stop]
                left, right = studio.process(left * gain, right * gain)
                region[:, 0] += left[: stop - at]
                region[:, 1] += right[: stop - at]
                limited_render(region)
                self.rendered = stop
                if not started and stop >= start_frames:
                    started = True
                    if on_start is not None:
                        on_start()

            played = _played_events(fs, events, rate, stop_callback, on_chunk)
        if played is None:
            return None
        self._finish(self.rendered, on_start, started)
        return self.audio

    def _allocate(self, frames, layers):
        self.audio = np.zeros((frames, CHANNELS), np.float32)
        for offset, data in layers:
            end = min(offset + len(data), frames)
            if end > offset:
                self.audio[offset:end] += data[: end - offset]

    def _finish(self, rendered, on_start, started):
        limited_render(self.audio[rendered:])
        self.rendered = len(self.audio)
        if not started and on_start is not None and len(self.audio):
            on_start()
