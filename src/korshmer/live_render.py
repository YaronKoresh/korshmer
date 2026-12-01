import contextlib
import threading
from concurrent.futures import Future

import numpy as np

from korshmer.audio_processing.stem_session import clip_layers
from korshmer.audio_processors import (
    RENDER_SAMPLE_RATE,
    TAIL_SECONDS,
    _played_events,
    _prepared_events,
    _SharedSynth,
    limited_render,
    read_soundfont_kits,
)

LIVE_GAIN_DB = 16.0
START_SECONDS = 0.2
CHANNELS = 2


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
            events = _prepared_events(
                fs, sfid, self.instruments, self.bpm, kits
            )
            notes_end = 0
            if events is not None:
                notes_end = int(events[-1][0] * rate) + int(TAIL_SECONDS * rate)
            self._allocate(max(notes_end, clips_end), layers)
            if events is None:
                self._finish(0, on_start, started=False)
                return self.audio if len(self.audio) else None
            gain = np.float32(10 ** (LIVE_GAIN_DB / 20.0))
            start_frames = min(int(START_SECONDS * rate), len(self.audio))
            started = False

            def on_chunk(at, left, right):
                nonlocal started
                stop = min(at + len(left), len(self.audio))
                if stop <= at:
                    return
                region = self.audio[at:stop]
                region[:, 0] += left[: stop - at] * gain
                region[:, 1] += right[: stop - at] * gain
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
