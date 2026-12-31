import logging
import os
from dataclasses import dataclass, replace

import numpy as np
import pretty_midi

from korshmer.audio_processing import mashup
from korshmer.processing import spectra

logger = logging.getLogger(__name__)

DRUMS, BASS, CHORDS = "drums", "bass", "chords"
LAYERS = (DRUMS, BASS, CHORDS)
LISTEN_RATE = 22050
LISTEN_FFT = 2048
LISTEN_HOP = 512
LISTEN_BARS = 64
HIT_MARGIN = 2.0
BASS_HZ = (35.0, 180.0)
CHORD_HZ = (350.0, 3000.0)
TICK_HZ = (2000.0, 11025.0)
THIN_BASS_DB = -37.0
THIN_CHORDS_DB = -38.0
THIN_KICK_DB = -39.0
THIN_TICK_DB = -37.0
EMPTY_DB = -30.0
FAINT_MUSIC_LU = 12.0
FILL_BARS = 4
THIN_SHARE = 0.5
PHRASE_BARS = 8
LAYER_UNDER_LU = {DRUMS: 4.0, BASS: 5.0, CHORDS: 4.5}
FULL_MUSIC_DB = -18.0
PROGRAMS = {BASS: 33, CHORDS: 4}
NAMES = {DRUMS: "Mashup Drums", BASS: "Mashup Bass", CHORDS: "Mashup Chords"}
KICK, SNARE, CLOSED_HAT, OPEN_HAT, CRASH = 36, 38, 42, 46, 49
BASS_LOWEST = 28
CHORD_LOWEST = 55
VOICE_RESTS_DB = 20.0
FILL_BEATS = 1.0
TURNS = ("scratch", "stutter", "scratch", "roll", "gate", "scratch", "flip")
SONG_FILL_FROM = 8


@dataclass(frozen=True)
class Block:
    first: int
    bars: int
    kind: str
    layers: frozenset
    lift: float = 0.0


@dataclass(frozen=True)
class Backing:
    audio: np.ndarray
    notes: pretty_midi.PrettyMIDI | None = None
    blocks: tuple = ()
    scratches: int = 0
    glitches: int = 0

    def report(self):
        return {
            "bars": sum(block.bars for block in self.blocks),
            "layers": [
                layer
                for layer in LAYERS
                if any(layer in block.layers for block in self.blocks)
            ],
            "scratches": self.scratches,
            "glitches": self.glitches,
        }


def _bar_db(audio, bar):
    count = len(audio) // bar
    whole = np.asarray(audio[: count * bar], dtype=np.float64)
    return mashup._db(np.mean(whole.reshape(count, -1) ** 2, axis=1))


def _band_db(spectrum, band, bars, bar):
    hz = np.arange(len(spectrum)) * LISTEN_RATE / LISTEN_FFT
    rows = (hz >= band[0]) & (hz < band[1])
    power = np.sum(spectrum[rows] ** 2, axis=0) / 2
    frames = bar * LISTEN_RATE / mashup.SAMPLE_RATE / LISTEN_HOP
    edges = (np.arange(bars + 1) * frames).astype(int)
    return mashup._db(
        np.asarray(
            [
                np.mean(power[a : max(a + 1, b)])
                for a, b in zip(edges[:-1], edges[1:], strict=True)
            ]
        )
    )


def thin_bars(music, bar):
    step = LISTEN_BARS * bar
    heard = [
        _thin_stretch(music[first : first + step], bar)
        for first in range(0, len(music) // bar * bar, step)
    ]
    return {
        layer: np.concatenate([part[layer] for part in heard])
        for layer in LAYERS
    }


def _thin_stretch(music, bar):
    import librosa

    level = _bar_db(music, bar)
    mono = librosa.resample(
        mashup._mono(music),
        orig_sr=mashup.SAMPLE_RATE,
        target_sr=LISTEN_RATE,
    )
    heard = np.abs(
        librosa.stft(mono, n_fft=LISTEN_FFT, hop_length=LISTEN_HOP)
    ) / (LISTEN_FFT / 2 * np.sqrt(0.75))
    held, hits = spectra.hpss(heard, margin=HIT_MARGIN)
    bars = len(level)
    empty = level < EMPTY_DB
    kick = _band_db(hits, BASS_HZ, bars, bar) < THIN_KICK_DB
    tick = _band_db(hits, TICK_HZ, bars, bar) < THIN_TICK_DB
    return {
        DRUMS: empty | (kick & tick),
        BASS: empty | (_band_db(held, BASS_HZ, bars, bar) < THIN_BASS_DB),
        CHORDS: empty | (_band_db(held, CHORD_HZ, bars, bar) < THIN_CHORDS_DB),
    }


def faint_music(track):
    if not (track.has_vocal and track.has_music):
        return False
    voice = mashup.lufs(mashup.vocal_of(track))
    return mashup.lufs(mashup.music_of(track)) < voice - FAINT_MUSIC_LU


def blocks_to_fill(parts, thin):
    blocks = []
    at = 0
    for part in parts:
        for first in range(at, at + part.bars, FILL_BARS):
            bars = min(FILL_BARS, at + part.bars - first)
            layers = frozenset(
                layer
                for layer in LAYERS
                if np.mean(thin[layer][first : first + bars]) >= THIN_SHARE
            )
            if layers:
                blocks.append(Block(first, bars, part.kind, layers, part.lift))
        at += part.bars
    return blocks


def _key_triads(home):
    major, minor = (4, 7), (3, 7)
    steps = ((0, major), (2, minor), (4, minor), (5, major), (7, major))
    return tuple(
        frozenset((home + root + step) % 12 for step in (0, *shape))
        for root, shape in (*steps, (9, minor))
    )


def _root_of(triad):
    return next(
        note
        for note in triad
        if (note + 7) % 12 in triad
        and ((note + 4) % 12 in triad or (note + 3) % 12 in triad)
    )


def chords_of(parts, tracks, home, own_music):
    chords = []
    for part in parts:
        inside = _key_triads((home + part.key) % 12)
        for step in range(part.bars):
            sources = [(part.music, part.music_bar + step)]
            if part.vocal is not None:
                sung = (part.vocal, part.vocal_bar + step)
                if own_music[len(chords)]:
                    sources.append(sung)
                else:
                    sources.insert(0, sung)
            chosen = None
            for index, bar in sources:
                track = tracks[index]
                if not 0 <= bar < len(track.tones):
                    continue
                if not np.any(track.tones[bar]):
                    continue
                moved = (
                    mashup.voice_shift(part, tracks)
                    if index == part.vocal and bar != part.music_bar + step
                    else track.shift + part.key
                )
                tone = np.roll(track.tones[bar], moved)
                chosen = max(
                    inside,
                    key=lambda triad, tone=tone: sum(
                        tone[note] for note in triad
                    ),
                )
                break
            if chosen is None:
                chosen = (
                    chords[-1]
                    if chords
                    else frozenset((home + step) % 12 for step in (0, 4, 7))
                )
            chords.append(chosen)
    return chords


def _drum_bar(add, block, number, bar_beats):
    full = block.kind == "chorus"
    if number == 0 and full:
        add(CRASH, 0.0, 92)
    for count in range(bar_beats):
        off_beat = count % 2 if bar_beats % 2 == 0 else count > 0
        add(SNARE if off_beat else KICK, count, 104 if off_beat else 112)
        add(CLOSED_HAT, count, 78)
        opens = full and count == bar_beats - 1
        add(OPEN_HAT if opens else CLOSED_HAT, count + 0.5, 62)
    if bar_beats >= 4:
        add(KICK, bar_beats / 2 + 0.5, 88)
    if number == block.bars - 1:
        for step, velocity in ((0.25, 70), (0.5, 84), (0.75, 98)):
            add(SNARE, bar_beats - 1 + step, velocity)


def _bass_bar(add, block, chord, following, bar_beats):
    root = BASS_LOWEST + (_root_of(chord) - BASS_LOWEST) % 12
    if block.kind == "chorus":
        for step in range(2 * bar_beats):
            add(root, step / 2, 0.42, 104 if step % 2 == 0 else 88)
        return
    add(root, 0.0, 1.4, 104)
    if bar_beats > 2:
        add(root, bar_beats / 2 + 0.5, bar_beats / 2 - 1.1, 94)
    target = BASS_LOWEST + (_root_of(following) - BASS_LOWEST) % 12
    if target != root:
        fifth = root + 7
        add(fifth, bar_beats - 0.5, 0.45, 86)


def _chord_bar(add, block, chord, bar_beats):
    pitches = [CHORD_LOWEST + (note - CHORD_LOWEST) % 12 for note in chord]
    if block.kind == "chorus":
        hits = [(0.0, 1.4, 92), (1.5, 0.9, 80)]
        if bar_beats >= 4:
            hits.append((2.5, bar_beats - 2.6, 86))
    else:
        hits = [(0.0, bar_beats - 0.1, 82)]
    for pitch in sorted(pitches):
        for start, length, velocity in hits:
            add(pitch, start, length, velocity)


def write_notes(blocks, chords, bpm, bar_beats):
    beat = 60.0 / bpm
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    midi.time_signature_changes.append(
        pretty_midi.TimeSignature(bar_beats, 4, 0.0)
    )
    tracks = {
        layer: pretty_midi.Instrument(
            PROGRAMS.get(layer, 0), layer == DRUMS, NAMES[layer]
        )
        for layer in LAYERS
    }

    def writer(layer, bar):
        def add(pitch, start, length, velocity):
            at = (bar * bar_beats + start) * beat
            tracks[layer].notes.append(
                pretty_midi.Note(velocity, pitch, at, at + length * beat)
            )

        return add

    for block in blocks:
        for number in range(block.bars):
            bar = block.first + number
            chord = chords[bar]
            following = chords[min(bar + 1, len(chords) - 1)]
            if DRUMS in block.layers:
                hit = writer(DRUMS, bar)
                _drum_bar(
                    lambda pitch, start, velocity, hit=hit: hit(
                        pitch, start, 0.2, velocity
                    ),
                    block,
                    number,
                    bar_beats,
                )
            if BASS in block.layers:
                _bass_bar(writer(BASS, bar), block, chord, following, bar_beats)
            if CHORDS in block.layers:
                _chord_bar(writer(CHORDS, bar), block, chord, bar_beats)
    midi.instruments = [track for track in tracks.values() if track.notes]
    return midi


def play(notes, bpm, total):
    from korshmer.audio_processors import render_each_instrument
    from korshmer.constants import FLUID_DIR, SF3_PATH

    if not notes.instruments or not os.path.exists(SF3_PATH):
        return None
    heard = render_each_instrument(
        notes.instruments, str(FLUID_DIR), str(SF3_PATH), bpm
    )
    layer_of = {name: layer for layer, name in NAMES.items()}
    out = np.zeros((total, 2), dtype=np.float32)
    for instrument, audio in zip(notes.instruments, heard or (), strict=False):
        if audio is None:
            continue
        audio = mashup._take(audio, 0, total)
        level = mashup.lufs(audio)
        if level <= mashup.QUIET_LUFS:
            continue
        wanted = mashup.MUSIC_LUFS - LAYER_UNDER_LU[layer_of[instrument.name]]
        out += audio * np.float32(10 ** ((wanted - level) / 20))
    return out if np.any(out) else None


def mixed_in(music, played, blocks, bar, beat):
    out = music + played
    gains = np.ones(len(music) // bar + 1)
    for block in blocks:
        here = slice(block.first * bar, (block.first + block.bars) * bar)
        full = FULL_MUSIC_DB + block.lift
        full += mashup.PART_LIFT_DB.get(block.kind, 0.0)
        most = max(10 ** (full / 20), mashup._rms(music[here]))
        level = mashup._rms(out[here])
        if level > most:
            gains[block.first : block.first + block.bars] = most / level
    curve = np.repeat(gains, bar)[: len(music)]
    glide = max(1, int(beat / 2))
    for edge in range(bar, len(music) - glide, bar):
        before, after = gains[edge // bar - 1], gains[edge // bar]
        if before != after:
            curve[edge - glide : edge] = np.linspace(before, after, glide)
    return (out * curve[:, None]).astype(np.float32)


def turn_spots(blocks, parts):
    filled = {
        block.first + number for block in blocks for number in range(block.bars)
    }
    starts = []
    at = 0
    for part in parts:
        starts.append(at)
        at += part.bars
    taken = {
        starts[number]
        for number in (*mashup.builds_of(parts), *mashup.scratches_of(parts))
    }
    spots = []
    run = 0
    for bar in range(at):
        run = run + 1 if bar in filled else 0
        ends = run and (run % PHRASE_BARS == 0 or bar + 1 not in filled)
        if ends and run >= FILL_BARS and bar + 1 < at and bar + 1 not in taken:
            spots.append(bar + 1)
    return spots


def phrase_spots(parts, vocal, bar, beat):
    lands = set()
    at = 0
    before = None
    for number, part in enumerate(parts):
        moved = number in mashup.scratches_of(parts)
        if moved or (part.stage == "peak" and before != "peak"):
            lands.add(at)
        before = part.stage
        at += part.bars
    loud = mashup.part_level_db(vocal)
    length = int(FILL_BEATS * beat)
    spots = []
    for line in range(SONG_FILL_FROM, at, FILL_BARS):
        here = vocal[line * bar - length : line * bar]
        rests = mashup._power_db(here) < loud - VOICE_RESTS_DB
        if line not in lands and (rests or line % PHRASE_BARS == 0):
            spots.append(line)
    return spots


def _voice_to_scratch(vocal, at, length, bar):
    from_here = max(length, at - FILL_BARS * bar)
    starts = range(from_here, at - 2 * length + 1, length)
    best = max(
        starts,
        key=lambda start: mashup._rms(vocal[start : start + length]),
        default=None,
    )
    if best is None or not np.any(vocal[best : best + length]):
        return None
    return vocal[best - length : best + length]


def with_turns(music, vocal, spots, bar, beat):
    from korshmer.audio_processing import clip_versions

    out = music.copy()
    length = int(FILL_BEATS * beat)
    edge = int(mashup.BUILD_EDGE_S * mashup.SAMPLE_RATE)
    loud = mashup.part_level_db(vocal)
    made = {"scratch": 0, "glitch": 0}
    for number, spot in enumerate(spots):
        at = spot * bar
        here = slice(at - length, at)
        level = mashup._rms(music[here])
        kind = TURNS[number % len(TURNS)]
        rests = mashup._power_db(vocal[here]) < loud - VOICE_RESTS_DB
        record = _voice_to_scratch(vocal, at, length, bar)
        if record is None and at >= 3 * length:
            record = music[at - 3 * length : at - length]
        if kind == "scratch" and rests and record is not None:
            out[here] += mashup.scratch_cue(record, length, level, number)
            made["scratch"] += 1
            continue
        kind = "stutter" if kind == "scratch" else kind
        effect = getattr(clip_versions, f"_{kind}")
        piece = effect(
            music,
            at - length,
            length,
            mashup.SAMPLE_RATE,
            {
                "beat": max(1, int(beat)),
                "downbeat": at - bar,
                "amount": mashup.BUILD_ROLL_AMOUNT,
                "rng": np.random.default_rng(spot),
            },
        )
        piece = piece * (level / (mashup._rms(piece) + 1e-9))
        mix = np.ones(length, dtype=np.float32)
        mix[:edge] = np.linspace(0.0, 1.0, edge)
        mix[-edge:] = np.linspace(1.0, 0.0, edge)
        out[here] = music[here] * (1.0 - mix[:, None]) + piece * mix[:, None]
        made["glitch"] += 1
    return out, made


def fill(parts, stems, music, vocal, bar):
    backing = _with_layers(parts, stems, music, bar)
    spots = sorted(
        {
            *turn_spots(backing.blocks, parts),
            *phrase_spots(parts, vocal, bar, stems.beat),
        }
    )
    out, made = with_turns(backing.audio, vocal, spots, bar, stems.beat)
    return replace(
        backing, audio=out, scratches=made["scratch"], glitches=made["glitch"]
    )


def _with_layers(parts, stems, music, bar):
    thin = thin_bars(music, bar)
    faint = {
        index: faint_music(stems.tracks[index])
        for index in {part.music for part in parts}
    }
    lost = np.concatenate([[faint[part.music]] * part.bars for part in parts])
    thin = {layer: bars | lost for layer, bars in thin.items()}
    blocks = blocks_to_fill(parts, thin)
    if not blocks:
        return Backing(music)
    tracks = stems.tracks
    home = (mashup.home_class(tracks[0].song) + tracks[0].shift) % 12
    chords = chords_of(parts, tracks, home, ~thin[CHORDS])
    notes = write_notes(blocks, chords, stems.bpm, stems.bar_beats)
    played = play(notes, stems.bpm, len(music))
    if played is None:
        logger.warning("Weak mashup parts stay as they are: no sound to add")
        return Backing(music)
    filled = mixed_in(music, played, blocks, bar, stems.beat)
    return Backing(filled, notes, tuple(blocks))
