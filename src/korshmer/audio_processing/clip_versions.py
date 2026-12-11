import os
import zlib
from collections import Counter

import numpy as np
from scipy import signal

from . import clip_polish, clip_tempo

GLITCH = clip_polish.GLITCH_TAG
SCRATCH = clip_polish.SCRATCH_TAG
STYLES = (GLITCH, SCRATCH)
BEAT_STAGE = "Finding the beat"
STYLE_STAGES = {GLITCH: "Adding glitches", SCRATCH: "Scratching"}
GRID_HOP = 256
FADE_S = 0.004
SLICE_FADE_S = 0.002
GATE_RAMP_S = 0.0015
SWEEP_BLOCK = 256
FILTER_ORDER = 2
LOWEST_HZ = 30.0
HIGHEST_SHARE = 0.45
ROLL_SHARES = (0.5, 0.25, 0.125, 0.125)
ROLL_SLICES = (2, 4, 8, 16)
ROLL_RISE_SEMITONES = 7.0
ROLL_HIGHPASS_HZ = (40.0, 1200.0)
TAPE_LOWPASS_HZ = (16000.0, 500.0)
TAPE_CURVE = 1.6
HALF_TIME_LOWPASS_HZ = 5000.0
FREEZE_GRAIN_S = 0.045
FREEZE_DIVE = 0.5
FREEZE_LOWPASS_HZ = (12000.0, 900.0)
CRUSH_HOLD_MOST = 24
CRUSH_LEVELS = (64, 6)
REVERSE_CURVE = 2.5
GATE_PATTERNS = (
    (1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1),
    (1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0),
    (1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1),
)
GATE_SPREAD = 0.35
STAB_REPEATS = 3
ECHO_DECAY = 0.55
LONG_PHRASE_BARS = 8
SHORT_PHRASE_BARS = 4
TURN_DB = 3.0
TURN_OCTAVES = 0.45
TURN_RISE_DB = 2.0
TURN_MIN_BARS = 4
GAP_SHARE = 0.35
SOUND_SHARE = 0.6
BREATH_CHANCE = 0.5
SAME_LENGTH_WEIGHT = 0.25
SPOT_CHANCES = {"phrase": 0.7, "half": 0.4, "gap": 0.5, "spark": 0.1}
ARC_FLOOR = 0.3
ARC_PEAK = 0.75
ARC_RELEASE = 0.55
LOUDNESS_RANGE = (0.5, 1.4)
REST_BARS = {"turn": 2, "end": 0, "phrase": 1, "half": 1, "gap": 1, "spark": 1}
SPOT_SIXTEENTHS = {
    "turn": ((4, 0.25), (8, 0.45), (16, 0.3)),
    "end": ((4, 0.4), (8, 0.6)),
    "phrase": ((2, 0.3), (4, 0.45), (8, 0.25)),
    "half": ((1, 0.35), (2, 0.4), (4, 0.25)),
    "spark": ((1, 0.6), (2, 0.4)),
}
SPOT_MIX = {
    "turn": (0.85, 1.0),
    "end": (0.85, 1.0),
    "phrase": (0.6, 0.95),
    "half": (0.45, 0.8),
    "gap": (0.6, 0.9),
    "spark": (0.4, 0.7),
}
SCRATCH_BED = 0.7
SCRATCH_LEVEL = 0.8
SCRATCH_GAP_LEVEL = 0.6
SCRATCH_SAMPLES = 3
SCRATCH_REACH_BEATS = 0.25
SCRATCH_DULL_HZ = 900.0
SCRATCH_LOW_CUT_HZ = 90.0
SCRATCH_DRIVE = 1.6
SCRATCH_FULL_SPEED = 1.0
SCRATCH_STROKE_SHARE = 0.5
SCRATCH_CUT_AT = 0.45
SCRATCH_FILLS = ("baby", "forward", "chirp", "transformer", "flare", "tear")
SCRATCH_REPEAT_CHANCE = 0.4
SCRATCH_STROKES = ((1, 0.25), (2, 0.5), (4, 0.25))
SCRATCH_SINGLES = ("chirp", "flare", "forward", "baby")
SHORT_SUMMARY = "it is shorter than one bar, so it was left as it was"
SILENT_SUMMARY = "it is silent, so it was left as it was"
GLITCH_NAMES = {
    "roll": "stutter build",
    "tape_stop": "tape stop",
    "half_time": "half-time drop",
    "freeze": "freeze dive",
    "reverse": "reverse swell",
    "crush": "crush stutter",
    "gate": "rhythm gate",
    "stab": "micro stutter",
    "dropout": "dropout",
    "echo": "echo fill",
}
SPOT_GLITCHES = {
    "rise": ("roll", "reverse", "gate", "roll"),
    "fall": ("tape_stop", "freeze", "half_time"),
    "turn": ("crush", "reverse", "freeze", "gate", "roll"),
    "end": ("tape_stop", "freeze"),
    "phrase": ("half_time", "crush", "reverse", "gate", "roll", "stab"),
    "half": ("stab", "gate", "dropout", "crush"),
    "spark": ("stab", "dropout"),
    "gap": ("echo",),
}


def version_seed(path, style, take):
    name = os.path.basename(str(path))
    return zlib.crc32(f"{name}|{style}|{take}".encode())


def _beats_of(beats_at, seconds):
    try:
        beats = np.asarray(beats_at(seconds), dtype=np.float64)
    except (TypeError, ValueError):
        beats = None
    if beats is None or beats.shape != seconds.shape:
        beats = np.array([beats_at(float(s)) for s in seconds], np.float64)
    return beats


def beat_grid(clip, sample_rate, length, beats_at):
    first = int(round(clip.offset * sample_rate))
    last = length
    if clip.duration is not None:
        last = min(length, first + int(round(clip.duration * sample_rate)))
    first = max(0, min(first, last))
    frames = np.arange(first, last + GRID_HOP, GRID_HOP, dtype=np.float64)
    frames[-1] = min(frames[-1], last)
    seconds = clip.start + (frames - first) / sample_rate
    beats = _beats_of(beats_at, seconds)
    if beats.shape[0] < 2 or not np.all(np.diff(beats) > 0):
        return first, last, np.zeros(0, int), np.zeros(0)
    numbers = np.arange(np.ceil(beats[0]), np.floor(beats[-1]) + 1)
    places = np.interp(numbers, beats, frames)
    return first, last, numbers.astype(int), np.round(places).astype(int)


def whole_bars(numbers, places, bar_beats):
    spot = dict(zip(numbers.tolist(), places.tolist(), strict=True))
    bars = []
    for bar in sorted({n // bar_beats for n in numbers.tolist()}):
        edges = [spot.get(bar * bar_beats + k) for k in range(bar_beats + 1)]
        if all(edge is not None for edge in edges):
            bars.append((bar, edges))
    return bars


def _fade(length, sample_rate, share=FADE_S):
    return max(1, min(length // 2, int(share * sample_rate)))


def _splice(out, piece, start, sample_rate):
    length = piece.shape[0]
    fade = _fade(length, sample_rate)
    ramp = np.sin(np.linspace(0.0, np.pi / 2, fade, dtype=np.float32))
    ramp = ramp[:, None] ** 2
    place = out[start : start + length]
    piece = piece.copy()
    piece[:fade] = place[:fade] * (1 - ramp) + piece[:fade] * ramp
    piece[-fade:] = piece[-fade:] * ramp[::-1] + place[-fade:] * (
        1 - ramp[::-1]
    )
    out[start : start + length] = piece


def _soft_edges(piece, sample_rate, share=SLICE_FADE_S):
    fade = _fade(piece.shape[0], sample_rate, share)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    piece = piece.copy()
    piece[:fade] *= ramp
    piece[-fade:] *= ramp[::-1]
    return piece


def _read_at(source, positions):
    index = np.arange(source.shape[0], dtype=np.float64)
    positions = np.clip(positions, 0.0, source.shape[0] - 1.0)
    return np.stack(
        [
            np.interp(positions, index, source[:, c])
            for c in range(source.shape[1])
        ],
        axis=1,
    ).astype(np.float32)


def _played(source, start, speeds):
    steps = np.asarray(speeds, dtype=np.float64)
    return _read_at(source, start + np.cumsum(steps) - steps[0])


def _swept(piece, sample_rate, kind, first_hz, last_hz):
    length = piece.shape[0]
    if length == 0:
        return piece
    top = HIGHEST_SHARE * sample_rate
    out = np.empty_like(piece)
    state = None
    blocks = range(0, length, SWEEP_BLOCK)
    count = max(1, len(blocks))
    for number, at in enumerate(blocks):
        share = (number + 0.5) / count
        hz = first_hz * (last_hz / first_hz) ** share
        sos = signal.butter(
            FILTER_ORDER,
            float(np.clip(hz, LOWEST_HZ, top)),
            btype=kind,
            fs=sample_rate,
            output="sos",
        )
        if state is None:
            state = np.zeros((sos.shape[0], 2, piece.shape[1]))
        block, state = signal.sosfilt(
            sos, piece[at : at + SWEEP_BLOCK], axis=0, zi=state
        )
        out[at : at + SWEEP_BLOCK] = block
    return out.astype(np.float32)


def _filtered(piece, sample_rate, kind, hz):
    return _swept(piece, sample_rate, kind, hz, hz)


def _repeat(source, start, slice_length, length, sample_rate):
    slice_length = max(1, min(slice_length, length))
    cut = _soft_edges(source[start : start + slice_length], sample_rate)
    times = -(-length // cut.shape[0])
    return np.tile(cut, (times, 1))[:length]


def _roll(source, start, length, sample_rate, _rng=None):
    pieces = []
    done = 0
    sections = len(ROLL_SHARES)
    for number, (share, slices) in enumerate(
        zip(ROLL_SHARES, ROLL_SLICES, strict=True)
    ):
        part = length - done if number == sections - 1 else int(share * length)
        if part <= 0:
            continue
        slice_length = max(8, length // slices // 2)
        rise = ROLL_RISE_SEMITONES * (done + part / 2) / length
        speed = 2.0 ** (rise / 12.0)
        grain = _played(source, start, np.full(slice_length, speed))
        grain = _soft_edges(grain, sample_rate)
        times = -(-part // grain.shape[0])
        pieces.append(np.tile(grain, (times, 1))[:part])
        done += part
    built = np.concatenate(pieces)
    built = _swept(built, sample_rate, "highpass", *ROLL_HIGHPASS_HZ)
    swell = np.linspace(0.8, 1.15, length, dtype=np.float32)[:, None]
    return built * swell


def _tape_stop(source, start, length, sample_rate, _rng=None):
    share = np.arange(length) / max(length, 1)
    speeds = (1.0 - share) ** TAPE_CURVE
    piece = _played(source, start, speeds)
    piece = _swept(piece, sample_rate, "lowpass", *TAPE_LOWPASS_HZ)
    tail = max(1, length // 8)
    piece[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
    return piece


def _half_time(source, start, length, sample_rate, _rng=None):
    piece = _played(source, start, np.full(length, 0.5))
    return _filtered(piece, sample_rate, "lowpass", HALF_TIME_LOWPASS_HZ)


def _freeze(source, start, length, sample_rate, _rng=None):
    grain_length = max(16, int(FREEZE_GRAIN_S * sample_rate))
    share = np.arange(length) / max(length, 1)
    speeds = 1.0 - (1.0 - FREEZE_DIVE) * share
    phase = np.cumsum(speeds) % grain_length
    piece = _read_at(source[start : start + grain_length + 2], phase)
    window = np.sin(np.pi * phase / grain_length) ** 0.25
    piece *= window[:, None].astype(np.float32)
    return _swept(piece, sample_rate, "lowpass", *FREEZE_LOWPASS_HZ)


def _reverse(source, start, length, sample_rate, _rng=None):
    piece = source[start : start + length][::-1].copy()
    rise = np.linspace(0.0, 1.0, length, dtype=np.float32) ** REVERSE_CURVE
    return _soft_edges(piece * rise[:, None], sample_rate)


def _crush(source, start, length, sample_rate, _rng=None):
    slice_length = max(8, length // 4)
    piece = _repeat(source, start, slice_length, length, sample_rate)
    share = np.arange(length) / max(length, 1)
    hold = np.maximum(1, np.round(1 + (CRUSH_HOLD_MOST - 1) * share))
    held_at = np.arange(length)
    for size in np.unique(hold):
        where = hold == size
        held_at[where] = (held_at[where] // int(size)) * int(size)
    held = piece[held_at]
    most, least = CRUSH_LEVELS
    levels = (most * (least / most) ** share)[:, None]
    return (np.round(held * levels) / levels).astype(np.float32)


def _gate(source, start, length, sample_rate, rng):
    pattern = np.array(GATE_PATTERNS[int(rng.integers(len(GATE_PATTERNS)))])
    edges = np.linspace(0, length, pattern.size + 1).astype(int)
    opened = np.zeros(length, dtype=np.float32)
    side = np.zeros(length, dtype=np.float32)
    turn = 1.0
    for on, (a, b) in zip(pattern, pairs(edges), strict=True):
        if on:
            opened[a:b] = 1.0
            side[a:b] = turn
            turn = -turn
    ramp = max(1, int(GATE_RAMP_S * sample_rate))
    smooth = np.ones(ramp) / ramp
    opened = np.convolve(opened, smooth, mode="same").astype(np.float32)
    side = np.convolve(side, smooth, mode="same").astype(np.float32)
    piece = source[start : start + length] * opened[:, None]
    if piece.shape[1] == 2:
        piece[:, 0] *= 1.0 - GATE_SPREAD * np.maximum(side, 0.0)
        piece[:, 1] *= 1.0 - GATE_SPREAD * np.maximum(-side, 0.0)
    return piece


def _stab(source, start, length, sample_rate, _rng=None):
    slice_length = max(8, length // (2 * STAB_REPEATS))
    piece = np.zeros((length, source.shape[1]), dtype=np.float32)
    played = _repeat(
        source, start, slice_length, slice_length * STAB_REPEATS, sample_rate
    )[:length]
    piece[: played.shape[0]] = played
    return piece


def _dropout(source, start, length, sample_rate, _rng=None):
    return np.zeros((length, source.shape[1]), dtype=np.float32)


def _echo(source, start, length, sample_rate, _rng=None):
    slice_length = max(8, min(start, length // 2))
    begin = max(0, start - slice_length)
    played = _repeat(source, begin, slice_length, length, sample_rate)
    repeats = np.arange(length) // max(1, slice_length) + 1
    decay = (ECHO_DECAY**repeats).astype(np.float32)[:, None]
    return played * decay


def pairs(edges):
    return list(zip(edges[:-1], edges[1:], strict=True))


def _pick(rng, choices, recent):
    fresh = [choice for choice in choices if choice not in recent]
    fresh = fresh or [c for c in choices if not recent or c != recent[-1]]
    fresh = fresh or list(choices)
    return fresh[int(rng.integers(len(fresh)))]


def _length(rng, options, last, most):
    values = [min(value, most) for value, _weight in options]
    weights = np.array([weight for _value, weight in options], np.float64)
    if last in values and len(set(values)) > 1:
        weights[[value == last for value in values]] *= SAME_LENGTH_WEIGHT
    return values[int(rng.choice(len(values), p=weights / weights.sum()))]


def _sixteenths(beat):
    a, b = beat
    return [a + (b - a) * k // 4 for k in range(5)]


def _steps(edges):
    steps = []
    for beat in pairs(edges):
        steps += _sixteenths(beat)[:-1]
    return steps + [edges[-1]]


def _phrase_bars(bars):
    return (
        LONG_PHRASE_BARS if len(bars) >= LONG_PHRASE_BARS else SHORT_PHRASE_BARS
    )


def bar_moods(mono, sample_rate, bars):
    levels, colours, beats = [], [], []
    for _bar, edges in bars:
        part = mono[edges[0] : edges[-1]].astype(np.float64)
        power = float(np.mean(part**2)) if part.size else 0.0
        levels.append(10 * np.log10(power + 1e-12))
        spectrum = np.abs(np.fft.rfft(part))
        hz = np.fft.rfftfreq(part.size, 1.0 / sample_rate)
        total = float(spectrum.sum())
        centre = float((spectrum * hz).sum() / total) if total > 0 else 1.0
        colours.append(np.log2(max(centre, 1.0)))
        beats.append([_rms(mono[a:b]) for a, b in pairs(edges)])
    return np.array(levels), np.array(colours), beats


def find_turns(levels, colours):
    count = len(levels)
    found = []
    for index in range(1, count):
        before = slice(max(0, index - 2), index)
        after = slice(index, min(count, index + 2))
        change = float(levels[after].mean() - levels[before].mean())
        shade = abs(float(colours[after].mean() - colours[before].mean()))
        if abs(change) < TURN_DB and shade < TURN_OCTAVES:
            continue
        score = abs(change) / TURN_DB + shade / TURN_OCTAVES
        found.append((score, index, change))
    turns = {}
    for _score, index, change in sorted(found, reverse=True):
        if any(abs(index - 1 - other) < TURN_MIN_BARS for other in turns):
            continue
        if change >= TURN_RISE_DB:
            turns[index - 1] = "rise"
        elif change <= -TURN_RISE_DB:
            turns[index - 1] = "fall"
        else:
            turns[index - 1] = "turn"
    return turns


def _arc(share):
    if share <= ARC_PEAK:
        return ARC_FLOOR + (1.0 - ARC_FLOOR) * share / ARC_PEAK
    return 1.0 - (1.0 - ARC_RELEASE) * (share - ARC_PEAK) / (1.0 - ARC_PEAK)


def find_spots(bars, mono, sample_rate):
    levels, colours, beat_levels = bar_moods(mono, sample_rate, bars)
    turns = find_turns(levels, colours)
    phrase = _phrase_bars(bars)
    flat = [level for beats in beat_levels for level in beats]
    usual = float(np.median(flat)) if flat else 0.0
    spots = []
    section = 0
    for index, (bar, _edges) in enumerate(bars):
        if index == len(bars) - 1:
            spots.append((index, "end", "end"))
            continue
        if index in turns:
            spots.append((index, "turn", turns[index]))
            section = bar + 1
            continue
        place = (bar - section) % phrase
        if place == phrase - 1:
            spots.append((index, "phrase", None))
        elif place == phrase // 2 - 1:
            spots.append((index, "half", None))
        else:
            spots.append((index, "spark", None))
        heard = beat_levels[index]
        for beat in range(1, len(heard)):
            if (
                heard[beat] < GAP_SHARE * usual
                and heard[beat - 1] >= SOUND_SHARE * usual
            ):
                spots.append((index, "gap", beat))
                break
    return spots, levels


def pick_spots(bars, mono, sample_rate, rng):
    spots, levels = find_spots(bars, mono, sample_rate)
    usual = float(np.median(levels)) if len(levels) else 0.0
    count = len(bars)
    chosen = []
    resting = -1
    for index, kind, detail in spots:
        if kind not in ("turn", "end"):
            if index <= resting:
                continue
            share = index / max(1, count - 1)
            loud = float(
                np.clip(10 ** ((levels[index] - usual) / 20), *LOUDNESS_RANGE)
            )
            if rng.random() >= SPOT_CHANCES[kind] * _arc(share) * loud:
                continue
        chosen.append((index, kind, detail))
        resting = index + REST_BARS[kind]
    return chosen


def _where(rng, kind, detail, steps):
    last = len(steps) - 1
    if kind == "gap":
        return 4 * detail, min(last, 4 * detail + 4)
    sixteenths = _length(rng, SPOT_SIXTEENTHS[kind], None, last)
    end = last
    beats = last // 4
    if kind in ("half", "spark") and beats > 1:
        end = 4 * int(rng.integers(max(1, beats - 2), beats + 1))
        sixteenths = min(sixteenths, end)
    return end - sixteenths, end


def plan_glitches(bars, rng, mono, sample_rate):
    events = []
    recent = []
    last_length = None
    for index, kind, detail in pick_spots(bars, mono, sample_rate, rng):
        steps = _steps(bars[index][1])
        mix = round(float(rng.uniform(*SPOT_MIX[kind])), 3)
        if kind == "gap":
            first, end = _where(rng, kind, detail, steps)
            events.append(("echo", steps[first], steps[end], mix))
            recent.append("echo")
            continue
        choices = SPOT_GLITCHES[detail if kind == "turn" else kind]
        glitch = _pick(rng, choices, recent[-3:])
        most = len(steps) - 1
        sixteenths = _length(rng, SPOT_SIXTEENTHS[kind], last_length, most)
        first, end = _where(rng, kind, detail, steps)
        if kind in ("turn", "end", "phrase"):
            first = end - sixteenths
        last_length = end - first
        if (
            detail == "rise"
            and end - first >= 4
            and rng.random() < BREATH_CHANCE
        ):
            breath = int(rng.integers(1, 3))
            events.append((glitch, steps[first], steps[end - breath], mix))
            events.append(("dropout", steps[end - breath], steps[end], 1.0))
        else:
            events.append((glitch, steps[first], steps[end], mix))
        recent.append(glitch)
    return sorted(events, key=lambda event: event[1])


GLITCH_MAKERS = {
    "roll": _roll,
    "tape_stop": _tape_stop,
    "half_time": _half_time,
    "freeze": _freeze,
    "reverse": _reverse,
    "crush": _crush,
    "stab": _stab,
    "dropout": _dropout,
    "echo": _echo,
}


def _rms(audio):
    return (
        float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        if audio.size
        else 0.0
    )


def _held_level(piece, bed, ceiling):
    level = _rms(piece)
    target = _rms(bed)
    if level > 0 and target > 0:
        piece = piece * np.float32(min(target / level, 4.0))
    peak = float(np.max(np.abs(piece))) if piece.size else 0.0
    if peak > ceiling > 0:
        piece = piece * np.float32(ceiling / peak)
    return piece


def _glitch(source, out, events, sample_rate, rng, enter):
    ceiling = float(np.max(np.abs(source))) if source.size else 0.0
    for kind, a, b, mix in events:
        enter()
        length = b - a
        if length < 2:
            continue
        if kind == "gate":
            piece = _gate(source, a, length, sample_rate, rng)
        else:
            piece = GLITCH_MAKERS[kind](source, a, length, sample_rate, rng)
            if kind not in ("dropout", "stab", "tape_stop", "reverse", "echo"):
                piece = _held_level(piece, source[a:b], ceiling)
        piece = source[a:b] * np.float32(1.0 - mix) + piece * np.float32(mix)
        _splice(out, piece.astype(np.float32), a, sample_rate)
    counts = Counter(event[0] for event in events)
    named = ", ".join(
        f"{count} {GLITCH_NAMES[kind]}{'s' if count > 1 else ''}"
        for kind, count in sorted(counts.items())
    )
    return f"{len(events)} glitches were added on the beat ({named})"


def _strokes(rng, span):
    lengths = []
    left = span
    while left > 0:
        stroke = min(left, _length(rng, SCRATCH_STROKES, None, span))
        lengths.append(stroke)
        left -= stroke
    return lengths


def plan_scratches(bars, rng, mono, sample_rate):
    events = []
    recent = []
    for index, kind, detail in pick_spots(bars, mono, sample_rate, rng):
        steps = _steps(bars[index][1])
        mix = round(float(rng.uniform(*SPOT_MIX[kind])), 3)
        first, end = _where(rng, kind, detail, steps)
        if kind in ("half", "spark"):
            lengths = [end - first]
        else:
            lengths = _strokes(rng, end - first)
        at = first
        fill = None
        for stroke in lengths:
            if fill is None or rng.random() > SCRATCH_REPEAT_CHANCE:
                choices = (
                    SCRATCH_SINGLES if len(lengths) == 1 else SCRATCH_FILLS
                )
                fill = _pick(rng, choices, recent[-2:])
                recent.append(fill)
            events.append((fill, steps[at], steps[at + stroke], mix))
            at += stroke
    return events


def _stroke(fill, phase):
    smooth = 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    if fill != "tear":
        return smooth
    half = np.minimum(phase / SCRATCH_STROKE_SHARE, 1.0)
    step = np.where(half < 0.5, half * 2, half * 2 - 1)
    eased = 0.5 - 0.5 * np.cos(np.pi * step)
    pushed = np.where(half < 0.5, 0.5 * eased, 0.5 + 0.5 * eased)
    return np.where(phase < SCRATCH_STROKE_SHARE, pushed, smooth)


def _fader(fill, phase):
    if fill == "chirp":
        return (phase < SCRATCH_CUT_AT).astype(np.float32)
    if fill == "forward":
        return (phase < SCRATCH_STROKE_SHARE).astype(np.float32)
    if fill == "transformer":
        return (np.floor(phase * 8) % 2 == 0).astype(np.float32)
    if fill == "flare":
        click = np.abs(phase % SCRATCH_STROKE_SHARE - 0.25) < 0.04
        return (~click).astype(np.float32)
    return np.ones_like(phase, dtype=np.float32)


def scratch_piece(record, start, length, sample_rate, fill, reach=None):
    cycle = max(2, length // 2 if fill in ("transformer",) else length)
    phase = (np.arange(length) % cycle) / cycle
    reach = SCRATCH_STROKE_SHARE * cycle if reach is None else reach
    positions = start + reach * _stroke(fill, phase)
    speed = np.abs(np.gradient(positions))
    moving = np.clip(speed / SCRATCH_FULL_SPEED, 0.0, 1.0)
    gain = np.sqrt(moving) * _fader(fill, phase)
    ramp = max(1, int(GATE_RAMP_S * sample_rate))
    gain = np.convolve(gain, np.ones(ramp) / ramp, mode="same")
    heard = _read_at(record, positions)
    dull = _filtered(heard, sample_rate, "lowpass", SCRATCH_DULL_HZ)
    bright = moving[:, None].astype(np.float32)
    heard = dull + (heard - dull) * bright
    return heard * gain[:, None].astype(np.float32)


def scratch_samples(mono, sample_rate, first, last, beat_length):
    region = mono[first:last]
    if region.shape[0] < beat_length or not np.any(region):
        return []
    seconds, weights = clip_tempo.onsets(region, sample_rate)
    order = np.argsort(-weights)
    starts = []
    for index in order:
        if weights[index] <= 0:
            break
        start = first + int(seconds[index] * sample_rate)
        if start + beat_length <= last:
            starts.append(start)
        if len(starts) == SCRATCH_SAMPLES:
            break
    if not starts:
        rms = [
            float(np.sqrt(np.mean(region[a : a + beat_length] ** 2)))
            for a in range(0, region.shape[0] - beat_length + 1, beat_length)
        ]
        starts.append(first + beat_length * int(np.argmax(rms)))
    return starts


def _vinyl(piece, sample_rate):
    piece = _filtered(piece, sample_rate, "highpass", SCRATCH_LOW_CUT_HZ)
    return (np.tanh(SCRATCH_DRIVE * piece) / SCRATCH_DRIVE).astype(np.float32)


def _scratch(source, out, events, sample_rate, starts, beat_length, enter):
    ceiling = max(float(np.max(np.abs(source))) if source.size else 0.0, 1e-6)
    reach = SCRATCH_REACH_BEATS * beat_length
    record = -1
    last_end = None
    for fill, a, b, mix in events:
        enter()
        if a != last_end:
            record += 1
        last_end = b
        sample = starts[record % len(starts)]
        length = b - a
        piece = scratch_piece(source, sample, length, sample_rate, fill, reach)
        piece = _vinyl(piece, sample_rate)
        bed = source[a:b] * np.float32(SCRATCH_BED)
        level = _rms(piece)
        around = SCRATCH_GAP_LEVEL * _rms(source[max(0, a - 2 * length) : a])
        if level > 0:
            target = SCRATCH_LEVEL * mix * max(_rms(source[a:b]), around)
            piece *= np.float32(target / level)
        mixed = bed + piece
        peak = float(np.max(np.abs(mixed)))
        if peak > ceiling:
            mixed *= np.float32(ceiling / peak)
        _splice(out, mixed.astype(np.float32), a, sample_rate)
    fills = Counter(event[0] for event in events)
    named = ", ".join(
        f"{count} {fill}" for fill, count in sorted(fills.items())
    )
    return f"{len(events)} scratches were cut in on the beat ({named})"


def make_version(
    clip,
    style,
    beats_at,
    bar_beats=4,
    seed=0,
    report=None,
    cancelled=None,
    folder=None,
):
    if style not in STYLES:
        raise ValueError(f"Unknown version style {style!r}")
    total = 2
    done = 0

    def enter(stage):
        nonlocal done
        if cancelled is not None and cancelled():
            raise clip_polish.ClipFixCancelled(stage)
        if report is not None:
            report(stage, min(done, total), total)
        done += 1

    enter(BEAT_STAGE)
    source, sample_rate = clip_polish._read(clip.path)
    result = {"steps": (style,), "path": clip.path, "version": style}
    first, last, numbers, places = beat_grid(
        clip, sample_rate, source.shape[0], beats_at
    )
    bar_beats = max(1, int(bar_beats))
    bars = whole_bars(numbers, places, bar_beats)
    mono = source.mean(axis=1)
    if not bars:
        result["summary"] = SHORT_SUMMARY
        return result
    if not np.any(mono[first:last]):
        result["summary"] = SILENT_SUMMARY
        return result
    rng = np.random.default_rng(seed)
    if style == GLITCH:
        events = plan_glitches(bars, rng, mono, sample_rate)
    else:
        events = plan_scratches(bars, rng, mono, sample_rate)
    total = 1 + len(events)
    stage = STYLE_STAGES[style]
    out = source.copy()
    if style == GLITCH:
        summary = _glitch(
            source, out, events, sample_rate, rng, lambda: enter(stage)
        )
    else:
        beat_length = int(np.median(np.diff(places)))
        starts = scratch_samples(mono, sample_rate, first, last, beat_length)
        summary = _scratch(
            source,
            out,
            events,
            sample_rate,
            starts,
            beat_length,
            lambda: enter(stage),
        )
    if cancelled is not None and cancelled():
        raise clip_polish.ClipFixCancelled(stage)
    path = clip_polish.fixed_clip_path(clip.path, f"{style}{seed}", folder)
    clip_polish._write(path, out, sample_rate)
    result.update(path=path, made=[path], summary=summary, events=events)
    return result
