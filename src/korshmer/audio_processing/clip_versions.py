import os
import zlib
from collections import Counter

import numpy as np

from . import clip_polish, clip_tempo

GLITCH = clip_polish.GLITCH_TAG
SCRATCH = clip_polish.SCRATCH_TAG
STYLES = (GLITCH, SCRATCH)
BEAT_STAGE = "Finding the beat"
STYLE_STAGES = {GLITCH: "Adding glitches", SCRATCH: "Scratching"}
GRID_HOP = 256
PHRASE_BARS = 4
FADE_S = 0.004
SLICE_FADE_S = 0.002
TAPE_STOP_FADE_SHARE = 0.15
CRUSH_HOLD = 8
CRUSH_LEVELS = 16
CRUSH_MIX = 0.8
GATE_RAMP_S = 0.002
GATE_STEPS_PER_BEAT = 4
SPARE_GLITCH_CHANCE = 0.3
PHRASE_GATE_CHANCE = 0.4
SCRATCH_STROKE_SHARE = 0.5
SCRATCH_FULL_SPEED = 1.0
SCRATCH_SPEED_CURVE = 0.6
SCRATCH_CUT_AT = 0.45
SCRATCH_BED = 0.3
SCRATCH_LEVEL = 1.1
SCRATCH_SAMPLES = 3
SCRATCH_FILLS = ("baby", "chirp", "transformer", "tear")
SCRATCH_ENDINGS = ("transformer", "tear")
SHORT_SUMMARY = "it is shorter than one bar, so it was left as it was"
SILENT_SUMMARY = "it is silent, so it was left as it was"
GLITCH_NAMES = {
    "roll": "stutter roll",
    "stutter": "stutter",
    "reverse": "reverse",
    "tape_stop": "tape stop",
    "gate": "gate",
    "crush": "bit crush",
}
PHRASE_GLITCHES = ("roll", "tape_stop", "reverse")
HALF_PHRASE_GLITCHES = ("stutter", "reverse", "crush")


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
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    place = out[start : start + length]
    piece = piece.copy()
    piece[:fade] = place[:fade] * (1 - ramp) + piece[:fade] * ramp
    piece[-fade:] = place[-fade:] * ramp[::-1] + piece[-fade:] * (
        1 - ramp[::-1]
    )
    out[start : start + length] = piece


def _soft_edges(piece, sample_rate):
    fade = _fade(piece.shape[0], sample_rate, SLICE_FADE_S)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    piece = piece.copy()
    piece[:fade] *= ramp
    piece[-fade:] *= ramp[::-1]
    return piece


def _repeat(source, start, slice_length, length, sample_rate):
    slice_length = max(1, min(slice_length, length))
    cut = _soft_edges(source[start : start + slice_length], sample_rate)
    times = -(-length // cut.shape[0])
    return np.tile(cut, (times, 1))[:length]


def _roll(source, start, length, sample_rate):
    half = length // 2
    first = _repeat(source, start, max(1, length // 4), half, sample_rate)
    second = _repeat(
        source, start, max(1, length // 8), length - half, sample_rate
    )
    return np.concatenate([first, second])


def _stutter(source, start, length, sample_rate, rng):
    parts = 2 if rng.random() < 0.5 else 4
    return _repeat(source, start, max(1, length // parts), length, sample_rate)


def _reverse(source, start, length, sample_rate, _rng=None):
    return _soft_edges(source[start : start + length][::-1], sample_rate)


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


def _tape_stop(source, start, length, _sample_rate, _rng=None):
    rate = (1.0 - np.arange(length) / length) ** 2
    piece = _read_at(source, start + np.cumsum(rate) - rate[0])
    tail = max(1, int(TAPE_STOP_FADE_SHARE * length))
    piece[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
    return piece


def _gate(source, start, length, sample_rate, rng, steps):
    pattern = rng.random(steps) < 0.6
    pattern[0] = True
    if pattern.all():
        pattern[-1] = False
    edges = np.linspace(0, length, steps + 1).astype(int)
    opened = np.zeros(length, dtype=np.float32)
    for on, (a, b) in zip(pattern, pairs(edges), strict=True):
        opened[a:b] = 1.0 if on else 0.0
    ramp = max(1, int(GATE_RAMP_S * sample_rate))
    opened = np.convolve(opened, np.ones(ramp) / ramp, mode="same")
    return source[start : start + length] * opened[:, None]


def _crush(source, start, length, _sample_rate, _rng=None):
    piece = source[start : start + length]
    held = piece[(np.arange(length) // CRUSH_HOLD) * CRUSH_HOLD]
    crushed = np.round(held * CRUSH_LEVELS) / CRUSH_LEVELS
    return CRUSH_MIX * crushed + (1.0 - CRUSH_MIX) * piece


def pairs(edges):
    return list(zip(edges[:-1], edges[1:], strict=True))


def _pick(rng, choices, last):
    fresh = [choice for choice in choices if choice != last] or list(choices)
    return fresh[int(rng.integers(len(fresh)))]


def plan_glitches(bars, rng):
    events = []
    last = None
    for bar, edges in bars:
        beats = pairs(edges)
        place = bar % PHRASE_BARS
        if place == PHRASE_BARS - 1:
            last = _pick(rng, PHRASE_GLITCHES, last)
            events.append((last, *beats[-1]))
            if len(beats) >= 4 and rng.random() < PHRASE_GATE_CHANCE:
                events.append(("gate", *beats[-2]))
        elif place == 1:
            a, b = beats[-1]
            last = _pick(rng, HALF_PHRASE_GLITCHES, last)
            events.append((last, (a + b) // 2, b))
        elif bar > 0 and len(beats) > 1 and rng.random() < SPARE_GLITCH_CHANCE:
            a, b = beats[int(rng.integers(1, len(beats)))]
            middle = (a + b) // 2
            events.append(("stutter", middle, middle + (b - a) // 4))
    if not events and bars:
        events.append(("roll", *pairs(bars[-1][1])[-1]))
    return sorted(events, key=lambda event: event[1])


def _glitch(source, out, events, sample_rate, rng, enter):
    for kind, a, b in events:
        enter()
        length = b - a
        if length < 2:
            continue
        if kind == "roll":
            piece = _roll(source, a, length, sample_rate)
        elif kind == "gate":
            piece = _gate(
                source, a, length, sample_rate, rng, GATE_STEPS_PER_BEAT
            )
        else:
            make = {
                "stutter": _stutter,
                "reverse": _reverse,
                "tape_stop": _tape_stop,
                "crush": _crush,
            }[kind]
            piece = make(source, a, length, sample_rate, rng)
        _splice(out, piece, a, sample_rate)
    counts = Counter(kind for kind, _a, _b in events)
    named = ", ".join(
        f"{count} {GLITCH_NAMES[kind]}{'s' if count > 1 else ''}"
        for kind, count in sorted(counts.items())
    )
    return f"{len(events)} glitches were added on the beat ({named})"


def plan_scratches(bars, rng):
    events = []
    for bar, edges in bars:
        beats = pairs(edges)
        place = bar % PHRASE_BARS
        if place == PHRASE_BARS - 1:
            count = 2 if len(beats) >= 4 else 1
            for number, (a, b) in enumerate(beats[-count:], 1):
                fill = (
                    _pick(rng, SCRATCH_ENDINGS, None)
                    if number == count
                    else _pick(rng, SCRATCH_FILLS, None)
                )
                events.append((fill, a, b))
        elif place == 1:
            events.append(("chirp", *beats[-1]))
    if not events and bars:
        events.append(("baby", *pairs(bars[-1][1])[-1]))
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
    if fill == "transformer":
        return (np.floor(phase * 4) % 2 == 0).astype(np.float32)
    return np.ones_like(phase, dtype=np.float32)


def scratch_piece(record, start, length, sample_rate, fill):
    cycle = max(2, length // 2)
    phase = (np.arange(length) % cycle) / cycle
    reach = SCRATCH_STROKE_SHARE * cycle
    positions = start + reach * _stroke(fill, phase)
    speed = np.abs(np.gradient(positions))
    loud = np.clip(speed / SCRATCH_FULL_SPEED, 0.0, 1.0) ** SCRATCH_SPEED_CURVE
    gain = loud * _fader(fill, phase)
    ramp = max(1, int(GATE_RAMP_S * sample_rate))
    gain = np.convolve(gain, np.ones(ramp) / ramp, mode="same")
    return _read_at(record, positions) * gain[:, None].astype(np.float32)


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


def _rms(audio):
    return (
        float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        if audio.size
        else 0.0
    )


def _scratch(source, out, events, sample_rate, starts, enter):
    loudest = float(np.max(np.abs(source))) if source.size else 0.0
    for number, (fill, a, b) in enumerate(events):
        enter()
        length = b - a
        sample = starts[number % len(starts)]
        piece = scratch_piece(source, sample, length, sample_rate, fill)
        bed = source[a:b]
        target = SCRATCH_LEVEL * max(
            _rms(bed), _rms(source[sample : sample + length])
        )
        level = _rms(piece)
        if level > 0:
            piece *= target / level
        mixed = SCRATCH_BED * bed + piece
        peak = float(np.max(np.abs(mixed)))
        ceiling = max(loudest, 1e-6)
        if peak > ceiling:
            spare = max(ceiling - SCRATCH_BED * float(np.max(np.abs(bed))), 0.0)
            piece *= spare / max(float(np.max(np.abs(piece))), 1e-9)
            mixed = SCRATCH_BED * bed + piece
        _splice(out, mixed.astype(np.float32), a, sample_rate)
    fills = Counter(fill for fill, _a, _b in events)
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
        events = plan_glitches(bars, rng)
    else:
        events = plan_scratches(bars, rng)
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
            source, out, events, sample_rate, starts, lambda: enter(stage)
        )
    if cancelled is not None and cancelled():
        raise clip_polish.ClipFixCancelled(stage)
    path = clip_polish.fixed_clip_path(clip.path, f"{style}{seed}", folder)
    clip_polish._write(path, out, sample_rate)
    result.update(path=path, made=[path], summary=summary, events=events)
    return result
