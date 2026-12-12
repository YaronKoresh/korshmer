import os
import zlib
from collections import Counter

import librosa
import numpy as np
from scipy import signal

from . import clip_polish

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
ROLL_RATES = (
    (0.25, 0.125, 0.0625, 0.03125),
    (0.125, 0.0625, 1 / 24, 1 / 48),
    (0.25, 0.125, 1 / 24, 1 / 48),
)
ROLL_RISE_SEMITONES = 7.0
ROLL_HIGHPASS_HZ = (30.0, 1400.0)
ROLL_SWELL = (0.75, 1.1)
ROLL_ACCENT = 0.8
ROLL_TAKES = (0, 0, 1, 2)
TAPE_LOWPASS_HZ = (16000.0, 500.0)
TAPE_CURVE = 1.6
HALF_TIME_GRAIN_S = 0.04
HALF_TIME_LOWPASS_HZ = (12000.0, 3500.0)
DIVE_PATTERNS = ((4, 4, 2, 2, 1, 1, 1, 1), (2, 2, 2, 2, 2, 2, 1, 1, 1, 1))
DIVE_SEMITONES = 12.0
DIVE_LOWPASS_HZ = (14000.0, 900.0)
REVERB_DECAY = 5.0
REVERSE_LOW_CUT_HZ = 150.0
REVERSE_LEVEL = 0.9
FLIP_SIXTEENTHS = (4, 2)
OVERLAY_DUCK = 0.35
GATE_PATTERNS = (
    (1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1),
    (1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0),
    (1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1),
    (1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1),
    (1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1),
)
GATE_SPREAD = 0.35
GATE_HIGHPASS_HZ = (30.0, 600.0)
STUTTER_PATTERNS = (
    (2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1),
    (3, 3, 2, 3, 3, 2),
    (3, 3, 4, 2, 1, 1, 1, 1),
    (4, 2, 2, 3, 3, 2),
    (2, 1, 1, 2, 1, 1, 2, 2, 1, 1, 1, 1),
    (1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 2, 2),
)
STUTTER_CHOPS = ((0,), (0, 0, 2, 0), (0, 2), (0, 0, 0, 3))
STUTTER_LIFTS = ((), (7.0, 12.0), (5.0, 7.0), (12.0,), (-5.0, -12.0))
STUTTER_GATE = (0.55, 0.85)
STUTTER_DECAY = 0.97
STUTTER_ACCENT = 0.8
GROOVE_HZ = 200.0
GROOVE_KEEP_CHANCE = 0.65
GROOVE_PREROLL_S = 0.05
THROW_DELAY_BEATS = 0.375
THROW_TAKE_BEATS = 0.25
THROW_REPEATS = 8
THROW_FEEDBACK = 0.6
THROW_LOW_CUT_HZ = 250.0
THROW_HIGH_CUT_HZ = 6000.0
THROW_PING = 0.35
THROW_LEVEL = 0.8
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
SPOT_CHANCES = {"phrase": 0.9, "half": 0.4, "gap": 0.5, "spark": 0.1}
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
SCRATCH_BED = 0.55
SCRATCH_LEVEL = 0.8
SCRATCH_GAP_LEVEL = 0.6
SCRATCH_SAMPLES = 3
SCRATCH_REACH_SHARE = 0.4
SCRATCH_REACH_MOST = 0.9
SCRATCH_FILL_REACH = {"transformer": 0.5, "tear": 0.85, "flare": 0.9}
SCRATCH_HAND_REACH = (0.85, 1.1)
SCRATCH_HAND_SKEW = (0.05, 0.25)
SCRATCH_SPIN_UP_S = 0.035
SCRATCH_STOP_SPEED = 0.08
SCRATCH_CUT_S = 0.001
SCRATCH_CHIRP_OPEN = 0.3
SCRATCH_TRANSFORMER_TAPS = 8
SCRATCH_FLARE_CLICK = 0.04
SCRATCH_SHORTEST = 4
SCRATCH_PAD = 64
SCRATCH_ALIAS_SHARE = 0.45
SCRATCH_ALIAS_ORDER = 8
SCRATCH_HISS = 0.02
SCRATCH_HISS_HZ = (600.0, 4000.0)
SCRATCH_HOP = 512
SCRATCH_LOOK_RATE = 11025
SCRATCH_FFT = 2048
SCRATCH_MARGIN = 2.0
SCRATCH_VOICE_HZ = (200.0, 4000.0)
SCRATCH_HOLD_BEATS = 0.5
SCRATCH_SAMPLE_BEATS = 1.0
SCRATCH_SAMPLE_MOST_S = 0.8
SCRATCH_EDGE_S = 0.003
SCRATCH_LOW_CUT_HZ = 90.0
SCRATCH_RUMBLE_HZ = 30.0
SCRATCH_BODY_HZ = 250.0
SCRATCH_BODY = 0.5
SCRATCH_DRIVE = 1.3
SCRATCH_TOP_HZ = 12000.0
SCRATCH_HEARD = 1e-4
SCRATCH_FILLS = ("baby", "forward", "chirp", "transformer", "flare", "tear")
SCRATCH_REPEAT_CHANCE = 0.4
SCRATCH_STROKES = ((4, 0.65), (8, 0.35))
SCRATCH_SINGLES = ("chirp", "flare", "forward", "baby")
SHORT_SUMMARY = "it is shorter than one bar, so it was left as it was"
SILENT_SUMMARY = "it is silent, so it was left as it was"
GLITCH_NAMES = {
    "roll": "stutter build",
    "tape_stop": "tape stop",
    "half_time": "half-time drop",
    "dive": "stutter dive",
    "reverse": "reverse swell",
    "flip": "reverse chop",
    "gate": "rhythm gate",
    "stutter": "stutter edit",
    "throw": "delay throw",
    "dropout": "breath",
}
SPOT_GLITCHES = {
    "rise": (("roll", (8, 16)), ("reverse", (4, 8)), ("gate", (8, 16))),
    "fall": (("tape_stop", (4, 8)), ("dive", (4, 8)), ("half_time", (8, 16))),
    "turn": (
        ("reverse", (4, 8)),
        ("roll", (4, 8)),
        ("stutter", (4, 8)),
        ("flip", (4, 8)),
    ),
    "end": (("tape_stop", (8, 16)), ("dive", (8, 16)), ("half_time", (8, 16))),
    "phrase": (
        ("stutter", (2, 4, 8)),
        ("reverse", (4, 8)),
        ("roll", (4, 8)),
        ("flip", (4, 8)),
        ("gate", (8, 16)),
    ),
    "half": (("stutter", (2, 4)), ("flip", (2, 4))),
}
GLITCH_SPOTS = ("turn", "end", "phrase", "half", "gap")
OVERLAY_GLITCHES = ("reverse", "throw")
LEVELLED_GLITCHES = ("roll", "half_time", "dive", "stutter", "flip")
GROOVE_GLITCHES = ("gate", "stutter", "flip")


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


def _cut_played(source, start, length, speed):
    piece = _played(source, start, np.full(length, speed))
    heard = np.arange(length) * speed
    piece[heard > length - 1] = 0.0
    return piece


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


def _context(ctx, start, length):
    ctx = dict(ctx or {})
    ctx.setdefault("beat", length)
    ctx.setdefault("downbeat", start)
    ctx.setdefault("amount", 1.0)
    ctx.setdefault("rng", np.random.default_rng(0))
    return ctx


def _grid(length, ctx):
    sixteenth = max(1.0, ctx["beat"] / 4)
    count = max(1, int(round(length / sixteenth)))
    return np.linspace(0, length, count + 1).astype(int)


def _fit(pattern, count):
    hits, total = [], 0
    while total < count:
        for size in reversed(pattern):
            if total >= count:
                break
            take = min(size, count - total)
            hits.append(take)
            total += take
    if len(hits) < 2:
        hits = [1] * count
    return hits[::-1]


def _choice(rng, options):
    return options[int(rng.integers(len(options)))]


def _roll(source, start, length, sample_rate, ctx=None):
    ctx = _context(ctx, start, length)
    rates = _choice(ctx["rng"], ROLL_RATES)
    pieces = []
    done = 0
    sections = len(ROLL_SHARES)
    for number, (share, grain_share) in enumerate(
        zip(ROLL_SHARES, rates, strict=True)
    ):
        last = number == sections - 1
        part = length - done if last else int(round(share * length))
        if part <= 0:
            continue
        grain_length = max(16, int(round(grain_share * length)))
        rise = ROLL_RISE_SEMITONES * ctx["amount"] * (done + part / 2) / length
        speed = 2.0 ** (rise / 12.0)
        grain = _cut_played(source, ctx["downbeat"], grain_length, speed)
        grain = _soft_edges(grain, sample_rate)
        times = -(-part // grain_length)
        at = done + np.arange(times) * grain_length
        on_beat = (at % max(1, ctx["beat"])) < grain_length / 2
        gains = np.where(on_beat, 1.0, ROLL_ACCENT).astype(np.float32)
        tiled = (
            np.tile(grain, (times, 1)) * np.repeat(gains, grain_length)[:, None]
        )
        pieces.append(tiled[:part])
        done += part
    built = np.concatenate(pieces)
    low, high = ROLL_HIGHPASS_HZ
    top = low + (high - low) * ctx["amount"]
    built = _swept(built, sample_rate, "highpass", low, top)
    swell = np.linspace(*ROLL_SWELL, length, dtype=np.float32)[:, None]
    return built * swell


def _tape_stop(source, start, length, sample_rate, ctx=None):
    share = np.arange(length) / max(length, 1)
    speeds = (1.0 - share) ** TAPE_CURVE
    piece = _played(source, start, speeds)
    piece = _swept(piece, sample_rate, "lowpass", *TAPE_LOWPASS_HZ)
    tail = max(1, length // 8)
    piece[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
    return piece


def _half_time(source, start, length, sample_rate, ctx=None):
    grain = max(64, int(HALF_TIME_GRAIN_S * sample_rate))
    hop = grain // 4
    window = np.hanning(grain).astype(np.float32)
    count = length // hop + 2
    built = np.zeros((count * hop + grain, source.shape[1]), np.float32)
    weight = np.zeros(built.shape[0], np.float32)
    for number in range(count):
        heard = start + int(0.5 * number * hop) - grain // 2
        positions = heard + np.arange(grain, dtype=np.float64)
        part = _read_at(source, positions)
        built[number * hop : number * hop + grain] += part * window[:, None]
        weight[number * hop : number * hop + grain] += window
    middle = slice(grain // 2, grain // 2 + length)
    piece = built[middle] / np.maximum(weight[middle], 1e-3)[:, None]
    return _swept(piece, sample_rate, "lowpass", *HALF_TIME_LOWPASS_HZ)


def _dive(source, start, length, sample_rate, ctx=None):
    ctx = _context(ctx, start, length)
    edges = _grid(length, ctx)
    hits = _fit(_choice(ctx["rng"], DIVE_PATTERNS), edges.size - 1)
    piece = np.zeros((length, source.shape[1]), dtype=np.float32)
    step = 0
    for number, size in enumerate(hits):
        a, b = edges[step], edges[step + size]
        share = number / max(1, len(hits) - 1)
        semitones = -DIVE_SEMITONES * ctx["amount"] * share
        hit = _played(source, start, np.full(b - a, 2.0 ** (semitones / 12)))
        piece[a:b] = _soft_edges(hit, sample_rate)
        step += size
    piece = _swept(piece, sample_rate, "lowpass", *DIVE_LOWPASS_HZ)
    tail = max(1, length // 8)
    piece[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
    return piece


def _reverb_tail(length, channels, rng):
    time = np.arange(length) / max(length, 1)
    noise = rng.standard_normal((length, channels))
    return noise * np.exp(-REVERB_DECAY * time)[:, None]


def _reverse(source, start, length, sample_rate, ctx=None):
    ctx = _context(ctx, start, length)
    hit_at = start + length
    if hit_at + 16 > source.shape[0]:
        hit_at = start
    hit = source[hit_at : hit_at + min(ctx["beat"], length)]
    if hit.shape[0] < 16:
        return np.zeros((length, source.shape[1]), dtype=np.float32)
    tail = _reverb_tail(length + 1, source.shape[1], ctx["rng"])
    wet = np.stack(
        [
            signal.fftconvolve(hit[::-1, c], tail[:, c])
            for c in range(source.shape[1])
        ],
        axis=1,
    )[::-1]
    before = wet.shape[0] - hit.shape[0]
    piece = wet[max(0, before - length) : before].astype(np.float32)
    if piece.shape[0] < length:
        pad = np.zeros((length - piece.shape[0], source.shape[1]), np.float32)
        piece = np.concatenate([pad, piece])
    piece = _filtered(piece, sample_rate, "highpass", REVERSE_LOW_CUT_HZ)
    level = _rms(piece[-max(1, length // 4) :])
    if level > 0:
        piece *= np.float32(REVERSE_LEVEL * ctx["amount"] * _rms(hit) / level)
    return piece


def _flip(source, start, length, sample_rate, ctx=None):
    ctx = _context(ctx, start, length)
    edges = _grid(length, ctx)
    size = _choice(ctx["rng"], FLIP_SIXTEENTHS)
    piece = np.zeros((length, source.shape[1]), dtype=np.float32)
    for first in range(0, edges.size - 1, size):
        a, b = edges[first], edges[min(first + size, edges.size - 1)]
        part = source[start + a : start + b][::-1]
        piece[a : a + part.shape[0]] = _soft_edges(part, sample_rate)
    return piece


def _gate(source, start, length, sample_rate, ctx=None):
    ctx = _context(ctx, start, length)
    rng = ctx["rng"]
    pattern = np.array(_choice(rng, GATE_PATTERNS))
    steps = max(4, int(round(4 * length / max(1, ctx["beat"]))))
    pattern = np.resize(pattern, steps)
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
    low, high = GATE_HIGHPASS_HZ
    return _swept(
        piece, sample_rate, "highpass", low, low + (high - low) * ctx["amount"]
    )


def _stutter(source, start, length, sample_rate, ctx=None):
    ctx = _context(ctx, start, length)
    rng = ctx["rng"]
    edges = _grid(length, ctx)
    hits = _fit(_choice(rng, STUTTER_PATTERNS), edges.size - 1)
    chops = _choice(rng, STUTTER_CHOPS)
    lift = _choice(rng, STUTTER_LIFTS)
    gate = float(rng.uniform(*STUTTER_GATE))
    sixteenth = length / (edges.size - 1)
    piece = np.zeros((length, source.shape[1]), dtype=np.float32)
    step = 0
    for number, size in enumerate(hits):
        a, b = edges[step], edges[step + size]
        left = len(hits) - number
        semitones = lift[-left] if left <= len(lift) else 0.0
        take = start + int(round(chops[number % len(chops)] * sixteenth))
        sounding = min(b - a, max(8, int(gate * (b - a))))
        speed = 2.0 ** (semitones / 12)
        hit = _cut_played(source, take, b - a, speed)[:sounding]
        hit = _soft_edges(hit, sample_rate)
        accent = 1.0 if step % 4 == 0 else STUTTER_ACCENT
        piece[a : a + sounding] = hit * np.float32(
            accent * STUTTER_DECAY**number
        )
        step += size
    return piece


def _throw(source, start, length, sample_rate, ctx=None):
    ctx = _context(ctx, start, length)
    beat = ctx["beat"]
    take = max(8, min(start, int(THROW_TAKE_BEATS * beat)))
    begin = start - take
    said = _soft_edges(source[begin:start], sample_rate)
    delay = max(1, int(THROW_DELAY_BEATS * beat))
    piece = np.zeros((length, source.shape[1]), dtype=np.float32)
    for number in range(1, THROW_REPEATS + 1):
        at = begin + number * delay - start
        if at >= length or said.shape[0] == 0:
            break
        echo = said * np.float32(THROW_FEEDBACK ** (number - 1))
        echo = _filtered(
            echo, sample_rate, "highpass", THROW_LOW_CUT_HZ * number
        )
        echo = _filtered(
            echo, sample_rate, "lowpass", THROW_HIGH_CUT_HZ / number
        )
        if echo.shape[1] == 2:
            near = 0 if number % 2 else 1
            echo[:, 1 - near] *= np.float32(THROW_PING)
        skip = max(0, -at)
        part = echo[skip : skip + length - max(at, 0)]
        piece[max(at, 0) : max(at, 0) + part.shape[0]] += part
    level = _rms(said)
    first = _rms(piece)
    if first > 0 and level > 0:
        piece *= np.float32(
            min(1.0, THROW_LEVEL * ctx["amount"] * level / first)
        )
    tail = max(1, length // 4)
    piece[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)[:, None]
    return piece


def _dropout(source, start, length, sample_rate, ctx=None):
    return np.zeros((length, source.shape[1]), dtype=np.float32)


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


def pick_spots(bars, mono, sample_rate, rng, kinds=None):
    spots, levels = find_spots(bars, mono, sample_rate)
    usual = float(np.median(levels)) if len(levels) else 0.0
    count = len(bars)
    chosen = []
    resting = -1
    for index, kind, detail in spots:
        if kinds is not None and kind not in kinds:
            continue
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
    spots = pick_spots(bars, mono, sample_rate, rng, GLITCH_SPOTS)
    for index, kind, detail in spots:
        steps = _steps(bars[index][1])
        mix = round(float(rng.uniform(*SPOT_MIX[kind])), 3)
        most = len(steps) - 1
        if kind == "gap":
            first, end = _where(rng, kind, detail, steps)
            events.append(("throw", steps[first], steps[end], mix))
            recent.append("throw")
            continue
        choices = SPOT_GLITCHES[detail if kind == "turn" else kind]
        names = [name for name, _lengths in choices]
        glitch = _pick(rng, names, recent[-2:])
        lengths = dict(choices)[glitch]
        options = [(min(value, most), 1.0) for value in lengths]
        sixteenths = _length(rng, options, last_length, most)
        last_length = sixteenths
        first, end = most - sixteenths, most
        if (
            glitch == "roll"
            and detail == "rise"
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
    "dive": _dive,
    "reverse": _reverse,
    "flip": _flip,
    "gate": _gate,
    "stutter": _stutter,
    "throw": _throw,
    "dropout": _dropout,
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


def _crossed(audio, sample_rate, kind):
    sos = signal.butter(
        FILTER_ORDER, GROOVE_HZ, btype=kind, fs=sample_rate, output="sos"
    )
    once = signal.sosfilt(sos, audio, axis=0)
    return signal.sosfilt(sos, once, axis=0).astype(np.float32)


def _over_groove(source, piece, start, sample_rate):
    pre = min(start, int(GROOVE_PREROLL_S * sample_rate))
    bed = source[start - pre : start + piece.shape[0]]
    low = _crossed(bed, sample_rate, "lowpass")[pre:]
    return _crossed(piece, sample_rate, "highpass") + low


def _glitch(source, out, events, sample_rate, rng, enter, downbeats, beat):
    ceiling = float(np.max(np.abs(source))) if source.size else 0.0
    for kind, a, b, mix in events:
        enter()
        length = b - a
        if length < 2:
            continue
        before = downbeats[downbeats <= a]
        downbeat = int(before[-1]) if before.size else a
        ctx = {
            "beat": beat,
            "downbeat": downbeat + _choice(rng, ROLL_TAKES) * beat,
            "amount": mix,
            "rng": rng,
        }
        piece = GLITCH_MAKERS[kind](source, a, length, sample_rate, ctx)
        if kind in OVERLAY_GLITCHES:
            piece = source[a:b] * np.float32(1.0 - OVERLAY_DUCK * mix) + piece
        elif kind in LEVELLED_GLITCHES:
            piece = _held_level(piece, source[a:b], ceiling)
        if kind == "gate" or (
            kind in GROOVE_GLITCHES and rng.random() < GROOVE_KEEP_CHANCE
        ):
            piece = _over_groove(source, piece, a, sample_rate)
        peak = float(np.max(np.abs(piece))) if piece.size else 0.0
        if peak > ceiling > 0:
            piece = piece * np.float32(ceiling / peak)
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
        first = max(0, min(first, end - SCRATCH_SHORTEST))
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


def _hand(phase):
    return 0.5 - 0.5 * np.cos(2 * np.pi * phase)


def _tear(phase):
    half = np.minimum(phase / 0.5, 1.0)
    step = np.where(half < 0.5, half * 2, half * 2 - 1)
    eased = 0.5 - 0.5 * np.cos(np.pi * step)
    pushed = np.where(half < 0.5, 0.5 * eased, 0.5 + 0.5 * eased)
    return np.where(phase < 0.5, pushed, _hand(phase))


def _fader(fill, phase):
    if fill == "chirp":
        open_ = (phase % 0.5) < SCRATCH_CHIRP_OPEN
        return open_.astype(np.float32)
    if fill == "forward":
        return (phase < 0.5).astype(np.float32)
    if fill == "transformer":
        taps = np.floor(phase * SCRATCH_TRANSFORMER_TAPS) % 2 == 0
        return taps.astype(np.float32)
    if fill == "flare":
        click = np.abs(phase % 0.5 - 0.25) < SCRATCH_FLARE_CLICK
        return (~click).astype(np.float32)
    return np.ones_like(phase, dtype=np.float32)


def _released(length, reach, sample_rate):
    half = max(1, length // 2)
    time = np.arange(half) / sample_rate
    speed = 1.0 - np.exp(-time / SCRATCH_SPIN_UP_S)
    ahead = np.cumsum(speed)
    ahead *= min(1.0, reach / max(float(ahead[-1]), 1e-9))
    back_phase = 0.5 + 0.5 * np.arange(length - half) / max(1, length - half)
    back = float(ahead[-1]) * (1.0 - (1.0 - _hand(back_phase)))
    return np.concatenate([ahead, back])


def scratch_motion(fill, length, reach=None, rng=None, sample_rate=44100):
    phase = np.arange(length) / max(1, length)
    if reach is None:
        reach = SCRATCH_REACH_SHARE * length
    reach *= SCRATCH_FILL_REACH.get(fill, 1.0)
    if rng is not None:
        reach *= float(rng.uniform(*SCRATCH_HAND_REACH))
        skew = float(rng.uniform(*SCRATCH_HAND_SKEW))
        phase = phase + skew * np.sin(2 * np.pi * phase) / (2 * np.pi)
    if fill == "forward":
        offsets = _released(length, reach, sample_rate)
    elif fill == "tear":
        offsets = reach * _tear(phase)
    else:
        offsets = reach * _hand(phase)
    return offsets, _fader(fill, phase)


def _needle(record, positions, sample_rate):
    speed = np.abs(np.gradient(positions)) if positions.size > 1 else None
    fastest = float(speed.max()) if speed is not None else 1.0
    low = max(0, int(np.floor(positions.min())) - SCRATCH_PAD)
    high = min(record.shape[0], int(np.ceil(positions.max())) + SCRATCH_PAD)
    groove = record[low:high]
    if fastest > 1.0 and groove.shape[0] > SCRATCH_PAD:
        hz = SCRATCH_ALIAS_SHARE * sample_rate / fastest
        sos = signal.butter(
            SCRATCH_ALIAS_ORDER,
            hz,
            btype="lowpass",
            fs=sample_rate,
            output="sos",
        )
        groove = signal.sosfiltfilt(sos, groove, axis=0).astype(np.float32)
    return _read_at(groove, positions - low)


def _render(record, start, offsets, fader, sample_rate, rng=None):
    positions = start + offsets
    speed = np.abs(np.gradient(positions))
    gain = np.clip(speed / SCRATCH_STOP_SPEED, 0.0, 1.0) * fader
    ramp = max(1, int(SCRATCH_CUT_S * sample_rate))
    gain = np.convolve(gain, np.ones(ramp) / ramp, mode="same")
    heard = _needle(record, positions, sample_rate)
    if rng is not None and heard.size:
        hiss = rng.standard_normal(heard.shape).astype(np.float32)
        hiss = _filtered(hiss, sample_rate, "highpass", SCRATCH_HISS_HZ[0])
        hiss = _filtered(hiss, sample_rate, "lowpass", SCRATCH_HISS_HZ[1])
        rubbing = np.clip(speed, 0.0, 2.0)
        loud = _rms(heard) / max(_rms(hiss), 1e-9)
        hiss *= np.float32(SCRATCH_HISS * loud) * rubbing[:, None]
        heard = heard + hiss.astype(np.float32)
    return heard * gain[:, None].astype(np.float32)


def scratch_piece(record, start, length, sample_rate, fill, reach=None):
    offsets, fader = scratch_motion(fill, length, reach, None, sample_rate)
    return _render(record, start, offsets, fader, sample_rate)


def _sung(mono, sample_rate):
    step = max(1, int(sample_rate // SCRATCH_LOOK_RATE))
    if step > 1:
        sos = signal.butter(
            SCRATCH_ALIAS_ORDER,
            SCRATCH_ALIAS_SHARE * sample_rate / step,
            btype="lowpass",
            fs=sample_rate,
            output="sos",
        )
        mono = signal.sosfilt(sos, mono)[::step].astype(np.float32)
    rate = sample_rate / step
    hop = max(1, SCRATCH_HOP // step)
    size = max(256, SCRATCH_FFT // step)
    spectrum = np.abs(librosa.stft(mono, n_fft=size, hop_length=hop))
    harmonic, _ = librosa.decompose.hpss(spectrum, margin=SCRATCH_MARGIN)
    hz = librosa.fft_frequencies(sr=rate, n_fft=size)
    low, high = SCRATCH_VOICE_HZ
    band = harmonic[(hz >= low) & (hz <= high)]
    return band.sum(axis=0), spectrum[(hz >= low) & (hz <= high)].sum(axis=0)


def scratch_samples(mono, sample_rate, first, last, beat_length):
    region = mono[first:last].astype(np.float32)
    if region.shape[0] < beat_length or not np.any(region):
        return []
    sung, total = _sung(region, sample_rate)
    hold = max(1, int(SCRATCH_HOLD_BEATS * beat_length / SCRATCH_HOP))
    kernel = np.ones(hold) / hold
    ahead = np.convolve(sung, kernel, mode="full")[hold - 1 :][: sung.size]
    share = sung / np.maximum(total, 1e-9)
    rise = np.maximum(np.diff(sung, prepend=sung[:1]), 0.0)
    score = rise * ahead * share
    gap = max(1, beat_length // SCRATCH_HOP)
    starts = []
    for frame in np.argsort(-score):
        if score[frame] <= 0 or len(starts) == SCRATCH_SAMPLES:
            break
        start = first + int(frame) * SCRATCH_HOP
        if start + beat_length > last:
            continue
        if all(abs(start - other) >= gap * SCRATCH_HOP for other in starts):
            starts.append(start)
    if not starts:
        rms = [
            float(np.sqrt(np.mean(region[a : a + beat_length] ** 2)))
            for a in range(0, region.shape[0] - beat_length + 1, beat_length)
        ]
        starts.append(first + beat_length * int(np.argmax(rms)))
    return starts


def scratch_record(source, start, sample_rate, beat_length):
    length = int(
        min(
            SCRATCH_SAMPLE_BEATS * beat_length,
            SCRATCH_SAMPLE_MOST_S * sample_rate,
        )
    )
    piece = source[start : start + length].astype(np.float32)
    channels = []
    for c in range(piece.shape[1]):
        voice = librosa.effects.harmonic(
            piece[:, c],
            margin=SCRATCH_MARGIN,
            n_fft=SCRATCH_FFT,
            hop_length=SCRATCH_HOP,
        )
        channels.append(voice[: piece.shape[0]])
    voice = np.stack(channels, axis=1).astype(np.float32)
    for _pass in range(2):
        voice = _filtered(voice, sample_rate, "highpass", SCRATCH_LOW_CUT_HZ)
    voice = _soft_edges(voice, sample_rate, SCRATCH_EDGE_S)
    lead = np.zeros((SCRATCH_PAD, source.shape[1]), dtype=np.float32)
    return np.concatenate([lead, voice, lead])


def _vinyl(piece, sample_rate):
    piece = _filtered(piece, sample_rate, "highpass", SCRATCH_RUMBLE_HZ)
    body = _filtered(piece, sample_rate, "lowpass", SCRATCH_BODY_HZ)
    piece = piece + np.float32(SCRATCH_BODY) * body
    level = float(np.max(np.abs(piece))) if piece.size else 0.0
    if level > 0:
        piece = piece / np.float32(level)
    piece = np.tanh(SCRATCH_DRIVE * piece) / np.tanh(SCRATCH_DRIVE)
    piece = _filtered(piece, sample_rate, "lowpass", SCRATCH_TOP_HZ)
    return piece.astype(np.float32)


def _routines(events):
    groups = []
    for event in events:
        if groups and groups[-1][-1][2] == event[1]:
            groups[-1].append(event)
        else:
            groups.append([event])
    return groups


def _scratch(
    source, out, events, sample_rate, starts, beat_length, enter, rng=None
):
    ceiling = max(float(np.max(np.abs(source))) if source.size else 0.0, 1e-6)
    rng = rng if rng is not None else np.random.default_rng(0)
    records = {}
    for number, routine in enumerate(_routines(events)):
        sample = starts[number % len(starts)]
        if sample not in records:
            records[sample] = scratch_record(
                source, sample, sample_rate, beat_length
            )
        record = records[sample]
        most = SCRATCH_REACH_MOST * (record.shape[0] - 2 * SCRATCH_PAD)
        a, b = routine[0][1], routine[-1][2]
        moves, faders = [], []
        for fill, first, last, _mix in routine:
            enter()
            length = last - first
            reach = min(most, SCRATCH_REACH_SHARE * length)
            offsets, fader = scratch_motion(
                fill, length, reach, rng, sample_rate
            )
            moves.append(offsets)
            faders.append(fader)
        piece = _render(
            record,
            SCRATCH_PAD,
            np.concatenate(moves),
            np.concatenate(faders),
            sample_rate,
            rng,
        )
        piece = _vinyl(piece, sample_rate)
        heard = np.max(np.abs(piece), axis=1) > SCRATCH_HEARD
        level = _rms(piece[heard])
        length = b - a
        around = SCRATCH_GAP_LEVEL * _rms(source[max(0, a - 2 * length) : a])
        if level > 0:
            mix = routine[0][3]
            target = SCRATCH_LEVEL * mix * max(_rms(source[a:b]), around)
            piece *= np.float32(target / level)
        mixed = source[a:b] * np.float32(SCRATCH_BED) + piece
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
    beat_length = int(np.median(np.diff(places)))
    if style == GLITCH:
        downbeats = np.array([edges[0] for _bar, edges in bars])
        summary = _glitch(
            source,
            out,
            events,
            sample_rate,
            rng,
            lambda: enter(stage),
            downbeats,
            beat_length,
        )
    else:
        starts = scratch_samples(mono, sample_rate, first, last, beat_length)
        summary = _scratch(
            source,
            out,
            events,
            sample_rate,
            starts,
            beat_length,
            lambda: enter(stage),
            rng,
        )
    if cancelled is not None and cancelled():
        raise clip_polish.ClipFixCancelled(stage)
    path = clip_polish.fixed_clip_path(clip.path, f"{style}{seed}", folder)
    clip_polish._write(path, out, sample_rate)
    result.update(path=path, made=[path], summary=summary, events=events)
    return result
