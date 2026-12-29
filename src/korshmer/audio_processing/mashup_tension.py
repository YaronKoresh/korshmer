from dataclasses import dataclass

import numpy as np

from korshmer.audio_processing import dynamic_eq, mashup

FEW_VOICES = 5
CYCLE = 3
SHORT_CYCLE = 2
BUILD_BARS = 8
SHORT_BUILD_BARS = 4
GAP_BEATS = 1.0
EDGE_S = 0.012
OPEN_HZ = 20000.0
CLOSED_HZ = 450.0
BUILD_LOW_CUT_HZ = 320.0
DEEP_HZ = 20.0
LEVEL_DB = 9.0
MOST_EVEN_DB = 8.0
CLASH_DB = -12.0
CALM, RISE, PEAK = "calm", "rise", "peak"
ENERGY = {
    "intro": (0.05, 0.3),
    CALM: (0.25, 0.4),
    RISE: (0.5, 0.8),
    PEAK: (1.0, 1.0),
    "release": (0.8, 0.35),
    "break": (0.3, 0.4),
    "bridge": (0.1, 0.5),
    "outro": (0.8, 0.05),
}
ROLL_STEPS = ((0.5, 1.0), (0.75, 0.5), (0.9, 0.25), (1.01, 0.125))
ROLL_DB = (-22.0, -7.0)
NOISE_DB = (-42.0, -15.0)
TONE_DB = (-46.0, -21.0)
TONE_HZ = (220.0, 880.0)
SNARE_S = 0.12
IMPACT_S = 2.4
CRASH_DB = -10.0
BOOM_DB = -7.0
BOOM_HZ = (70.0, 36.0)


@dataclass(frozen=True)
class Plan:
    energy: np.ndarray
    builds: tuple
    clashes: np.ndarray
    spans: tuple


def stages(parts):
    out = [None] * len(parts)
    sung = [
        number
        for number, part in enumerate(parts)
        if part.vocal is not None and part.kind != "bridge"
    ]
    size = SHORT_CYCLE if len(sung) <= FEW_VOICES else CYCLE
    cycle = []
    for place, number in enumerate(sung):
        cycle.append(number)
        after = sung[place + 1 : place + 2]
        returns = "bridge" in [
            part.kind
            for part in parts[number + 1 : after[0] if after else len(parts)]
        ]
        full = len(cycle) >= size and parts[number].kind == "chorus"
        ends = not after or returns or len(cycle) > size
        if not (full or ends):
            continue
        for step, member in enumerate(cycle):
            left = len(cycle) - 1 - step
            out[member] = (
                PEAK if not left else RISE if left == 1 and step else CALM
            )
        cycle = []
    return out


def flowing(parts):
    found = stages(parts)
    out = []
    last = None
    for part, stage in zip(parts, found, strict=True):
        rests = part.kind == "release" and last in (CALM, RISE)
        if stage is not None:
            last = stage
        if not rests:
            out.append(part)
    return out


def plan_of(parts, clashing=()):
    found = stages(parts)
    energy, builds, clashes, spans = [], [], [], []
    at = 0
    for number, part in enumerate(parts):
        low, high = ENERGY.get(found[number] or part.kind, (0.4, 0.4))
        before = energy[-1] if energy else low
        after = found[number + 1] if number + 1 < len(parts) else None
        if found[number] is None and part.kind == "break":
            low = before if before < ENERGY[PEAK][0] else low
            high = max(low, high)
        curve = np.linspace(low, high, part.bars)
        if after == PEAK and found[number] != PEAK:
            bars = min(BUILD_BARS, part.bars)
            if bars >= SHORT_BUILD_BARS:
                builds.append((at + part.bars - bars, bars))
                start = curve[-bars]
                curve[-bars:] = np.linspace(start, max(0.85, high), bars)
        energy.extend(curve)
        clashes.extend([number in clashing] * part.bars)
        spans.append((at, part.bars))
        at += part.bars
    return Plan(
        np.asarray(energy),
        tuple(builds),
        np.asarray(clashes, dtype=bool),
        tuple(spans),
    )


def _by_frame(values, total, bar, glide=1.0):
    from scipy.ndimage import uniform_filter1d

    frames = dynamic_eq.frames_of(total)
    bars = np.arange(frames) * dynamic_eq.HOP / bar
    at = np.minimum(bars.astype(np.int64), len(values) - 1)
    size = max(1, int(glide * bar / dynamic_eq.HOP / 2))
    return uniform_filter1d(
        np.asarray(values, dtype=np.float64)[at], size, mode="nearest"
    ), bars


def _curves(plan, total, bar):
    energy, bars = _by_frame(plan.energy, total, bar)
    exact = plan.energy[np.minimum(bars.astype(np.int64), len(plan.energy) - 1)]
    for edge in 1 + np.flatnonzero(
        (plan.energy[1:] >= 1.0) & (plan.energy[:-1] < 1.0)
    ):
        here = (bars >= edge - 0.5) & (bars < edge + 0.5)
        energy[here] = exact[here]
    low = np.full(len(bars), DEEP_HZ)
    for first, count in plan.builds:
        share = (bars - first) / count
        here = (share >= 0) & (share < 1)
        low[here] = DEEP_HZ * (BUILD_LOW_CUT_HZ / DEEP_HZ) ** share[here]
        energy[here] = np.maximum(energy[here], 0.35 + 0.55 * share[here])
    opened = np.clip(energy / 0.95, 0.0, 1.0)
    high = CLOSED_HZ * (OPEN_HZ / CLOSED_HZ) ** opened
    high[energy >= 0.95] = 4 * OPEN_HZ
    level = -LEVEL_DB * (1.0 - np.clip(energy, 0.0, 1.0)) ** 1.5
    return low, high, level


def _even_db(music, plan, bar):
    levels = np.array(
        [
            mashup._db(
                mashup._rms(music[at * bar : (at + bars) * bar]) ** 2 + 1e-12
            )
            for at, bars in plan.spans
        ]
    )
    usual = np.median(levels)
    gains = np.clip(usual - levels, -MOST_EVEN_DB, MOST_EVEN_DB)
    return np.repeat(gains, [bars for _at, bars in plan.spans])


def shaped(music, plan, bar):
    low, high, level = _curves(plan, len(music), bar)
    even = _even_db(music, plan, bar)
    level = level + _by_frame(even, len(music), bar, 0.1)[0]
    scoop = None
    if plan.clashes.any():
        scoop = CLASH_DB * _by_frame(plan.clashes, len(music), bar, 0.25)[0]
    out = dynamic_eq.swept(music, mashup.SAMPLE_RATE, low, high, scoop)
    places = np.arange(len(level)) * dynamic_eq.HOP
    gain = np.interp(np.arange(len(music)), places, level)
    return out * (10 ** (gain / 20)).astype(np.float32)[:, None]


def _noise(length, seed, low_hz, high_hz):
    from scipy.signal import butter, sosfilt

    noise = np.random.default_rng(seed).standard_normal((length, 2))
    sos = butter(
        2,
        (low_hz, high_hz),
        "bandpass",
        fs=mashup.SAMPLE_RATE,
        output="sos",
    )
    out = sosfilt(sos, noise, axis=0)
    return out / (mashup._rms(out) + 1e-9)


def _snare(seed):
    rate = mashup.SAMPLE_RATE
    length = int(SNARE_S * rate)
    time = np.arange(length) / rate
    body = np.sin(2 * np.pi * 190.0 * time) * np.exp(-time / 0.03)
    rattle = (
        _noise(length, seed, 900.0, 9000.0) * np.exp(-time / 0.035)[:, None]
    )
    hit = 0.6 * rattle + body[:, None]
    hit[: rate // 1000] *= np.linspace(0, 1, rate // 1000)[:, None]
    fall = rate // 200
    hit[-fall:] *= np.linspace(1, 0, fall)[:, None]
    return hit / np.max(np.abs(hit))


def _amount(levels_db, share):
    return 10 ** (np.interp(share, (0.0, 1.0), levels_db) / 20)


def rise(length, beat, seed=0):
    rate = mashup.SAMPLE_RATE
    quiet = max(1, length - int(GAP_BEATS * beat))
    share = np.arange(length) / quiet
    curve = np.minimum(share, 1.0)
    noise = _noise(length, seed, 1500.0, 14000.0)
    out = noise * _amount(NOISE_DB, curve)[:, None]
    low, high = TONE_HZ
    pitch = low * (high / low) ** curve
    phase = 2 * np.pi * np.cumsum(pitch) / rate
    tone = np.sin(phase) + 0.3 * np.sin(2 * phase)
    out += (tone * _amount(TONE_DB, curve))[:, None]
    hit = _snare(seed)
    at = 0.0
    while at < quiet:
        here = int(round(at))
        done = here / quiet
        size = min(len(hit), quiet - here)
        out[here : here + size] += hit[:size] * _amount(ROLL_DB, done)
        step = next(step for until, step in ROLL_STEPS if done < until)
        at += step * beat
    edge = min(quiet, int(EDGE_S * rate))
    out[quiet - edge : quiet] *= np.linspace(1, 0, edge)[:, None]
    out[quiet:] = 0.0
    return out.astype(np.float32)


def impact(seed=0):
    rate = mashup.SAMPLE_RATE
    length = int(IMPACT_S * rate)
    time = np.arange(length) / rate
    crash = _noise(length, seed, 3000.0, 15000.0)
    crash *= (np.exp(-time / 0.5) * 10 ** (CRASH_DB / 20) / 2)[:, None]
    high, low = BOOM_HZ
    pitch = low + (high - low) * np.exp(-time / 0.12)
    boom = np.sin(2 * np.pi * np.cumsum(pitch) / rate) * np.exp(-time / 0.35)
    out = crash + (boom * 10 ** (BOOM_DB / 20))[:, None]
    edge = rate // 500
    out[:edge] *= np.linspace(0, 1, edge)[:, None]
    fall = rate // 20
    out[-fall:] *= np.linspace(1, 0, fall)[:, None]
    return out.astype(np.float32)


def with_builds(music, plan, bar, beat):
    if not plan.builds:
        return music
    out = music.copy()
    peaks = plan.energy >= 1.0
    loud = [
        mashup._rms(music[k * bar : (k + 1) * bar])
        for k in np.flatnonzero(peaks)
    ]
    level = 3.0 * float(np.median(loud)) if loud else 0.0
    gap = int(GAP_BEATS * beat)
    edge = int(EDGE_S * mashup.SAMPLE_RATE)
    for number, (first, bars) in enumerate(plan.builds):
        start, end = first * bar, (first + bars) * bar
        out[end - gap - edge : end - gap] *= mashup._ramp(edge, False)[:, None]
        out[end - gap : end] = 0.0
        out[start:end] += level * rise(end - start, beat, number)
        hit = level * impact(number)
        room = min(len(hit), len(out) - end)
        out[end : end + room] += hit[:room]
    return out
