import math
from dataclasses import dataclass

import numpy as np

SEMITONE = 2.0 ** (1.0 / 12.0)
SETTLE_ROUNDS = 8
SETTLED = 1e-9
NATURAL_PULSE_BPM = 120.0
PULSE_WEIGHT = 0.1
OTHER_PULSE_OCTAVES = 0.75
MOST_STRETCH = SEMITONE**4
BUSIEST_EVENTS_PER_S = 10.0
CALMEST_EVENTS_PER_S = 2.0
FASTEST_BEAT_BPM = 200.0
SLOWEST_BEAT_BPM = 60.0
DENSITY_WINDOW_S = 2.0
DENSITY_STEP_S = 1.0
BUSY_PERCENTILE = 90.0


@dataclass(frozen=True)
class TempoChoices:
    balanced: float
    faster: float
    slower: float
    slowest: float | None = None
    fastest: float | None = None
    natural: bool = False
    best: float | None = None


def same_pulse(bpm, near):
    distance = math.log2(float(near) / float(bpm))
    steps = 0
    while distance - steps > OTHER_PULSE_OCTAVES:
        steps += 1
    while distance - steps < -OTHER_PULSE_OCTAVES:
        steps -= 1
    return float(bpm) * 2.0**steps


def _usable(tempos):
    found = [
        (float(bpm), max(0.0, float(weight)))
        for bpm, weight in tempos
        if bpm is not None and math.isfinite(bpm) and bpm > 0.0
    ]
    if found and sum(weight for _, weight in found) <= 0.0:
        found = [(bpm, 1.0) for bpm, _ in found]
    return found


def balanced_tempo(tempos):
    found = _usable(tempos)
    if not found:
        return None
    total = sum(weight for _, weight in found)
    centre = max(found, key=lambda pair: pair[1])[0]
    for _ in range(SETTLE_ROUNDS):
        moved = math.exp(
            sum(
                weight * math.log(same_pulse(bpm, centre))
                for bpm, weight in found
            )
            / total
        )
        if abs(moved - centre) <= SETTLED * centre:
            return moved
        centre = moved
    return centre


def event_rates(onset_times, length_s):
    times = np.asarray(onset_times, dtype=np.float64)
    last = max(float(length_s) - DENSITY_WINDOW_S, 0.0)
    starts = np.arange(0.0, last + 1e-9, DENSITY_STEP_S)
    counts = [
        np.count_nonzero((times >= start) & (times < start + DENSITY_WINDOW_S))
        for start in starts
    ]
    rates = np.asarray(counts, dtype=np.float64) / DENSITY_WINDOW_S
    return rates[rates > 0.0]


def tempo_range(bpm, onset_times, length_s):
    bpm = float(bpm)
    rates = event_rates(onset_times, length_s)
    fastest = bpm * min(MOST_STRETCH, FASTEST_BEAT_BPM / bpm)
    slowest = bpm * max(1.0 / MOST_STRETCH, SLOWEST_BEAT_BPM / bpm)
    if len(rates):
        busy = float(np.percentile(rates, BUSY_PERCENTILE))
        calm = float(np.median(rates))
        fastest = min(fastest, bpm * BUSIEST_EVENTS_PER_S / busy)
        slowest = max(slowest, bpm * CALMEST_EVENTS_PER_S / calm)
    return min(slowest, bpm), max(fastest, bpm)


def shared_range(ranges, centre):
    found = [
        (float(bpm), float(low), float(high))
        for bpm, low, high in ranges
        if bpm and math.isfinite(bpm) and bpm > 0.0
    ]
    if not found:
        return None
    lows, highs = [], []
    for bpm, low, high in found:
        fold = same_pulse(bpm, centre) / bpm
        lows.append(low * fold)
        highs.append(high * fold)
    slowest, fastest = max(lows), min(highs)
    return (slowest, fastest) if slowest <= fastest else None


def whole(bpm):
    return float(max(1, math.floor(float(bpm) + 0.5)))


def stretch_cost(bpm, tempos):
    found = _usable(tempos)
    total = sum(weight for _, weight in found)
    return (
        sum(
            weight * abs(math.log2(bpm / same_pulse(recorded, bpm)))
            for recorded, weight in found
        )
        / total
    )


def best_of(options, tempos):
    """The option that bends the recordings least, and among near ties
    the one closest to a natural pulse."""

    def cost(bpm):
        pulse = abs(math.log2(bpm / NATURAL_PULSE_BPM))
        return stretch_cost(bpm, tempos) + PULSE_WEIGHT * pulse

    return min(options, key=lambda bpm: (round(cost(bpm), 9), bpm))


def tempo_choices(tempos, ranges=None):
    balanced = balanced_tempo(tempos)
    if balanced is None:
        return None
    limits = shared_range(ranges, balanced) if ranges else None
    if limits is None:
        slower, faster = balanced / SEMITONE, balanced * SEMITONE
        slowest, fastest = slower / SEMITONE, faster * SEMITONE
    else:
        slowest, fastest = limits
        balanced = 0.5 * (slowest + fastest)
        slower = 0.5 * (slowest + balanced)
        faster = 0.5 * (balanced + fastest)
    slowest, slower, balanced, faster, fastest = (
        whole(bpm) for bpm in (slowest, slower, balanced, faster, fastest)
    )
    return TempoChoices(
        balanced=balanced,
        faster=faster,
        slower=slower,
        slowest=slowest,
        fastest=fastest,
        natural=limits is not None,
        best=best_of((slowest, slower, balanced, faster, fastest), tempos),
    )
