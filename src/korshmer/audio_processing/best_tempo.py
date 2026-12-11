import math
from dataclasses import dataclass

SEMITONE = 2.0 ** (1.0 / 12.0)
SETTLE_ROUNDS = 8
SETTLED = 1e-9
DECIMALS = 2
OTHER_PULSE_OCTAVES = 0.75


@dataclass(frozen=True)
class TempoChoices:
    balanced: float
    faster: float
    slower: float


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


def tempo_choices(tempos):
    balanced = balanced_tempo(tempos)
    if balanced is None:
        return None
    return TempoChoices(
        balanced=round(balanced, DECIMALS),
        faster=round(balanced * SEMITONE, DECIMALS),
        slower=round(balanced / SEMITONE, DECIMALS),
    )
