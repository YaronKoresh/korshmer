import math

from korshmer.constants import NOTE_NAMES, SCALES

OCTAVE = 12
DEFAULT_SCALE = "Major"
SHIFTS = tuple(sorted(range(-5, 7), key=lambda shift: (abs(shift), shift)))
NEAREST_STEPS = (0, -1, 1, -2, 2)
IN_KEY_SHARE = 0.85
LOOP_SHARE = 0.5
MOST_REPEATS = 512
EDGE_S = 1e-6


def scale_classes(root, scale):
    home = NOTE_NAMES.index(root) if root in NOTE_NAMES else 0
    steps = SCALES.get(scale, SCALES[DEFAULT_SCALE])
    return frozenset((home + step) % OCTAVE for step in steps)


def key_shift(notes, classes):
    held = [0.0] * OCTAVE
    for pitch, duration in notes:
        held[int(pitch) % OCTAVE] += float(duration)

    def inside(shift):
        return sum(
            held[tone]
            for tone in range(OCTAVE)
            if (tone + shift) % OCTAVE in classes
        )

    if inside(0) >= IN_KEY_SHARE * sum(held):
        return 0
    return max(SHIFTS, key=lambda shift: round(inside(shift), 6))


def in_key(pitch, classes):
    for step in NEAREST_STEPS:
        if (pitch + step) % OCTAVE in classes:
            return pitch + step
    return pitch


def fitted_pitches(notes, root, scale):
    notes = list(notes)
    classes = scale_classes(root, scale)
    shift = key_shift(notes, classes)
    return shift, [in_key(int(pitch) + shift, classes) for pitch, _d in notes]


def loop_offsets(first, last, end, bar_s, origin=0.0):
    if bar_s <= 0 or last <= first:
        return []
    start = origin + math.floor((first - origin) / bar_s + EDGE_S) * bar_s
    period = math.ceil((last - start) / bar_s - EDGE_S) * bar_s
    if period <= 0 or period > LOOP_SHARE * (end - start):
        return []
    count = math.ceil((end - start) / period - EDGE_S) - 1
    return [period * turn for turn in range(1, min(count, MOST_REPEATS) + 1)]
