import numpy as np

from korshmer.audio_processing import mashup, mashup_tension

KINDS = (
    "sweep",
    "stutter",
    "climb",
    "scratch",
    "roll",
    "reverse",
    "pull",
    "pulse",
)
GAP_BEATS = {
    "sweep": 1.0,
    "stutter": 0.5,
    "climb": 1.0,
    "scratch": 1.0,
    "roll": 2.0,
    "reverse": 0.5,
    "pull": 1.0,
    "pulse": 1.0,
}
ACTIVE_BARS = {"stutter": 4, "scratch": 4, "reverse": 4, "pull": 2}
STUTTER_STEPS = ((0.5, 1.0), (0.75, 0.5), (0.9, 0.25), (1.01, 0.125))
CLIMB_STEPS = ((0.5, 0.5), (1.01, 0.25))
SCALE = (0, 2, 4, 7, 9)
CLIMB_FROM_HZ = 261.63
CLIMB_NOTES = 15
CLIMB_DB = (-34.0, -17.0)
ROLL_DB = (-22.0, -8.0)
REVERSE_DB = (-34.0, -11.0)
PULSE_DB = (-32.0, -14.0)
PULSE_HZ = (400.0, 5000.0)
SCRATCH_DB = (-9.0, -1.0)
SCRATCH_FROM_BEATS = 2.0
REVERSE_HZ = (180.0, 10000.0)
SLOWEST = 0.3
HEARD_FROM_HZ = 80.0
WEAK_SLICE = 0.75
MOST_EVEN = 3.2
LOUDEST_BEATS = 4.0
END_UNDER_DB = {"climb": -19.0, "pulse": -16.0, "roll": -13.0, "reverse": -13.0}
NOTE_FALL_S = 0.16
EDGE_S = 0.004
IMPACT_SIZES = (1.0, 0.75, 1.25)


def kind_of(number):
    return KINDS[number % len(KINDS)]


def gap_of(number, beat):
    return int(GAP_BEATS[kind_of(number)] * beat)


def _soft_ends(piece):
    edge = min(len(piece) // 4, int(EDGE_S * mashup.SAMPLE_RATE))
    if edge:
        piece[:edge] *= mashup._ramp(edge, True)[:, None]
        piece[-edge:] *= mashup._ramp(edge, False)[:, None]
    return piece


def _steps(length, beat, steps):
    at = 0.0
    while at < length:
        size = next(size for until, size in steps if at / length < until)
        yield int(round(at)), int(round(size * beat))
        at += size * beat


def _hits(length, beat, seed):
    out = np.zeros((length, 2))
    hit = mashup_tension._snare(seed)
    for at, _size in _steps(length, beat, mashup_tension.ROLL_STEPS):
        room = min(len(hit), length - at)
        level = mashup_tension._amount(ROLL_DB, at / length)
        out[at : at + room] += hit[:room] * level
    return out


def _climb(length, beat):
    rate = mashup.SAMPLE_RATE
    out = np.zeros((length, 2))
    notes = list(_steps(length, beat, CLIMB_STEPS))
    size = int(NOTE_FALL_S * 4 * rate)
    time = np.arange(size) / rate
    for number, (at, _size) in enumerate(notes):
        step = int(number / len(notes) * CLIMB_NOTES)
        octave, degree = divmod(step, len(SCALE))
        pitch = CLIMB_FROM_HZ * 2 ** (octave + SCALE[degree] / 12)
        note = sum(
            np.sin(2 * np.pi * pitch * part * time) / part for part in (1, 2, 3)
        ) * np.exp(-time / NOTE_FALL_S)
        room = min(size, length - at)
        note = _soft_ends(np.repeat(note[:room, None], 2, axis=1))
        side = 0.75 if number % 2 else 1.0
        note *= (side, 1.75 - side)
        out[at : at + room] += note * mashup_tension._amount(
            CLIMB_DB, at / length
        )
    return out


def _pulse(length, beat, seed):
    share = np.arange(length) / length
    noise = mashup_tension._noise(length, seed, *PULSE_HZ)
    turns = np.where(share < 0.5, 2.0, 4.0)
    phase = np.cumsum(turns / beat) % 1.0
    gate = np.clip(1.6 * np.sin(np.pi * phase) ** 2 - 0.3, 0.0, 1.0)
    return noise * (gate * mashup_tension._amount(PULSE_DB, share))[:, None]


def _reversed(drop, length):
    if len(drop) < length:
        return np.zeros((length, 2))
    heard = drop[:length][::-1].astype(np.float64)
    heard = mashup._band(heard.astype(np.float32), *REVERSE_HZ)
    heard = heard / (mashup._rms(heard) + 1e-9)
    share = np.arange(length) / length
    return heard * mashup_tension._amount(REVERSE_DB, share)[:, None]


def _heard(sound):
    if len(sound) < mashup.SAMPLE_RATE // 100:
        return mashup._rms(sound)
    return mashup._rms(sound - mashup._band(sound, None, HEARD_FROM_HZ))


def _evened(sound, level, beat):
    count = len(sound) // int(beat)
    if level <= 0 or not count:
        return sound
    rows = sound[: count * int(beat)].reshape(count, int(beat), -1)
    levels = np.array([_heard(row) for row in rows])
    gains = np.clip(level / (levels + 1e-9), 1.0, MOST_EVEN)
    places = (np.arange(count) + 0.5) * int(beat)
    curve = np.interp(np.arange(len(sound)), places, gains)
    return sound * curve.astype(np.float32)[:, None]


def _fullness(piece, source):
    return min(
        mashup._rms(piece) / (mashup._rms(source) + 1e-9),
        _heard(piece) / (_heard(source) + 1e-9),
    )


def _strongest(source, size):
    last = max(0, len(source) - size)
    count = max(1, int(round(len(source) / size)))
    starts = np.linspace(0, last, count).astype(int)
    pieces = [source[at : at + size] for at in starts]
    return max(pieces, key=lambda piece: _fullness(piece, source))


def _stuttered(bed, beat):
    length = len(bed)
    source = bed[: int(beat)].copy()
    out = np.zeros_like(bed)
    for at, size in _steps(length, beat, STUTTER_STEPS):
        room = min(size, length - at)
        first = 0 if size >= len(source) else at % max(1, len(source) - size)
        first = first // size * size
        piece = source[first : first + room]
        if _fullness(piece, source) < WEAK_SLICE:
            piece = _strongest(source, size)[:room]
        piece = _soft_ends(piece.copy())
        out[at : at + len(piece)] = piece
    level = mashup._rms(bed) / (mashup._rms(out) + 1e-9)
    return _evened(out * np.float32(level), _heard(bed), beat)


def _slowed(bed, slowest=SLOWEST):
    length = len(bed)
    speed = np.linspace(1.0, slowest, length)
    places = np.minimum(np.cumsum(speed), length - 1)
    grid = np.arange(length)
    return np.column_stack(
        [np.interp(places, grid, side) for side in bed.T]
    ).astype(np.float32)


def _scratched(bed, record, beat):
    length = len(bed)
    out = np.zeros_like(bed)
    size = int(SCRATCH_FROM_BEATS * beat)
    at, turn = 0, 0
    while at + size <= length and len(record) >= 2 * size:
        gain = mashup_tension._amount(SCRATCH_DB, at / length)
        level = mashup._rms(bed[at : at + size]) * gain
        out[at : at + size] = mashup.scratch_cue(
            record[: 2 * size], size, level, turn
        )
        at += size
        turn += 1
        if at / length >= 0.5:
            size = int(beat)
    return out


def _landed(before, after, beat):
    edge = min(int(beat / 2), len(before) // 2)
    mix = np.ones(len(before), dtype=np.float32)
    mix[:edge] = mashup._ramp(edge, True)
    return before * (1 - mix[:, None]) + after * mix[:, None]


def _heard_at(kind, sound, beat, level):
    end = mashup._rms(sound[-int(LOUDEST_BEATS * beat) :])
    if end <= 0:
        return sound
    return sound * level * 10 ** (END_UNDER_DB[kind] / 20) / end


def shaped(kind, bed, drop, bar, beat, level, seed):
    length = len(bed)
    if kind == "sweep":
        return bed, level * mashup_tension.rise(length, beat, seed, 0.0)
    active = min(length, ACTIVE_BARS.get(kind, 8) * bar)
    first = length - active
    added = np.zeros((length, 2))
    out = bed
    if kind == "roll":
        added[first:] = _heard_at(kind, _hits(active, beat, seed), beat, level)
    elif kind == "climb":
        added[first:] = _heard_at(kind, _climb(active, beat), beat, level)
    elif kind == "pulse":
        added[first:] = _heard_at(kind, _pulse(active, beat, seed), beat, level)
    elif kind == "reverse":
        added[first:] = _heard_at(kind, _reversed(drop, active), beat, level)
    elif kind == "scratch":
        added[first:] = _scratched(bed[first:], drop, beat)
    elif kind == "stutter":
        out = bed.copy()
        chopped = _stuttered(bed[first:], beat)
        out[first:] = _landed(bed[first:], chopped, beat)
    elif kind == "pull":
        out = bed.copy()
        slowed = _evened(_slowed(bed[first:]), _heard(bed[first:]), beat)
        out[first:] = _landed(bed[first:], slowed, beat)
    return out, added


def landing(number):
    return mashup_tension.impact(
        number, IMPACT_SIZES[number % len(IMPACT_SIZES)]
    )
