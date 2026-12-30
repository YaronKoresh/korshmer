import numpy as np

from korshmer.audio_processing import mashup

FRAME = 512
SOUNDING_DB = 30.0
JOIN_S = 0.06
PAUSE_S = 0.35
SHORT_BIT_S = 0.3
LONE_BIT_S = 0.6
WEAK_BIT_DB = 9.0
BROKEN_BITS = 3
LEAD_IN_S = 0.06
FADE_S = 0.35
SUDDEN_S = 0.12
SUDDEN_FROM_DB = 10.0
CUT_S = 0.02
EFFECT_EVERY = 3
MOST_EFFECT_BEATS = 2.0
SLICE_BEATS = 0.25
SLICE_DROP_DB = 2.5
DROPOUT_DB = 14.0
DROPOUT_S = (0.05, 0.6)
DROPOUTS_IN_BAR = 2
NEAR_BARS = (-2, -1, 1, 2)


def _frames(seconds):
    return max(1, int(round(seconds * mashup.SAMPLE_RATE / FRAME)))


def _levels(audio):
    count = len(audio) // FRAME
    mono = np.asarray(mashup._mono(audio[: count * FRAME]), dtype=np.float64)
    return mashup._db(np.mean(mono.reshape(count, FRAME) ** 2, axis=1))


def _runs(flags):
    padded = np.concatenate([[False], flags, [False]]).astype(np.int8)
    steps = np.diff(padded)
    return list(
        zip(
            np.flatnonzero(steps == 1).tolist(),
            np.flatnonzero(steps == -1).tolist(),
            strict=True,
        )
    )


def _joined(runs, gap):
    out = []
    for first, last in runs:
        if out and first - out[-1][1] <= gap:
            out[-1] = (out[-1][0], last)
        else:
            out.append((first, last))
    return out


def _bits(levels):
    heard = levels[levels > mashup.SILENT_DB / 2]
    if not heard.size:
        return [], 0.0
    loud = float(np.percentile(heard, 95))
    return _joined(_runs(levels > loud - SOUNDING_DB), _frames(JOIN_S)), loud


def broken_spots(levels):
    bits, loud = _bits(levels)
    weak = [
        float(levels[first:last].max()) < loud - WEAK_BIT_DB
        and last - first <= _frames(SHORT_BIT_S)
        for first, last in bits
    ]
    spots = []
    number = 0
    while number < len(bits):
        end = number
        while end < len(bits) and weak[end]:
            if end > number and bits[end][0] - bits[end - 1][1] > _frames(
                PAUSE_S
            ):
                break
            end += 1
        if end - number >= BROKEN_BITS:
            spots.append((bits[number][0], bits[end - 1][1]))
        number = max(end, number + 1)
    for number, (first, last) in enumerate(bits):
        before = bits[number - 1][1] if number else -_frames(PAUSE_S)
        after = bits[number + 1][0] if number + 1 < len(bits) else len(levels)
        lonely = min(first - before, after - last) >= _frames(PAUSE_S)
        faint = float(levels[first:last].max()) < loud - 2 * WEAK_BIT_DB
        if lonely and faint and last - first <= _frames(LONE_BIT_S):
            spots.append((first, last))
    return sorted(set(spots))


def _is_sudden(levels, first, last):
    top = float(levels[first:last].max())
    near = levels[max(first, last - _frames(SUDDEN_S)) : last]
    return float(near.max()) > top - SUDDEN_FROM_DB


def _repeated(voice, end, length, beat):
    size = min(int(SLICE_BEATS * beat), end)
    starts = range(max(0, end - 4 * size), end - size + 1, max(1, size // 2))
    best = max(starts, key=lambda at: mashup._rms(voice[at : at + size]))
    piece = voice[best : best + size].copy()
    edge = min(size // 4, int(0.004 * mashup.SAMPLE_RATE))
    piece[:edge] *= mashup._ramp(edge, True)[:, None]
    piece[-edge:] *= mashup._ramp(edge, False)[:, None]
    times = -(-length // size)
    drops = 10 ** (-SLICE_DROP_DB * np.arange(times) / 20)
    gains = np.repeat(drops, size)[:length].astype(np.float32)
    return np.tile(piece, (times, 1))[:length] * gains[:, None]


def _effect(voice, end, length, beat, turn):
    if turn % 2 == 0 and end >= 2 * length:
        record = voice[end - 2 * length : end]
        level = mashup._rms(record)
        return "scratch", mashup.scratch_cue(record, length, level, turn // 2)
    return "glitch", _repeated(voice, end, length, beat)


def _faded_out(out, first, last, seconds):
    size = min(last - first, int(seconds * mashup.SAMPLE_RATE))
    if size > 0:
        out[last - size : last] *= mashup._ramp(size, False)[:, None]


def clean_stops(piece, beat, made, answered=()):
    levels = _levels(piece)
    broken = broken_spots(levels)
    kept = levels.copy()
    for first, last in broken:
        kept[first:last] = mashup.SILENT_DB
    phrases = _joined(_bits(kept)[0], _frames(PAUSE_S))
    if not phrases:
        return piece
    lead = int(LEAD_IN_S * mashup.SAMPLE_RATE)
    gate = np.zeros(len(piece), dtype=np.float32)
    for first, last in phrases:
        start = max(0, first * FRAME - lead)
        end = len(piece) if last >= len(levels) - 1 else last * FRAME
        gate[start:end] = 1.0
        if first:
            gate[start : start + lead] = mashup._ramp(lead, True)
    out = piece * gate[:, None]
    quarter = beat / 4
    for number, (first, last) in enumerate(phrases):
        if last >= len(levels) - 1:
            continue
        end = last * FRAME
        following = (
            phrases[number + 1][0] * FRAME - lead
            if number + 1 < len(phrases)
            else len(piece)
        )
        following = min(
            [following, *(spot for spot in answered if spot >= end)]
        )
        repair = any(end <= spot * FRAME <= following for spot, _last in broken)
        abrupt = _is_sudden(levels, first, last)
        at = int(np.ceil(end / quarter) * quarter)
        room = following - at - int(quarter)
        room = min(room, (end - first * FRAME) // 2)
        beats = min(MOST_EFFECT_BEATS, np.floor(2 * room / beat) / 2)
        wanted = repair or (abrupt and made["sudden"] % EFFECT_EVERY == 0)
        made["sudden"] += abrupt
        length = int(beats * beat)
        if not wanted or length <= 0 or last - first < _frames(LONE_BIT_S):
            _faded_out(out, first * FRAME, end, FADE_S)
            continue
        kind, sound = _effect(piece, end, length, beat, made["turn"])
        _faded_out(out, first * FRAME, end, CUT_S)
        out[at : at + length] = sound
        made["turn"] += 1
        made[kind] += 1
    return out


def dropouts(levels, frames_in_bar):
    bars = int(len(levels) / frames_in_bar)
    if bars < 3:
        return []
    size = int(frames_in_bar)
    grid = np.stack(
        [levels[int(b * frames_in_bar) :][:size] for b in range(bars)]
    )
    shortest, longest = (_frames(seconds) for seconds in DROPOUT_S)
    found = []
    for bar in range(bars):
        near = [bar + step for step in NEAR_BARS if 0 <= bar + step < bars]
        usual = np.min(np.sort(grid[near], axis=0)[len(near) // 2 :], axis=0)
        heard = usual > np.percentile(grid[near], 90) - SOUNDING_DB
        holes = [
            run
            for run in _runs((grid[bar] < usual - DROPOUT_DB) & heard)
            if shortest <= run[1] - run[0] <= longest
        ]
        if len(holes) >= DROPOUTS_IN_BAR:
            found.append((bar, holes[0][0] / size, holes[-1][1] / size))
    return found


def mended_music(piece, start, bar, beat, made):
    from korshmer.audio_processing import clip_versions

    inside = piece[start:]
    holes = dropouts(_levels(inside), bar / FRAME)
    broken = {number for number, _first, _last in holes}
    for number, first, last in holes:
        source = next(
            (
                number + step
                for step in (-1, 1, -2, 2)
                if number + step not in broken
                and 0 <= number + step < len(inside) // bar
            ),
            None,
        )
        if source is None:
            continue
        lo = int(first * bar // beat * beat)
        hi = min(bar, int(np.ceil(last * bar / beat) * beat))
        clean = inside[source * bar : (source + 1) * bar].copy()
        sound = clip_versions._stutter(
            clean,
            lo,
            hi - lo,
            mashup.SAMPLE_RATE,
            {
                "beat": max(1, int(beat)),
                "downbeat": 0,
                "rng": np.random.default_rng(number),
            },
        )
        wanted = mashup._rms(clean[lo:hi])
        sound = sound * (wanted / (mashup._rms(sound) + 1e-9))
        edge = min((hi - lo) // 4, int(CUT_S * mashup.SAMPLE_RATE))
        mix = np.ones(hi - lo, dtype=np.float32)
        mix[:edge] = mashup._ramp(edge, True)
        mix[-edge:] = mashup._ramp(edge, False)
        here = slice(number * bar + lo, number * bar + hi)
        inside[here] = inside[here] * (1 - mix[:, None]) + sound * mix[:, None]
        made["glitch"] += 1
    return piece


def counts():
    return {"scratch": 0, "glitch": 0, "sudden": 0, "turn": 0}
