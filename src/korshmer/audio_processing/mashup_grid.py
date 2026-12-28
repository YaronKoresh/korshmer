import numpy as np

from korshmer.audio_processing import mashup
from korshmer.processing import spectra

STRAIGHT_SLOTS = (0.0, 0.25, 0.5, 0.75)
HALF_SLOT_COST = 0.02
OTHER_SLOT_COST = 0.2
NEAR_BEATS = 0.36
FAR_WEIGHT = 9.0
MOVE_WEIGHT = 3.0
SKIP_COST = 0.55
LATE_SKIP_COST = 2.0
HIT_GAP_S = 0.08
HIT_SHARE = 0.12
SLOWEST = 0.5
FASTEST = 2.0
REST_DB = 34.0
REST_S = 0.12
ATTACK_S = 0.05
GRAIN_S = 0.04
SEARCH_S = 0.01
STILL_S = 0.002
PASSES = 20
WHOLE_PASSES = 2
PHASE_REACH_S = 0.045
PHASE_BEATS = 32
MOST_PHASE_S = 0.03
FEWEST_PHASE_HITS = 12
LATE_S = 0.01
ON_GRID_S = 0.02
SYLLABLE_S = 0.115
STRONG_HIT = 0.3
LOOK_BACK = 6
PATIENCE = 8
PUSHES = (1.0, 4.0)


def slots_for(feel):
    if feel is None or abs(feel - 0.5) < 0.06:
        return STRAIGHT_SLOTS
    return (0.0, feel / 2, feel)


def attacks(voice):
    from scipy.signal import find_peaks

    mono = mashup._mono(voice)
    if len(mono) < mashup.FINE_FFT or not np.any(mono):
        return np.zeros(0), np.zeros(0)
    strength = spectra.onset_strength(
        y=mono,
        sr=mashup.SAMPLE_RATE,
        hop_length=mashup.FINE_HOP,
        n_fft=mashup.FINE_FFT,
        lag=4,
        fmax=8000,
    )
    frame_s = mashup.FINE_HOP / mashup.SAMPLE_RATE
    width = max(3, int(0.015 / frame_s) | 1)
    window = np.hanning(width + 2)[1:-1]
    strength = np.convolve(strength, window / window.sum(), "same")
    heard = strength[strength > 1e-6]
    if not heard.size:
        return np.zeros(0), np.zeros(0)
    top = float(np.percentile(heard, 99.5))
    peaks, _ = find_peaks(
        strength,
        height=HIT_SHARE * top,
        prominence=HIT_SHARE * top * 0.7,
        distance=max(1, int(HIT_GAP_S / frame_s)),
    )
    weights = np.clip(strength[peaks] / top, 0.0, 1.0)
    times = np.maximum(peaks * frame_s - LATE_S, 0.0)
    return times * mashup.SAMPLE_RATE, weights


def _price(slot, slots):
    if slot == 0.0:
        return 0.0
    main = 0.5 if 0.5 in slots else max(slots)
    return HALF_SLOT_COST if slot == main else OTHER_SLOT_COST


def everywhere(slots):
    return lambda _number: slots


def _options(place, slots_at):
    whole = int(np.floor(place))
    return [
        (number + slot, _price(slot, slots_at(number)))
        for number in range(whole - 1, whole + 2)
        for slot in slots_at(number)
        if abs(number + slot - place) <= NEAR_BEATS
    ]


def seats(places, weights, slots_at, gaps, skip=SKIP_COST):
    states = []
    lost_before = np.cumsum(np.r_[0.0, skip * (0.35 + weights)])
    for number, place in enumerate(places):
        row = []
        weight = 0.35 + weights[number]
        for target, price in _options(place, slots_at):
            moved = target - place
            own = weight * (price + FAR_WEIGHT * moved**2)
            skipped = lost_before[number]
            best, back = own + skipped, None
            lost = 0.0
            for before in range(number - 1, max(-1, number - LOOK_BACK), -1):
                for spot, (seat, cost, _back) in enumerate(states[before]):
                    room = place - places[before]
                    asked = target - seat
                    free = gaps[number] - gaps[before]
                    if asked <= 0.12:
                        continue
                    sung = max(room - free, 1e-3)
                    pace = max(asked - free, 0.0) / sung
                    if asked < room * SLOWEST or pace > FASTEST:
                        continue
                    turn = moved - (seat - places[before])
                    total = (
                        cost + own + lost + MOVE_WEIGHT * turn**2 / (0.5 + room)
                    )
                    if total < best:
                        best, back = total, (before, spot)
                lost += skip * (0.35 + weights[before])
            row.append((target, best, back))
        states.append(row)
    ends = [
        (
            state[1] + lost_before[-1] - lost_before[number + 1],
            (number, spot),
        )
        for number, row in enumerate(states)
        for spot, state in enumerate(row)
    ]
    chosen = []
    at = min(ends)[1] if ends else None
    while at is not None:
        number, spot = at
        target, _cost, back = states[number][spot]
        chosen.append((number, target))
        at = back
    return chosen[::-1]


def _rest_map(voice):
    from korshmer.audio_processing import mashup_breaks

    levels = mashup_breaks._levels(voice)
    heard = levels[levels > mashup.SILENT_DB / 2]
    if not heard.size:
        return []
    quiet = levels < float(np.percentile(heard, 95)) - REST_DB
    frame = mashup_breaks.FRAME
    return [
        (first * frame, last * frame)
        for first, last in mashup_breaks._runs(quiet)
        if (last - first) * frame >= REST_S * mashup.SAMPLE_RATE
    ]


def _source_of(sources, targets, total):
    held = ATTACK_S * mashup.SAMPLE_RATE
    src, dst = [0.0], [0.0]
    for number in range(len(sources)):
        src.append(float(sources[number]))
        dst.append(float(targets[number]))
        after = number + 1 < len(sources)
        room = total - max(src[-1], dst[-1])
        if after:
            room = min(
                sources[number + 1] - sources[number],
                targets[number + 1] - targets[number],
            )
        if room > 2 * held:
            src.append(src[-1] + held)
            dst.append(dst[-1] + held)
    src.append(max(float(total), src[-1] + 1.0))
    dst.append(max(float(total), dst[-1] + 1.0))
    return np.asarray(src), np.asarray(dst)


def _warped(voice, sources, targets):
    size = 2 * int(GRAIN_S * mashup.SAMPLE_RATE / 2)
    hop = size // 2
    reach = int(SEARCH_S * mashup.SAMPLE_RATE)
    total = len(voice)
    pad = size + reach + hop
    held = np.pad(voice, ((pad, pad + size), (0, 0)))
    mono = np.asarray(mashup._mono(held), dtype=np.float64)
    starts = np.arange(-hop, total, hop)
    src, dst = _source_of(sources, targets, total)
    wanted = np.interp(starts + hop, dst, src) - hop
    hits = np.sort(targets)
    near = np.searchsorted(hits, starts + hop // 2)
    attack = np.zeros(len(starts), dtype=bool)
    inside = near < len(hits)
    attack[inside] = hits[near[inside]] < starts[inside] + size
    window = np.sin(np.pi * (np.arange(size) + 0.5) / size) ** 2
    out = np.zeros((total + 2 * size + hop, voice.shape[1]), dtype=np.float32)
    last = None
    for number, start in enumerate(starts):
        at = int(round(wanted[number]))
        at = min(max(at, -hop), total)
        if last is not None:
            follow = last + hop
            limit = STILL_S if attack[number] else SEARCH_S
            slack = int(limit * mashup.SAMPLE_RATE)
            if abs(follow - at) <= int(STILL_S * mashup.SAMPLE_RATE):
                at = follow
            else:
                at += _best_match(mono, follow + pad, at + pad, hop, slack)
            at = min(max(at, -hop), total)
        grain = held[at + pad : at + pad + size]
        out[start + hop : start + hop + size] += grain * window[:, None]
        last = at
    return out[hop : hop + total].astype(np.float32)


def _best_match(mono, follow, at, hop, slack):
    follow = min(max(follow, 0), len(mono) - hop)
    wanted = mono[follow : follow + hop]
    low = max(0, at - slack)
    field = mono[low : at + slack + hop]
    if len(field) < hop or not np.any(wanted):
        return 0
    size = 1 << int(np.ceil(np.log2(len(field) + hop)))
    dot = np.fft.irfft(
        np.fft.rfft(field, size) * np.conj(np.fft.rfft(wanted, size)), size
    )[: len(field) - hop + 1]
    power = np.cumsum(np.r_[0.0, field**2])
    score = dot / np.sqrt(np.maximum(power[hop:] - power[:-hop], 1e-9))
    return low + int(np.argmax(score)) - at


def loose_share(hits, weights, beat, slots_at):
    strong = np.flatnonzero(weights > STRONG_HIT)
    if not len(strong):
        return 0.0
    far = np.array(
        [
            min(
                (
                    abs(target - place)
                    for target, _price in _options(place, slots_at)
                ),
                default=NEAR_BEATS,
            )
            for place in hits / beat
        ]
    )
    seat = hits[far * beat <= ON_GRID_S * mashup.SAMPLE_RATE]
    if not len(seat):
        return 1.0
    apart = np.min(np.abs(hits[strong][:, None] - seat[None, :]), axis=1)
    return float(np.mean(apart > SYLLABLE_S * mashup.SAMPLE_RATE))


def _rest_before(hits, rests):
    if not rests:
        return np.zeros(len(hits))
    edges = np.asarray(rests, dtype=np.float64)
    passed = np.cumsum(np.r_[0.0, np.diff(edges, axis=1)[:, 0]])
    knots = np.r_[0.0, edges.ravel()]
    values = np.r_[0.0, np.c_[passed[:-1], passed[1:]].ravel()]
    return np.interp(hits, knots, values)


def seated(voice, beat, slots_at=None, whole=WHOLE_PASSES):
    slots_at = slots_at or everywhere(STRAIGHT_SLOTS)
    best, least = _settled(voice, beat, slots_at, whole, LATE_SKIP_COST, True)
    for push in PUSHES if least else ():
        found, loose = _settled(
            best, beat, slots_at, 0, push * LATE_SKIP_COST, False
        )
        if loose < least:
            best, least = found, loose
        if not least:
            break
    return best


def _settled(voice, beat, slots_at, whole, late_skip, once):
    best, least, waited = voice, 2.0, 0
    out = voice
    path = np.zeros(0), np.zeros(0)
    for turn in range(PASSES + 1):
        hits, weights = attacks(out)
        if not len(hits):
            return best, 0.0
        loose = loose_share(hits, weights, beat, slots_at)
        waited += 1
        if (turn or not whole) and loose < least:
            best, least, waited = out, loose, 0
        done = least == 0.0 or waited >= PATIENCE
        if turn == PASSES or (turn >= whole and done):
            break
        rests = _rest_map(out)
        gaps = _rest_before(hits, rests)
        skip = SKIP_COST if turn < whole + 2 else late_skip
        chosen = seats(hits / beat, weights, slots_at, gaps / beat, skip)
        sources = np.array([hits[k] for k, _target in chosen])
        targets = np.array([target * beat for _k, target in chosen])
        if turn >= whole:
            near = np.abs(targets - sources) <= ON_GRID_S * mashup.SAMPLE_RATE
            targets = np.where(near, sources, targets)
        inside = (targets > 0) & (targets < len(out)) & (sources > 0)
        if not np.any(inside):
            break
        moved, placed = _through_rests(sources[inside], targets[inside], rests)
        if once:
            made, heard = _source_of(*path, len(voice))
            path = _climbing(np.interp(moved, heard, made), placed)
            out = _warped(voice, *path)
        else:
            out = _warped(out, moved, placed)
    return best, least


def _climbing(sources, targets):
    order = (
        np.r_[True, np.diff(sources) > 8] & np.r_[True, np.diff(targets) > 8]
    )
    return sources[order], targets[order]


def _through_rests(sources, targets, rests):
    src, dst = [], []
    ahead = 0.02 * mashup.SAMPLE_RATE
    for k in range(len(sources)):
        if k:
            for first, last in rests:
                if first > sources[k - 1] and last < sources[k]:
                    a = targets[k - 1] + (first - sources[k - 1])
                    b = targets[k] - (sources[k] - last)
                    if b - a > ahead:
                        src += [first, last]
                        dst += [a, b]
        src.append(sources[k])
        dst.append(targets[k])
    return _climbing(np.asarray(src), np.asarray(dst))


def in_phase(beats, audio):
    from scipy.ndimage import median_filter, uniform_filter1d

    beats = np.asarray(beats, dtype=np.float64)
    hits, weights = attacks(audio)
    hits = hits[weights > STRONG_HIT] / mashup.SAMPLE_RATE
    if len(beats) < FEWEST_PHASE_HITS or len(hits) < FEWEST_PHASE_HITS:
        return beats
    at = np.clip(np.searchsorted(hits, beats), 1, len(hits) - 1)
    before, after = hits[at - 1] - beats, hits[at] - beats
    off = np.where(np.abs(before) < np.abs(after), before, after)
    known = np.flatnonzero(np.abs(off) <= PHASE_REACH_S)
    if len(known) < FEWEST_PHASE_HITS:
        return beats
    filled = np.interp(np.arange(len(beats)), known, off[known])
    middle = median_filter(filled, PHASE_BEATS + 1, mode="nearest")
    even = uniform_filter1d(middle, PHASE_BEATS, mode="nearest")
    return beats + np.clip(even, -MOST_PHASE_S, MOST_PHASE_S)
