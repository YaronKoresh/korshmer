import logging
import random
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from korshmer.audio_processing import vocal_tuning as tuning
from korshmer.audio_processing.vocal_melody import (
    VocalMelodyOptions,
    _smooth_contour,
    _track_pitch,
)

logger = logging.getLogger(__name__)

RANGE_MIN = 1.0
RANGE_MAX = 2.0
VOLATILITY_MIN = 1.0
VOLATILITY_MAX = 2.0
INTERVAL_SEC = 3.0

SHORTEST_NOTE_S = 0.25
NOTE_CHANGE = 0.85
SCOOP_MERGE_S = 0.5
SHIFT_RATE = 28.0
HELD_REACH = 1.0
BRIDGE_S = 0.1
EDGE_S = 0.05
PERIODIC_MIN = 0.8
PERIOD_REACH = 0.05
FINAL_SMOOTH_S = 0.05
DROPOUT_S = 0.3
SAME_NOTE_GAP_S = 0.45
FAINT_VOICED_PROB = 0.03
STEADY_S = 0.08
STEADY_SPREAD = 1.0
CLEAR_VOICED_PROB = 0.3
CLEAR_SPREAD = 2.0
REMIX_DEADBAND = 0.25
DEFAULT_STYLE = "Pop"
CHORD_REACH = 2
LONG_NOTE_S = 0.5
STRONG_TONE_WEIGHT = 3.0
PASSING_SHARE = 0.35
PHRASE_WAYS = (-1, 0, 1)

CURVE_PROFILES = {
    "A": {"vol_weight": 0.0, "range_weight": 1.0, "step_st": 2.0, "phase": 0.5},
    "B": {"vol_weight": 0.5, "range_weight": 1.0, "step_st": 1.0, "phase": 0.5},
    "C": {"vol_weight": 0.5, "range_weight": 0.0, "step_st": 1.0, "phase": 0.5},
    "D": {"vol_weight": 1.0, "range_weight": 0.0, "step_st": 1.0, "phase": 0.5},
}


@dataclass(frozen=True)
class SungNote:
    first: int
    last: int
    pitch: int


@dataclass(frozen=True)
class NewTune:
    key: str | None
    notes: tuple
    pitches: tuple
    changed: float
    largest: int


def scale_ladder(pitches):
    return np.array([n for n in range(128) if n % 12 in pitches])


def _register_envelope(originals):
    """Protect male highs and female lows without flattening the melody."""
    arr = np.asarray(originals, dtype=np.float64)
    med = float(np.median(arr))
    p10 = float(np.percentile(arr, 10))
    p90 = float(np.percentile(arr, 90))
    low_limit = max(int(np.ceil(p10 - 1.5)), 40)
    high_limit = min(int(np.floor(p90 + 1.5)), 81)
    return med, low_limit, high_limit


def _quantize_to_step(value, step_st, max_amp):
    """Quantize a tonal shift into discrete quarter-tone (0.25) or half-tone (0.5) steps."""
    step_st = max(float(step_st), 0.25)
    clamped = float(np.clip(value, -max_amp, max_amp))
    stepped = np.round(clamped / step_st) * step_st
    return float(np.clip(stepped, -max_amp, max_amp))


def _evaluate_curve(
    curve_name,
    t_bar,
    direction,
    range_min=RANGE_MIN,
    range_max=RANGE_MAX,
    volatility_min=VOLATILITY_MIN,
    volatility_max=VOLATILITY_MAX,
):
    """Evaluate one of the 4 stepped curves (A, B, C, D) inside [0, 1] bar time."""
    spec = CURVE_PROFILES[curve_name]
    amp = range_min + spec["range_weight"] * (range_max - range_min)
    cadence = max(
        1,
        int(
            round(
                2.0
                + 4.0
                * (
                    volatility_min
                    + spec["vol_weight"] * (volatility_max - volatility_min)
                )
            )
        ),
    )
    step_pos = int(np.floor(np.clip(t_bar, 0.0, 0.999999) * cadence))
    phase_shift = int(round(spec["phase"] * cadence))
    period = max(cadence, 2)
    tri = (
        1.0
        - 2.0
        * abs(((step_pos + phase_shift) % period) / max(period - 1, 1) - 0.5)
        * 2.0
    )
    raw_offset = direction * amp * tri
    return _quantize_to_step(raw_offset, spec["step_st"], amp)


def _snap_to_scale(
    ladder, desired_pitch, original, low_limit, high_limit, reach=RANGE_MAX
):
    """Snap to the nearest scale note within reach, never leaving the register."""
    lo = max(original - reach, min(low_limit, original))
    hi = min(original + reach, max(high_limit, original))
    candidates = ladder[(ladder >= lo) & (ladder <= hi)]
    if not len(candidates):
        return int(original)
    if len(candidates) > 1 and abs(desired_pitch - original) >= 0.5:
        moved = candidates[candidates != original]
        if len(moved):
            candidates = moved
    return int(candidates[int(np.argmin(np.abs(candidates - desired_pitch)))])


def new_pitches(
    notes,
    pitches,
    tonic,
    seed,
    gap_frames,
    style=DEFAULT_STYLE,
    hop_s=None,
    range_min=RANGE_MIN,
    range_max=RANGE_MAX,
    volatility_min=VOLATILITY_MIN,
    volatility_max=VOLATILITY_MAX,
):
    ladder = scale_ladder(pitches)
    originals = [note.pitch for note in notes]
    if not originals or not ladder.size:
        return list(originals)

    hop_s = hop_s or (tuning.HOP / tuning.ANALYSIS_RATE)
    _, low_limit, high_limit = _register_envelope(originals)
    rng = random.Random(f"tune:{seed}:{style}")

    bar_notes = {}
    for idx, note in enumerate(notes):
        bar_idx = int((note.first * hop_s) // INTERVAL_SEC)
        bar_notes.setdefault(bar_idx, []).append(idx)

    bar_selections = {}
    curve_names = tuple(CURVE_PROFILES.keys())
    for bar_idx in sorted(bar_notes.keys()):
        pair = tuple(rng.sample(curve_names, 2))
        way = rng.choice([-1.0, 1.0])
        dirs = (way, way)
        bar_selections[bar_idx] = (pair, dirs)

    out = list(originals)
    for bar_idx, indices in bar_notes.items():
        (c1, c2), (d1, d2) = bar_selections[bar_idx]
        step_unit = min(
            CURVE_PROFILES[c1]["step_st"], CURVE_PROFILES[c2]["step_st"]
        )
        bar_start_s = bar_idx * INTERVAL_SEC
        for idx in indices:
            note = notes[idx]
            mid_s = 0.5 * (note.first + note.last) * hop_s
            t_bar = float(
                np.clip((mid_s - bar_start_s) / INTERVAL_SEC, 0.0, 1.0)
            )

            v1 = _evaluate_curve(
                c1,
                t_bar,
                d1,
                range_min,
                range_max,
                volatility_min,
                volatility_max,
            )
            v2 = _evaluate_curve(
                c2,
                t_bar,
                d2,
                range_min,
                range_max,
                volatility_min,
                volatility_max,
            )
            raw_shift = _quantize_to_step(0.5 * (v1 + v2), step_unit, range_max)

            if note.pitch >= high_limit - 1.5 and raw_shift > 0:
                raw_shift = -abs(raw_shift)
            elif note.pitch <= low_limit + 1.5 and raw_shift < 0:
                raw_shift = abs(raw_shift)

            raw_shift = _quantize_to_step(raw_shift, step_unit, range_max)
            desired = note.pitch + raw_shift
            out[idx] = _snap_to_scale(
                ladder, desired, note.pitch, low_limit, high_limit, range_max
            )

    return out


def nearest_in_scale(ladder, pitch, chord=()):
    """The autotune target: the closest scale note, a chord tone on a tie."""
    gaps = np.abs(ladder - pitch)
    closest = ladder[gaps == gaps.min()]
    fitting = [int(p) for p in closest if p % 12 in chord]
    return fitting[0] if fitting else int(closest[0])


def _keeps_contour(candidates, before, step, fallback=()):
    """Only the candidates that still rise or fall where the singer did."""
    if not step:
        return candidates
    for pool in (candidates, fallback):
        kept = [p for p in pool if (p - before) * step > 0]
        if kept:
            return kept
    return candidates


def _move_weight(pitch, aim, shift, last_shift, chord, long_note):
    weight = 1.0 / (1.0 + abs(pitch - aim))
    weight /= 1.0 + 0.5 * abs(shift - last_shift)
    if long_note and chord and (pitch - chord[0]) % 12 in (0, 7):
        weight *= STRONG_TONE_WEIGHT
    return weight


def fitting_pitches(
    notes, scale_pcs, chord_for, seed, hop_s, wander=True, reach=CHORD_REACH
):
    """Fit each sung note to the scale, then, for a new tune, move it to a
    tone of the chord under it, keeping the shape of the sung line."""
    ladder = scale_ladder(set(scale_pcs))
    originals = [note.pitch for note in notes]
    if not originals or not ladder.size:
        return list(originals)
    _, low_limit, high_limit = _register_envelope(originals)
    rng = random.Random(f"fit:{seed}")
    ways = {}
    out = []
    last_shift = 0
    for index, note in enumerate(notes):
        start, end = note.first * hop_s, (note.last + 1) * hop_s
        chord = tuple(chord_for(0.5 * (start + end)) or ())
        base = nearest_in_scale(ladder, note.pitch, chord)
        if not wander:
            out.append(base)
            continue
        way = ways.setdefault(
            int(start // INTERVAL_SEC), rng.choice(PHRASE_WAYS)
        )
        lo = max(note.pitch - reach, min(low_limit, base))
        hi = min(note.pitch + reach, max(high_limit, base))
        scale_notes = [int(p) for p in ladder if lo <= p <= hi] or [base]
        long_note = end - start >= LONG_NOTE_S
        candidates = [p for p in scale_notes if p % 12 in chord]
        if not candidates or (not long_note and rng.random() < PASSING_SHARE):
            candidates = scale_notes
        if index:
            candidates = _keeps_contour(
                candidates,
                out[-1],
                note.pitch - notes[index - 1].pitch,
                () if long_note else scale_notes,
            )
        aim = base + way * reach * 0.75
        weights = [
            _move_weight(p, aim, p - note.pitch, last_shift, chord, long_note)
            for p in candidates
        ]
        chosen = rng.choices(candidates, weights)[0]
        out.append(int(chosen))
        last_shift = chosen - note.pitch
    return out


def held_together(notes, targets, gap_frames):
    out = list(targets)
    for index in range(1, len(notes)):
        before, note = notes[index - 1], notes[index]
        if (
            note.pitch == before.pitch
            and note.first - before.last <= gap_frames
        ):
            out[index] = out[index - 1]
    return out


def changed_share(before, after):
    if not before:
        return 0.0
    changed = sum(a != b for a, b in zip(before, after, strict=True))
    return changed / len(before)


def _held_pieces(centre, shortest):
    if not centre.size or not np.isfinite(centre[0]):
        return [(0, len(centre))]
    pieces, start, pitch, moved = [], 0, round(float(centre[0])), None
    for index, value in enumerate(centre):
        if not np.isfinite(value) or abs(float(value) - pitch) <= NOTE_CHANGE:
            moved = None
            continue
        moved = index if moved is None else moved
        if index - moved + 1 >= shortest:
            pieces.append((start, moved))
            start = moved
            valid_slice = centre[moved : index + 1]
            valid_slice = valid_slice[np.isfinite(valid_slice)]
            if valid_slice.size:
                pitch = round(float(np.median(valid_slice)))
            moved = None
    pieces.append((start, len(centre)))
    return pieces


def _merge_scoops(notes, max_scoop_frames):
    if len(notes) < 2:
        return notes
    merged = [notes[0]]
    for note in notes[1:]:
        prev = merged[-1]
        is_adjacent = prev.last == note.first
        is_semitone = abs(note.pitch - prev.pitch) == 1
        prev_short = (prev.last - prev.first) < max_scoop_frames
        curr_short = (note.last - note.first) < max_scoop_frames
        if is_adjacent and is_semitone and (prev_short != curr_short):
            dominant_pitch = note.pitch if prev_short else prev.pitch
            merged[-1] = SungNote(prev.first, note.last, dominant_pitch)
        else:
            merged.append(note)
    return merged


def sung_notes(centre, runs, shortest, scoop_frames=0):
    notes = []
    for start, stop in runs:
        run_notes = []
        for first, last in _held_pieces(centre[start:stop], shortest):
            if last <= first:
                continue
            seg = centre[start + first : start + last]
            valid = seg[np.isfinite(seg)]
            if not valid.size:
                continue
            pitch = int(np.round(np.median(valid)))
            run_notes.append(SungNote(start + first, start + last, pitch))
        if scoop_frames > 0:
            run_notes = _merge_scoops(run_notes, scoop_frames)
        notes.extend(run_notes)
    return notes


def held_pitch(note, centre=None):
    if centre is None:
        return float(note.pitch)
    sung = centre[note.first : note.last]
    sung = sung[np.isfinite(sung)]
    if not sung.size:
        return float(note.pitch)
    near = sung[np.abs(sung - note.pitch) <= HELD_REACH]
    return float(np.median(near)) if near.size else float(np.median(sung))


def eased(shift, voiced, step):
    out = np.array(shift, dtype=np.float64)
    index = np.flatnonzero(voiced)
    if index.size == 0:
        return out
    breaks = np.flatnonzero(np.diff(index) > 1) + 1
    for run in np.split(index, breaks):
        part = out[run[0] : run[-1] + 1]
        ahead, behind = part.copy(), part.copy()
        for i in range(1, len(part)):
            ahead[i] = np.clip(
                ahead[i], ahead[i - 1] - step, ahead[i - 1] + step
            )
        for i in range(len(part) - 2, -1, -1):
            behind[i] = np.clip(
                behind[i], behind[i + 1] - step, behind[i + 1] + step
            )
        out[run[0] : run[-1] + 1] = 0.5 * (ahead + behind)
    return out


def _transition(centre, way, bounds, need):
    low, boundary, high = bounds
    lo = hi = boundary
    while lo > low and (centre[lo] - centre[lo - 1]) * way > 0:
        lo -= 1
    while hi < high - 1 and (centre[hi + 1] - centre[hi]) * way > 0:
        hi += 1
    while hi - lo < need and (lo > low or hi < high - 1):
        lo, hi = max(lo - 1, low), min(hi + 1, high - 1)
    return lo, hi


def follow_singer(shift, notes, helds, centre, step):
    out = np.array(shift, dtype=np.float64)
    pairs = zip(notes, notes[1:], helds, helds[1:], strict=False)
    for first, second, before, after in pairs:
        if first.last != second.first:
            continue
        start, end = out[first.first], shift[second.first]
        if start == end:
            continue
        need = int(np.ceil(abs(end - start) / step))
        bounds = (
            (first.first + first.last) // 2,
            second.first,
            (second.first + second.last) // 2,
        )
        lo, hi = _transition(centre, np.sign(after - before), bounds, need)
        if hi <= lo:
            continue
        sung = centre[lo : hi + 1]
        ramp = np.linspace(0.0, 1.0, len(sung))
        if hi - lo >= need and sung[-1] != sung[0]:
            moved = (sung - sung[0]) / (sung[-1] - sung[0])
            ramp = np.maximum.accumulate(np.clip(moved, 0.0, 1.0))
        heard = sung[0] + start + ramp * (sung[-1] + end - sung[0] - start)
        out[lo : hi + 1] = heard - sung
    return out


def tune_shift(length, notes, targets, step, centre=None):
    shift = np.zeros(length)
    voiced = np.zeros(length, dtype=bool)
    helds = [held_pitch(note, centre) for note in notes]
    for note, target, held in zip(notes, targets, helds, strict=True):
        first = max(0, min(note.first, length))
        last = max(first, min(note.last, length))
        if last <= first:
            continue
        raw_shift = float(np.clip(target - held, -RANGE_MAX, RANGE_MAX))
        shift[first:last] = raw_shift
        voiced[first:last] = True
    if centre is not None:
        shift = follow_singer(shift, notes, helds, centre, step)
    moved = eased(shift, voiced, step)
    return np.where(voiced, moved, 0.0)


def bridged(values, runs, longest):
    out = np.array(values, dtype=np.float64)
    for (_, before), (after, _) in zip(runs, runs[1:], strict=False):
        if 0 < after - before <= longest:
            steps = np.linspace(0.0, 1.0, after - before + 2)[1:-1]
            out[before:after] = out[before - 1] + steps * (
                out[after] - out[before - 1]
            )
    return out


def through_dropouts(values, runs, longest):
    out = [np.array(value, dtype=np.float64) for value in values]
    merged = []
    for start, stop in runs:
        before = merged[-1][1] if merged else None
        if before is not None and 0 < start - before <= longest:
            steps = np.linspace(0.0, 1.0, start - before + 2)[1:-1]
            for value in out:
                value[before:start] = value[before - 1] + steps * (
                    value[start] - value[before - 1]
                )
            merged[-1] = (merged[-1][0], stop)
        else:
            merged.append((start, stop))
    return out, merged


def joined(runs, longest):
    out = []
    for start, stop in runs:
        if out and start - out[-1][1] <= longest:
            out[-1] = (out[-1][0], stop)
        else:
            out.append((start, stop))
    return out


def widened(values, runs, reach):
    out = np.array(values, dtype=np.float64)
    taken = np.zeros(len(out), dtype=bool)
    for start, stop in runs:
        taken[start:stop] = True
    for start, stop in runs:
        low = start
        while low > 0 and start - low < reach and not taken[low - 1]:
            low -= 1
        high = stop
        while high < len(out) and high - stop < reach and not taken[high]:
            high += 1
        out[low:start] = out[start]
        out[stop:high] = out[stop - 1]
        taken[low:high] = True
    return out


def periodicity(mono, hz, frame):
    if not np.isfinite(hz) or hz < tuning.FMIN or hz > tuning.FMAX:
        return 0.0
    lag = tuning.ANALYSIS_RATE / hz
    size = int(2 * lag)
    start = frame * tuning.HOP
    longest = int(lag * (1 + PERIOD_REACH)) + 1
    if size <= 1 or start + size + longest > len(mono):
        return 0.0
    head = mono[start : start + size]
    energy = float(np.dot(head, head))
    if energy <= 1e-10:
        return 0.0
    best = 0.0
    for shift in range(max(1, int(lag * (1 - PERIOD_REACH))), longest + 1):
        tail = mono[start + shift : start + shift + size]
        both = np.sqrt(energy * float(np.dot(tail, tail)))
        if both > 0:
            best = max(best, float(np.dot(head, tail)) / both)
    return best


def _fill_short_dropouts(keep, max_gap=2):
    out = keep.copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = True
        i = j
    return out


def pitched(mono, hz, runs, reach_frames):
    keep = np.zeros(len(hz), dtype=bool)
    for start, stop in runs:
        keep[start:stop] = True
    near = np.zeros(len(hz), dtype=bool)
    for start, stop in joined(runs, reach_frames):
        near[max(start - reach_frames, 0) : stop + reach_frames] = True
    candidates = np.flatnonzero(near & ~keep)
    for frame in candidates:
        if np.isfinite(hz[frame]) and hz[frame] > 0:
            keep[frame] = periodicity(mono, hz[frame], frame) >= PERIODIC_MIN
    return _fill_short_dropouts(keep, max_gap=2)


def _stabilize_shift(shift, keep, smooth_frames):
    if smooth_frames <= 1:
        return np.where(keep, shift, 0.0)
    active = keep.astype(np.float64)
    weighted = uniform_filter1d(
        np.where(keep, shift, 0.0), smooth_frames, mode="nearest"
    )
    weights = uniform_filter1d(active, smooth_frames, mode="nearest")
    smoothed = np.divide(
        weighted, weights, out=np.zeros_like(weighted), where=weights > 1e-6
    )
    return np.where(keep, smoothed, 0.0)


def _check_stop(should_stop):
    return bool(should_stop is not None and should_stop())


def steady_pitch(midi, frames):
    midi = np.asarray(midi, dtype=np.float64)
    if len(midi) < frames:
        return np.zeros(len(midi), dtype=bool)
    views = np.lib.stride_tricks.sliding_window_view(midi, frames)
    known = np.isfinite(views).all(axis=1)
    filled = np.where(np.isfinite(views), views, 0.0)
    spread = np.where(known, filled.max(axis=1) - filled.min(axis=1), np.inf)
    starts = (spread <= STEADY_SPREAD).astype(int)
    return np.convolve(starts, np.ones(frames, dtype=int))[: len(midi)] > 0


def sung_frames(f0, probability, hop_s):
    sure = probability >= tuning.MIN_VOICED_PROB
    frames = max(int(round(STEADY_S / hop_s)), 2)
    steady = steady_pitch(librosa.hz_to_midi(f0), frames)
    return np.isfinite(f0) & (
        sure | ((probability >= FAINT_VOICED_PROB) & steady)
    )


def _analysis(mono, should_stop):
    if _check_stop(should_stop):
        return None
    options = VocalMelodyOptions(
        sample_rate=tuning.ANALYSIS_RATE,
        hop_length=tuning.HOP,
        fmin=tuning.FMIN,
        fmax=tuning.FMAX,
    )
    if len(mono) < options.frame_length:
        return None
    f0, probability = _track_pitch(mono, options, None, should_stop)
    if _check_stop(should_stop):
        return None
    hop_s = tuning.HOP / tuning.ANALYSIS_RATE
    f0 = np.where(sung_frames(f0, probability, hop_s), f0, np.nan)
    f0 = tuning._refined_pitch(mono, f0)
    if _check_stop(should_stop):
        return None
    smooth, runs = _smooth_contour(librosa.hz_to_midi(f0), options)
    if not runs:
        return None
    return smooth, runs, probability


def clear_notes(notes, probability, pitch):
    """Notes heard well enough to move: a sure, steady pitch reading."""
    clear = []
    for note in notes:
        span = slice(note.first, note.last + 1)
        sure = float(np.nanmedian(probability[span])) >= CLEAR_VOICED_PROB
        heard = pitch[span][np.isfinite(pitch[span])]
        steady = (
            heard.size > 0
            and float(np.percentile(heard, 90) - np.percentile(heard, 10))
            <= CLEAR_SPREAD
        )
        clear.append(sure and steady)
    return clear


def sing_new_tune(
    data,
    sample_rate,
    seed=0,
    key=None,
    should_stop=None,
    style=DEFAULT_STYLE,
    range_min=RANGE_MIN,
    range_max=RANGE_MAX,
    volatility_min=VOLATILITY_MIN,
    volatility_max=VOLATILITY_MAX,
    harmony=None,
    placed_at=0.0,
):
    if _check_stop(should_stop):
        return data, None
    data = np.asarray(data, dtype=np.float64)
    if not data.size or not np.isfinite(data).all() or sample_rate <= 0:
        return data, None
    channels = data if data.ndim == 2 else data[:, None]
    mono = channels.mean(axis=1)
    if sample_rate != tuning.ANALYSIS_RATE:
        mono = librosa.resample(
            mono, orig_sr=int(sample_rate), target_sr=tuning.ANALYSIS_RATE
        )
    if _check_stop(should_stop):
        return data, None
    found = _analysis(mono, should_stop)
    if found is None or _check_stop(should_stop):
        return data, None
    smooth, runs, probability = found
    sung_pitch = smooth.copy()
    hop_s = tuning.HOP / tuning.ANALYSIS_RATE
    centre = tuning._centre(smooth, runs)
    (smooth, centre), runs = through_dropouts(
        (smooth, centre), runs, int(DROPOUT_S / hop_s)
    )
    gap, edge = int(BRIDGE_S / hop_s), int(EDGE_S / hop_s)
    sung_runs = joined(runs, gap)
    held = bridged(centre, runs, gap)
    notes = sung_notes(
        held,
        sung_runs,
        max(int(SHORTEST_NOTE_S / hop_s), 1),
        scoop_frames=max(int(SCOOP_MERGE_S / hop_s), 1),
    )
    if harmony is not None:
        key = (harmony.key, harmony.pitches)
    if key is None:
        key = tuning._key_of(tuning._sung_notes(centre, hop_s))
    if key is None or not notes or _check_stop(should_stop):
        return data, None
    name, pitches = key
    if harmony is not None:
        targets = fitting_pitches(
            notes,
            pitches,
            lambda seconds: harmony.chord_at(seconds + placed_at),
            seed,
            hop_s,
        )
    else:
        targets = new_pitches(
            notes,
            pitches,
            tonic_of(name),
            seed,
            0,
            style,
            hop_s,
            range_min=range_min,
            range_max=range_max,
            volatility_min=volatility_min,
            volatility_max=volatility_max,
        )
    targets = held_together(notes, targets, int(SAME_NOTE_GAP_S / hop_s))
    targets = [
        target if clear else note.pitch
        for note, target, clear in zip(
            notes,
            targets,
            clear_notes(notes, probability, sung_pitch),
            strict=True,
        )
    ]
    shift = tune_shift(
        len(smooth),
        notes,
        targets,
        SHIFT_RATE * hop_s,
        held,
    )
    pitch = widened(bridged(smooth, runs, gap), sung_runs, edge)
    shift = widened(shift, sung_runs, edge)
    keep = pitched(mono, librosa.midi_to_hz(pitch), runs, max(gap, edge))
    pitch = np.where(keep, pitch, np.nan)
    shift = _stabilize_shift(shift, keep, max(int(FINAL_SMOOTH_S / hop_s), 1))
    if _check_stop(should_stop):
        return data, None
    sung = tuning.retuned(
        channels, sample_rate, librosa.midi_to_hz(pitch), shift
    )
    sung = sung if data.ndim == 2 else sung[:, 0]
    sung = np.nan_to_num(sung, nan=0.0, posinf=0.0, neginf=0.0)
    moved = [abs(t - n.pitch) for n, t in zip(notes, targets, strict=True)]
    return sung, NewTune(
        name,
        tuple(
            (n.first * hop_s, n.last * hop_s, int(t))
            for n, t in zip(notes, targets, strict=True)
        ),
        tuple(n.pitch for n in notes),
        changed_share([n.pitch for n in notes], targets),
        int(max(moved)) if moved else 0,
    )


def tonic_of(name):
    from korshmer.constants import NOTE_NAMES

    root = (name or "C").split()[0]
    return NOTE_NAMES.index(root) if root in NOTE_NAMES else 0


def _as_model_input(data, sample_rate, rate):
    stereo = data if data.shape[1] >= 2 else np.repeat(data, 2, axis=1)
    stereo = stereo[:, :2].T
    if sample_rate != rate:
        stereo = librosa.resample(stereo, orig_sr=sample_rate, target_sr=rate)
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _as_clip(part, sample_rate, rate, like):
    if sample_rate != rate:
        part = librosa.resample(part, orig_sr=rate, target_sr=sample_rate)
    part = part.T
    out = np.zeros(like.shape, dtype=np.float32)
    count = min(len(out), len(part))
    if like.shape[1] == 1:
        out[:count, 0] = part[:count].mean(axis=1)
    else:
        out[:count, :2] = part[:count]
    return out


def lead_and_backing(data, sample_rate, should_stop=None):
    """Take the backing voices out of a vocal, so only the lead is retuned."""
    from korshmer.audio_processing import mdx_vocals

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    try:
        model = mdx_vocals.ensure_mdx_model(
            model=mdx_vocals.karaoke_model(), should_stop=should_stop
        )
        if model is None:
            return data, None
        rate = mdx_vocals.KARAOKE_PARAMS.sample_rate
        _lead, behind = mdx_vocals.split_lead(
            _as_model_input(data, sample_rate, rate),
            rate,
            model,
            should_stop=should_stop,
        )
    except InterruptedError:
        raise
    except Exception as e:
        logger.warning(f"Could not take the backing voices out: {e}")
        return data, None
    behind = _as_clip(behind, sample_rate, rate, data)
    return data - behind, behind


def sing_new_tune_file(
    path, seed=0, should_stop=None, style=DEFAULT_STYLE, harmony=None
):
    """Tune the lead voice gently into the key of the new chords, keeping
    the melody as sung and the backing voices as they are."""
    from korshmer.audio_processing import clip_polish

    if _check_stop(should_stop):
        return None, None
    data, sample_rate = clip_polish._read(path)
    lead, behind = lead_and_backing(data, sample_rate, should_stop)
    key = (harmony.key, harmony.pitches) if harmony is not None else None
    tuned, reading = tuning.tune_vocal(
        lead,
        sample_rate,
        key,
        should_stop,
        deadband=REMIX_DEADBAND,
    )
    if not reading.changed or _check_stop(should_stop):
        return None, reading
    if behind is not None:
        tuned = tuned + behind
    target = clip_polish.fixed_clip_path(path, f"tuned{seed % 10000}")
    peak = float(np.max(np.abs(tuned))) if tuned.size else 0.0
    if peak > 1.0:
        tuned = tuned / peak
    clip_polish._write(target, tuned.astype(np.float32), sample_rate)
    return target, reading
