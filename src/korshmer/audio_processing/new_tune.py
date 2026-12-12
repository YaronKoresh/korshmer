import random
from dataclasses import dataclass
from statistics import median

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from korshmer.audio_processing import vocal_tuning as tuning
from korshmer.audio_processing.vocal_melody import (
    VocalMelodyOptions,
    _smooth_contour,
    _track_pitch,
)
from korshmer.midi_generation import genre_feel, hooks, moods

MAX_SHIFT = 4
SHORTEST_NOTE_S = 0.22
NOTE_CHANGE = 0.9
PHRASE_GAP_S = 0.45
STABLE_DEGREES = (0, 2, 4)
CHANGED_SHARE = 0.4
DEFAULT_STYLE = "Pop"
SIXTEENTH_S = 0.125
OCTAVE_DEGREES = 7
CALL_ENDS = (2, 4, -3)
ANSWER_END = 0
FIT_WEIGHT = 1.5
UNCHANGED_PENALTY = 50.0
SHIFT_RATE = 40.0
HELD_REACH = 1.0
BRIDGE_S = 0.09
EDGE_S = 0.03
PERIODIC_MIN = 0.78
ANCHOR_S = 0.25
PERIOD_REACH = 0.03
FINAL_SMOOTH_S = 0.03
CONTOUR_WEIGHT = 2.0
MAX_LEAP = 5
MAX_STRETCH = 3
DROPOUT_S = 0.3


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


def _degree(ladder, pitch):
    return int(np.argmin(np.abs(ladder - pitch)))


def _within(ladder, degree, original, reach=MAX_SHIFT):
    allowed = np.flatnonzero(np.abs(ladder - original) <= reach)
    if not len(allowed):
        return _degree(ladder, original)
    return int(allowed[np.argmin(np.abs(allowed - degree))])


def stable_classes(pitches, tonic):
    steps = sorted((pc - tonic) % 12 for pc in pitches)
    return {(tonic + steps[i]) % 12 for i in STABLE_DEGREES if i < len(steps)}


def _stable(ladder, degree, original, stable):
    candidates = [
        index
        for index in range(len(ladder))
        if ladder[index] % 12 in stable
        and abs(ladder[index] - original) <= MAX_SHIFT
    ]
    if not candidates:
        return degree
    return min(candidates, key=lambda index: abs(index - degree))


def phrases_of(notes, gap_frames):
    groups = [[0]] if notes else []
    for index in range(1, len(notes)):
        if notes[index].first - notes[index - 1].last > gap_frames:
            groups.append([])
        groups[-1].append(index)
    return groups


def phrase_rhythm(notes, group, hop_s):
    first = notes[group[0]].first
    rhythm = []
    for index in group:
        note = notes[index]
        onset = round((note.first - first) * hop_s / SIXTEENTH_S)
        length = round((note.last - note.first) * hop_s / SIXTEENTH_S)
        rhythm.append((onset % hooks.STEPS, max(1, length)))
    return rhythm


def home_degree(ladder, tonic, originals):
    centre = median(originals)
    homes = [i for i in range(len(ladder)) if ladder[i] % 12 == tonic]
    return min(homes, key=lambda i: abs(ladder[i] - centre))


def placed(steps, line, ladder, home):
    best = None
    for octave in (-OCTAVE_DEGREES, 0, OCTAVE_DEGREES):
        wanted = [
            min(max(home + octave + step, 0), len(ladder) - 1) for step in steps
        ]
        kept = [
            _within(ladder, degree, original)
            for degree, original in zip(wanted, line, strict=True)
        ]
        miss = sum(abs(a - b) for a, b in zip(wanted, kept, strict=True)) / len(
            steps
        )
        if best is None or miss < best[0]:
            best = (miss, [int(ladder[degree]) for degree in kept])
    return best


def _drawn(rng, rhythm, spec, feel, head, end):
    if head:
        tail = hooks._draw(rng, rhythm[len(head) :], spec, feel, head[-1])
        steps = list(head) + tail
    else:
        steps = hooks._draw(rng, rhythm, spec, feel)
    if end is not None:
        steps[-1] = min(end, key=lambda c: (abs(c - steps[-1]), c))
    return steps


def unsingable_steps(before, after):
    return sum(
        (b2 - b1) * (a2 - a1) < 0
        or abs(a2 - a1) > max(MAX_LEAP, abs(b2 - b1))
        or abs((a2 - a1) - (b2 - b1)) > MAX_STRETCH
        for b1, b2, a1, a2 in zip(
            before, before[1:], after, after[1:], strict=False
        )
    )


def compose_phrase(rng, line, rhythm, ladder, home, plan):
    spec, feel, mood, shape, head, end = plan
    best, best_score = None, None
    for _ in range(hooks.CANDIDATES):
        steps = _drawn(rng, rhythm, spec, feel, head, end)
        miss, pitches = placed(steps, line, ladder, home)
        score = hooks.score_hook(rhythm, steps, spec, mood)
        if not head:
            score += hooks.SHAPE_WEIGHT * hooks.shape_fit(shape, steps)
        if not hooks.sticks(steps, spec):
            score -= hooks.BROKEN_HOOK
        score -= FIT_WEIGHT * miss
        score -= CONTOUR_WEIGHT * unsingable_steps(line, pitches)
        if changed_share(line, pitches) < CHANGED_SHARE:
            score -= UNCHANGED_PENALTY
        score += rng.random() * 0.4
        if best_score is None or score > best_score:
            best, best_score = (steps, pitches), score
    return best


def new_pitches(
    notes, pitches, tonic, seed, gap_frames, style=DEFAULT_STYLE, hop_s=None
):
    hop_s = hop_s or tuning.HOP / tuning.ANALYSIS_RATE
    ladder = scale_ladder(pitches)
    stable = stable_classes(pitches, tonic)
    originals = [note.pitch for note in notes]
    if not originals:
        return []
    rng = random.Random(f"tune:{seed}:{style}")
    spec = genre_feel.feel_for(style).hook
    mood = rng.choice(sorted(moods.MOOD_FEELS))
    feel = moods.mood_for(mood)
    shape = rng.choice(feel.shapes)
    home = home_degree(ladder, tonic, originals)
    out = list(originals)
    made, hook, composed = {}, None, 0
    groups = phrases_of(notes, gap_frames)
    for number, group in enumerate(groups):
        line = tuple(originals[index] for index in group)
        if line not in made:
            if len(group) < 2:
                degree = _degree(ladder, line[0])
                made[line] = [
                    int(ladder[_stable(ladder, degree, line[0], stable)])
                ]
            else:
                head = ()
                if hook is not None:
                    head = tuple(hook[: min(len(hook), len(group)) // 2])
                answers = composed % 2 == 1
                last = number == len(groups) - 1
                end = (ANSWER_END,) if last or answers else CALL_ENDS
                rhythm = phrase_rhythm(notes, group, hop_s)
                steps, placed_line = compose_phrase(
                    rng,
                    line,
                    rhythm,
                    ladder,
                    home,
                    (spec, feel, mood, shape, head, end),
                )
                if hook is None:
                    hook = steps
                composed += 1
                made[line] = placed_line
        for index, pitch in zip(group, made[line], strict=True):
            out[index] = pitch
    return out


def follow_anchors(notes, targets, pitches, longest, gap_frames):
    ladder = scale_ladder(pitches)
    out = list(targets)
    for group in phrases_of(notes, gap_frames):
        anchors = [
            i for i in group if notes[i].last - notes[i].first >= longest
        ]
        if not anchors:
            continue
        for index in group:
            if index in anchors:
                continue
            before = [i for i in anchors if i < index]
            anchor = before[-1] if before else anchors[0]
            steps = _degree(ladder, out[anchor]) - _degree(
                ladder, notes[anchor].pitch
            )
            degree = _degree(ladder, notes[index].pitch) + steps
            out[index] = int(ladder[min(max(degree, 0), len(ladder) - 1)])
    return out


def changed_share(before, after):
    if not before:
        return 0.0
    return sum(a != b for a, b in zip(before, after, strict=True)) / len(before)


def _held_pieces(centre, shortest):
    pieces, start, pitch, moved = [], 0, round(centre[0]), None
    for index, value in enumerate(centre):
        if abs(value - pitch) <= NOTE_CHANGE:
            moved = None
            continue
        moved = index if moved is None else moved
        if index - moved + 1 >= shortest:
            pieces.append((start, moved))
            start = moved
            pitch = round(float(np.median(centre[moved : index + 1])))
            moved = None
    pieces.append((start, len(centre)))
    return pieces


def sung_notes(centre, runs, shortest):
    notes = []
    for start, stop in runs:
        for first, last in _held_pieces(centre[start:stop], shortest):
            pitch = int(
                np.round(np.median(centre[start + first : start + last]))
            )
            notes.append(SungNote(start + first, start + last, pitch))
    return notes


def held_pitch(note, centre=None):
    if centre is None:
        return float(note.pitch)
    sung = centre[note.first : note.last]
    sung = sung[np.abs(sung - note.pitch) <= HELD_REACH]
    return float(np.median(sung)) if sung.size else float(note.pitch)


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
        shift[note.first : note.last] = target - held
        voiced[note.first : note.last] = True
    if centre is None:
        moved = eased(shift, voiced, step)
    else:
        moved = follow_singer(shift, notes, helds, centre, step)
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
    if not np.isfinite(hz) or hz <= 0:
        return 0.0
    lag = tuning.ANALYSIS_RATE / hz
    size = int(2 * lag)
    start = frame * tuning.HOP
    longest = int(lag * (1 + PERIOD_REACH)) + 1
    if start + size + longest > len(mono):
        return 0.0
    head = mono[start : start + size]
    energy = float(np.dot(head, head))
    if energy <= 1e-10:
        return 0.0
    best = 0.0
    for shift in range(int(lag * (1 - PERIOD_REACH)), longest + 1):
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
    for frame in np.flatnonzero(near & ~keep):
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


def _analysis(mono, should_stop):
    options = VocalMelodyOptions(
        sample_rate=tuning.ANALYSIS_RATE,
        hop_length=tuning.HOP,
        fmin=tuning.FMIN,
        fmax=tuning.FMAX,
    )
    if len(mono) < options.frame_length:
        return None
    f0, probability = _track_pitch(mono, options, None, should_stop)
    f0 = np.where(probability >= tuning.MIN_VOICED_PROB, f0, np.nan)
    f0 = tuning._refined_pitch(mono, f0)
    smooth, runs = _smooth_contour(librosa.hz_to_midi(f0), options)
    if not runs:
        return None
    return smooth, runs


def sing_new_tune(
    data,
    sample_rate,
    seed=0,
    key=None,
    should_stop=None,
    style=DEFAULT_STYLE,
):
    data = np.asarray(data, dtype=np.float64)
    channels = data if data.ndim == 2 else data[:, None]
    mono = channels.mean(axis=1)
    if sample_rate != tuning.ANALYSIS_RATE:
        mono = librosa.resample(
            mono, orig_sr=int(sample_rate), target_sr=tuning.ANALYSIS_RATE
        )
    found = _analysis(mono, should_stop)
    if found is None:
        return data, None
    smooth, runs = found
    hop_s = tuning.HOP / tuning.ANALYSIS_RATE
    centre = tuning._centre(smooth, runs)
    (smooth, centre), runs = through_dropouts(
        (smooth, centre), runs, int(DROPOUT_S / hop_s)
    )
    gap, edge = int(BRIDGE_S / hop_s), int(EDGE_S / hop_s)
    sung_runs = joined(runs, gap)
    held = bridged(centre, runs, gap)
    notes = sung_notes(held, sung_runs, max(int(SHORTEST_NOTE_S / hop_s), 1))
    if key is None:
        key = tuning._key_of(tuning._sung_notes(centre, hop_s))
    if key is None or not notes:
        return data, None
    name, pitches = key
    tonic = tonic_of(name)
    phrase_gap = int(PHRASE_GAP_S / hop_s)
    targets = new_pitches(notes, pitches, tonic, seed, phrase_gap, style, hop_s)
    targets = follow_anchors(
        notes, targets, pitches, int(ANCHOR_S / hop_s), phrase_gap
    )
    shift = tune_shift(len(smooth), notes, targets, SHIFT_RATE * hop_s, held)
    pitch = widened(bridged(smooth, runs, gap), sung_runs, edge)
    shift = widened(shift, sung_runs, edge)
    keep = pitched(mono, librosa.midi_to_hz(pitch), runs, max(gap, edge))
    pitch = np.where(keep, pitch, np.nan)
    shift = _stabilize_shift(shift, keep, max(int(FINAL_SMOOTH_S / hop_s), 1))
    sung = tuning.retuned(
        channels, sample_rate, librosa.midi_to_hz(pitch), shift
    )
    sung = sung if data.ndim == 2 else sung[:, 0]
    moved = [abs(t - n.pitch) for n, t in zip(notes, targets, strict=True)]
    return sung, NewTune(
        name,
        tuple(
            (n.first * hop_s, n.last * hop_s, int(t))
            for n, t in zip(notes, targets, strict=True)
        ),
        tuple(n.pitch for n in notes),
        changed_share([n.pitch for n in notes], targets),
        max(moved) if moved else 0,
    )


def tonic_of(name):
    from korshmer.constants import NOTE_NAMES

    root = (name or "C").split()[0]
    return NOTE_NAMES.index(root) if root in NOTE_NAMES else 0


def sing_new_tune_file(path, seed=0, should_stop=None, style=DEFAULT_STYLE):
    from korshmer.audio_processing import clip_polish

    data, sample_rate = clip_polish._read(path)
    sung, tune = sing_new_tune(
        data, sample_rate, seed, should_stop=should_stop, style=style
    )
    if tune is None:
        return None, None
    target = clip_polish.fixed_clip_path(path, f"newtune{seed % 10000}")
    peak = float(np.max(np.abs(sung))) if sung.size else 0.0
    if peak > 1.0:
        sung = sung / peak
    clip_polish._write(target, sung.astype(np.float32), sample_rate)
    return target, tune
