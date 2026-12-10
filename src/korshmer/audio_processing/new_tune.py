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

MAX_SHIFT = 3
PULL_FROM = 2
MAX_LEAP = 5
SHORTEST_NOTE_S = 0.22
NOTE_CHANGE = 0.9
PHRASE_GAP_S = 0.45
STABLE_DEGREES = (0, 2, 4)
CHANGED_SHARE = 0.4
DRAWS = 24
GLIDE_S = 0.04
HELD_REACH = 1.0
BRIDGE_S = 0.09
EDGE_S = 0.03
PERIODIC_MIN = 0.78
ANCHOR_S = 0.25
PERIOD_REACH = 0.03
FINAL_SMOOTH_S = 0.03
WALK_STEPS = (-2, -1, -1, 1, 1, 2)
START_MOVES = (-2, -1, 1, 2)
TRANSFORMS = ("invert", "walk")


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


def phrase_line(originals, ladder, stable, rng, transform):
    degrees = [_degree(ladder, pitch) for pitch in originals]
    new = [_within(ladder, degrees[0] + rng.choice(START_MOVES), originals[0])]
    for index in range(1, len(degrees)):
        step = degrees[index] - degrees[index - 1]
        if step == 0:
            move = 0
        elif transform == "invert":
            move = -step
        else:
            move = rng.choice(WALK_STEPS)
        wanted = new[-1] + move
        apart = ladder[min(max(wanted, 0), len(ladder) - 1)] - originals[index]
        if abs(apart) > PULL_FROM:
            wanted -= int(np.sign(apart))
        chosen = _within(ladder, wanted, originals[index])
        if abs(ladder[chosen] - ladder[new[-1]]) > MAX_LEAP:
            chosen = _within(ladder, new[-1], originals[index])
        new.append(chosen)
    new[-1] = _stable(ladder, new[-1], originals[-1], stable)
    return [int(ladder[degree]) for degree in new]


def phrases_of(notes, gap_frames):
    groups = [[0]] if notes else []
    for index in range(1, len(notes)):
        if notes[index].first - notes[index - 1].last > gap_frames:
            groups.append([])
        groups[-1].append(index)
    return groups


def new_pitches(notes, pitches, tonic, seed, gap_frames):
    ladder = scale_ladder(pitches)
    stable = stable_classes(pitches, tonic)
    originals = [note.pitch for note in notes]
    groups = phrases_of(notes, gap_frames)
    best, best_share = list(originals), 0.0
    for draw in range(DRAWS):
        rng = random.Random(f"tune:{seed}:{draw}")
        made = {}
        out = list(originals)
        for group in groups:
            line = tuple(originals[index] for index in group)
            if line not in made:
                transform = rng.choice(TRANSFORMS)
                made[line] = phrase_line(line, ladder, stable, rng, transform)
            for index, pitch in zip(group, made[line], strict=True):
                out[index] = pitch
        share = changed_share(originals, out)
        if share >= CHANGED_SHARE:
            return out
        if share > best_share:
            best, best_share = out, share
    return best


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


def tune_shift(length, notes, targets, glide, centre=None):
    shift = np.zeros(length)
    voiced = np.zeros(length, dtype=bool)
    for note, target in zip(notes, targets, strict=True):
        held = note.pitch
        if centre is not None:
            held = np.clip(
                centre[note.first : note.last],
                note.pitch - HELD_REACH,
                note.pitch + HELD_REACH,
            )
        shift[note.first : note.last] = target - held
        voiced[note.first : note.last] = True
    smoothed = uniform_filter1d(shift, max(glide, 1), mode="nearest")
    return np.where(voiced, smoothed, 0.0)


def bridged(values, runs, longest):
    out = np.array(values, dtype=np.float64)
    for (_, before), (after, _) in zip(runs, runs[1:], strict=False):
        if 0 < after - before <= longest:
            steps = np.linspace(0.0, 1.0, after - before + 2)[1:-1]
            out[before:after] = out[before - 1] + steps * (
                out[after] - out[before - 1]
            )
    return out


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


def sing_new_tune(data, sample_rate, seed=0, key=None, should_stop=None):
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
    targets = new_pitches(notes, pitches, tonic, seed, phrase_gap)
    targets = follow_anchors(
        notes, targets, pitches, int(ANCHOR_S / hop_s), phrase_gap
    )
    shift = tune_shift(len(smooth), notes, targets, int(GLIDE_S / hop_s), held)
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


def sing_new_tune_file(path, seed=0, should_stop=None):
    from korshmer.audio_processing import clip_polish

    data, sample_rate = clip_polish._read(path)
    sung, tune = sing_new_tune(data, sample_rate, seed, should_stop=should_stop)
    if tune is None:
        return None, None
    target = clip_polish.fixed_clip_path(path, f"newtune{seed % 10000}")
    peak = float(np.max(np.abs(sung))) if sung.size else 0.0
    if peak > 1.0:
        sung = sung / peak
    clip_polish._write(target, sung.astype(np.float32), sample_rate)
    return target, tune
