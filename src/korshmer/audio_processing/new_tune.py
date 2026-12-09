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

MAX_SHIFT = 4
PULL_FROM = 2
MAX_LEAP = 7
SHORTEST_NOTE_S = 0.07
PHRASE_GAP_S = 0.45
STABLE_DEGREES = (0, 2, 4)
CHANGED_SHARE = 0.4
DRAWS = 24
GLIDE_S = 0.05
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


def changed_share(before, after):
    if not before:
        return 0.0
    return sum(a != b for a, b in zip(before, after, strict=True)) / len(before)


def sung_notes(centre, runs, shortest):
    notes = []
    for start, stop in runs:
        rounded = np.round(centre[start:stop])
        edges = np.flatnonzero(np.diff(rounded)) + 1
        pieces = [
            (start + first, start + last)
            for first, last in zip(
                (0, *edges), (*edges, stop - start), strict=True
            )
        ]
        merged = []
        for first, last in pieces:
            if merged and last - first < shortest:
                merged[-1] = (merged[-1][0], last)
            else:
                merged.append((first, last))
        if len(merged) > 1 and merged[0][1] - merged[0][0] < shortest:
            merged[1] = (merged[0][0], merged[1][1])
            merged.pop(0)
        for first, last in merged:
            pitch = int(np.round(np.median(centre[first:last])))
            notes.append(SungNote(first, last, pitch))
    return notes


def tune_shift(length, notes, targets, glide):
    shift = np.zeros(length)
    voiced = np.zeros(length, dtype=bool)
    for note, target in zip(notes, targets, strict=True):
        shift[note.first : note.last] = target - note.pitch
        voiced[note.first : note.last] = True
    smoothed = uniform_filter1d(shift, max(glide, 1), mode="nearest")
    return np.where(voiced, smoothed, 0.0)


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
    notes = sung_notes(centre, runs, max(int(SHORTEST_NOTE_S / hop_s), 1))
    if key is None:
        key = tuning._key_of(tuning._sung_notes(centre, hop_s))
    if key is None or not notes:
        return data, None
    name, pitches = key
    tonic = tonic_of(name)
    targets = new_pitches(
        notes, pitches, tonic, seed, int(PHRASE_GAP_S / hop_s)
    )
    shift = tune_shift(len(smooth), notes, targets, int(GLIDE_S / hop_s))
    sung = tuning.retuned(
        channels, sample_rate, librosa.midi_to_hz(smooth), shift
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
