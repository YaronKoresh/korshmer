from dataclasses import dataclass

import librosa
import numpy as np
import pyworld
from scipy.ndimage import median_filter, uniform_filter1d

from korshmer.audio_processing.vocal_melody import (
    VocalMelodyOptions,
    _smooth_contour,
    _track_pitch,
)
from korshmer.constants import NOTE_NAMES, SCALES

ANALYSIS_RATE = 22050
HOP = 256
FMIN = 65.0
FMAX = 1000.0
MIN_VOICED_PROB = 0.3
SURE_VOICED_PROB = 0.6
SHORTEST_TUNED_S = 0.3
YIN_AGREEMENT = 0.5
CENTRE_S = 0.2
RETUNE_S = 0.08
EDGE_FRAMES = 4
GLIDE_START = 0.5
GLIDE_WIDTH = 0.5
SWITCH_COST = 1.5
STATE_COST_LIMIT = 2.5
MAX_CORRECTION = 1.5
DEADBAND = 0.03
MIN_KEY_NOTES = 8
MIN_KEY_PITCHES = 3
FADE_S = 0.015
MAX_SHIFT = 4.0
MIN_SHIFT = 1e-3
WORLD_FRAME_S = 0.005
WORLD_MARGIN_S = 0.05
WORLD_SHORTEST_S = 0.05
WORLD_ENVELOPE_FRAMES = 3
WORLD_NOISE_SHARE = 0.7
LEVEL_WINDOW_S = 0.05
BLEND_WINDOW_S = 0.02
MAX_LEVEL_GAIN = 4.0
DRIFT_S = 4.0
MIN_DRIFT_NOTES = 4
DRIFT_AGREEMENT = 0.6
CHROMATIC = tuple(range(12))


@dataclass(frozen=True)
class TuningReading:
    key: str | None
    from_song: bool
    average_cents: float
    largest_cents: float
    tuned_seconds: float

    @property
    def changed(self):
        return self.tuned_seconds > 0.0


def scale_pitches(root, name):
    return tuple(sorted({(int(root) + step) % 12 for step in SCALES[name]}))


def _key_of(notes):
    from korshmer import key_finding

    notes = list(notes)
    if len(notes) < MIN_KEY_NOTES:
        return None
    if len({note.pitch % 12 for note in notes}) < MIN_KEY_PITCHES:
        return None
    root, name = key_finding.find_key(notes)
    return f"{NOTE_NAMES[int(root) % 12]} {name}", scale_pitches(root, name)


def song_key(song):
    from korshmer import key_finding

    if song is None:
        return None
    return _key_of(key_finding.midi_notes(song))


def _sung_notes(centre, hop_s):
    from korshmer.key_finding import Sounded

    rounded = np.where(np.isfinite(centre), np.round(centre), -1)
    notes = []
    start = 0
    for frame in range(1, len(rounded) + 1):
        if frame < len(rounded) and rounded[frame] == rounded[start]:
            continue
        if rounded[start] >= 0:
            notes.append(
                Sounded(int(rounded[start]), start * hop_s, frame * hop_s)
            )
        start = frame
    return notes


def _refined_pitch(mono, f0):
    yin = librosa.yin(
        mono,
        fmin=FMIN,
        fmax=FMAX,
        sr=ANALYSIS_RATE,
        frame_length=2048,
        hop_length=HOP,
    )[: len(f0)]
    refined = f0.copy()
    agree = np.isfinite(f0) & (
        np.abs(
            12
            * np.log2(
                np.maximum(yin, 1e-6) / np.where(np.isfinite(f0), f0, 1.0)
            )
        )
        < YIN_AGREEMENT
    )
    refined[agree] = yin[agree]
    return refined


def _centre(smooth, runs):
    window = max(int(round(CENTRE_S * ANALYSIS_RATE / HOP)), 1)
    centre = np.full(smooth.shape, np.nan)
    for start, stop in runs:
        segment = smooth[start:stop]
        if len(segment) < window:
            centre[start:stop] = np.median(segment)
        else:
            centre[start:stop] = median_filter(
                segment, size=window, mode="nearest"
            )
    return centre


def _allowed_path(segment, pitches):
    low = int(np.floor(segment.min())) - 2
    high = int(np.ceil(segment.max())) + 2
    states = np.array([n for n in range(low, high + 1) if n % 12 in pitches])
    cost = np.minimum(np.abs(segment[:, None] - states), STATE_COST_LIMIT)
    total = cost[0].copy()
    jumped = np.zeros(cost.shape, dtype=bool)
    source = np.zeros(len(segment), dtype=int)
    for frame in range(1, len(segment)):
        best = int(total.argmin())
        alternative = total[best] + SWITCH_COST
        jumped[frame] = alternative < total
        source[frame] = best
        total = np.where(jumped[frame], alternative, total) + cost[frame]
    state = int(total.argmin())
    path = np.empty(len(segment))
    for frame in range(len(segment) - 1, -1, -1):
        path[frame] = states[state]
        if jumped[frame, state]:
            state = source[frame]
    return path


def _edge_ramp(length):
    ramp = np.ones(length)
    edge = min(EDGE_FRAMES, length // 2)
    if edge:
        rise = np.arange(1, edge + 1) / (edge + 1)
        ramp[:edge] = rise
        ramp[length - edge :] = rise[::-1]
    return ramp


def _note_votes(centre, runs):
    places, deviations = [], []
    for start, stop in runs:
        rounded = np.round(centre[start:stop])
        edges = np.flatnonzero(np.diff(rounded)) + 1
        for first, last in zip(
            (0, *edges), (*edges, stop - start), strict=True
        ):
            part = centre[start + first : start + last]
            places.append(start + (first + last) / 2)
            deviations.append(float(np.median(part - np.round(part))))
    return np.asarray(places), np.asarray(deviations)


def drift(centre, runs):
    offset = np.zeros(centre.shape)
    places, deviations = _note_votes(centre, runs)
    if len(places) < MIN_DRIFT_NOTES:
        return offset
    votes = np.concatenate(([0], np.cumsum(np.exp(2j * np.pi * deviations))))
    reach = DRIFT_S * ANALYSIS_RATE / HOP / 2
    for start, stop in runs:
        frames = np.arange(start, stop)
        low = np.searchsorted(places, frames - reach)
        high = np.searchsorted(places, frames + reach, side="right")
        nearest = np.clip(
            np.searchsorted(places, frames) - MIN_DRIFT_NOTES // 2,
            0,
            len(places) - MIN_DRIFT_NOTES,
        )
        few = high - low < MIN_DRIFT_NOTES
        low = np.where(few, nearest, low)
        high = np.where(few, nearest + MIN_DRIFT_NOTES, high)
        mean = (votes[high] - votes[low]) / (high - low)
        agreed = np.abs(mean) >= DRIFT_AGREEMENT
        offset[start:stop] = np.where(agreed, np.angle(mean) / (2 * np.pi), 0.0)
    return offset


def corrections(smooth, runs, pitches, deadband=DEADBAND):
    centre = _centre(smooth, runs)
    offset = drift(centre, runs)
    shift = np.zeros(smooth.shape)
    retune = max(int(round(RETUNE_S * ANALYSIS_RATE / HOP)), 1)
    for start, stop in runs:
        segment = centre[start:stop]
        target = _allowed_path(segment - offset[start:stop], pitches)
        wanted = np.clip(target - segment, -MAX_CORRECTION, MAX_CORRECTION)
        apart = np.abs(smooth[start:stop] - segment)
        steady = np.clip(1.0 - (apart - GLIDE_START) / GLIDE_WIDTH, 0.0, 1.0)
        wanted = uniform_filter1d(wanted * steady, retune, mode="nearest")
        wanted *= _edge_ramp(stop - start)
        wanted = np.sign(wanted) * np.maximum(np.abs(wanted) - deadband, 0.0)
        shift[start:stop] = wanted
    return shift, centre


def _spans(shift, voiced):
    index = np.flatnonzero(voiced)
    if index.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(index) > 1) + 1
    return [
        (run[0], run[-1] + 1)
        for run in np.split(index, breaks)
        if np.any(np.abs(shift[run[0] : run[-1] + 1]) >= MIN_SHIFT)
    ]


def _world_frames(frames_s, values, times):
    return np.interp(times, frames_s, values)


def _world_span(channel, sample_rate, times, hz, semitones):
    """Re-sing one stretch of voice at its new pitch with the WORLD vocoder."""
    signal = np.ascontiguousarray(channel, dtype=np.float64)
    hz = pyworld.stonemask(signal, hz, times, sample_rate)
    envelope = pyworld.cheaptrick(signal, hz, times, sample_rate, f0_floor=FMIN)
    envelope = np.exp(
        uniform_filter1d(
            np.log(envelope + 1e-16), WORLD_ENVELOPE_FRAMES, axis=0
        )
    )
    noise = pyworld.d4c(signal, hz, times, sample_rate)
    voiced = hz > 0
    noise[voiced] *= WORLD_NOISE_SHARE
    moved = hz * 2.0 ** (semitones / 12.0)
    sung = pyworld.synthesize(
        moved, envelope, noise, sample_rate, WORLD_FRAME_S * 1000.0
    )
    out = np.zeros(len(signal))
    out[: min(len(sung), len(out))] = sung[: len(out)]
    return _matched_level(out, signal, sample_rate)


def _matched_level(sung, signal, sample_rate):
    """Keep the loudness of the voice as it was sung, moment by moment."""
    size = max(int(LEVEL_WINDOW_S * sample_rate), 1)
    before = np.sqrt(np.maximum(uniform_filter1d(signal**2, size), 0.0))
    after = np.sqrt(np.maximum(uniform_filter1d(sung**2, size), 0.0))
    gain = before / np.maximum(after, 1e-9)
    return sung * np.clip(gain, 1.0 / MAX_LEVEL_GAIN, MAX_LEVEL_GAIN)


def _world_shift(data, sample_rate, frames_s, f0, shift, spans):
    f0 = np.asarray(f0, dtype=np.float64)
    known = np.isfinite(f0) & (f0 > 0)
    hz_frames = np.where(known, f0, 0.0)
    hop_s = HOP / ANALYSIS_RATE
    margin = int(WORLD_MARGIN_S * sample_rate)
    out = data.copy()
    for start, stop in spans:
        first = max(int(frames_s[start] * sample_rate) - margin, 0)
        last = min(
            int((frames_s[stop - 1] + hop_s) * sample_rate) + margin,
            data.shape[0],
        )
        if last - first < int(WORLD_SHORTEST_S * sample_rate):
            continue
        times = np.arange(0.0, (last - first) / sample_rate, WORLD_FRAME_S)
        clock = times + first / sample_rate
        voiced = _world_frames(frames_s, known.astype(float), clock) > 0.5
        hz = np.where(voiced, _world_frames(frames_s, hz_frames, clock), 0.0)
        semitones = _world_frames(frames_s, shift, clock)
        piece = data[first:last]
        middle = piece.mean(axis=1)
        voice = _world_span(middle, sample_rate, times, hz, semitones)
        level = np.sqrt(np.mean(middle**2)) + 1e-12
        balance = np.sqrt(np.mean(piece**2, axis=0)) / level
        out[first:last] = voice[:, None] * balance[None, :]
    return out


def _crossfaded(data, shifted, fade, sample_rate):
    """Blend into the new voice keeping the loudness even, however much the
    two voices are in step with each other where they overlap."""
    rise = np.sin(0.5 * np.pi * np.clip(fade, 0.0, 1.0))
    fall = np.cos(0.5 * np.pi * np.clip(fade, 0.0, 1.0))
    size = max(int(BLEND_WINDOW_S * sample_rate), 1)
    a, b = data.mean(axis=1), shifted.mean(axis=1)
    both = uniform_filter1d(a * b, size)
    apart = np.sqrt(
        np.maximum(
            uniform_filter1d(a * a, size) * uniform_filter1d(b * b, size), 0.0
        )
    )
    together = np.clip(both / np.maximum(apart, 1e-12), -0.9, 1.0)
    power = rise**2 + fall**2 + 2.0 * together * rise * fall
    even = 1.0 / np.sqrt(np.maximum(power, 1e-3))
    return (fall * even)[:, None] * data + (rise * even)[:, None] * shifted


def retuned(data, sample_rate, f0, shift):
    data = np.asarray(data, dtype=np.float64)
    if not data.size or not np.isfinite(data).all() or sample_rate <= 0:
        return data
    if data.ndim == 1:
        data = data[:, None]
    known = np.isfinite(f0)
    if not known.any():
        return data
    shift = np.clip(np.asarray(shift, dtype=np.float64), -MAX_SHIFT, MAX_SHIFT)
    spans = _spans(shift, known)
    if not spans:
        return data.copy()
    frames = np.arange(len(f0)) * HOP / ANALYSIS_RATE
    hop_s = HOP / ANALYSIS_RATE
    ramp = max(int(FADE_S * sample_rate), 1)
    inside = np.zeros(data.shape[0])
    for start, stop in spans:
        first = int(frames[start] * sample_rate)
        last = min(int((frames[stop - 1] + hop_s) * sample_rate), data.shape[0])
        if last - first >= 2 * ramp:
            inside[first:last] = 1.0
    moving = (np.abs(shift) >= MIN_SHIFT) & known
    clock = np.arange(data.shape[0]) / sample_rate
    nearest = np.clip(np.rint(clock / hop_s).astype(int), 0, len(moving) - 1)
    fade = uniform_filter1d(moving[nearest] * inside, ramp)
    if not fade.any():
        return data.copy()
    shifted = _world_shift(data, sample_rate, frames, f0, shift, spans)
    out = _crossfaded(data, shifted, fade, sample_rate)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def tune_vocal(
    data,
    sample_rate,
    key=None,
    should_stop=None,
    deadband=DEADBAND,
    min_voiced_prob=SURE_VOICED_PROB,
    shortest_s=SHORTEST_TUNED_S,
):
    data = np.asarray(data, dtype=np.float64)
    channels = data if data.ndim == 2 else data[:, None]
    mono = channels.mean(axis=1)
    if sample_rate != ANALYSIS_RATE:
        mono = librosa.resample(
            mono, orig_sr=int(sample_rate), target_sr=ANALYSIS_RATE
        )
    options = VocalMelodyOptions(
        sample_rate=ANALYSIS_RATE, hop_length=HOP, fmin=FMIN, fmax=FMAX
    )
    if len(mono) < options.frame_length:
        return data, TuningReading(None, False, 0.0, 0.0, 0.0)
    f0, probability = _track_pitch(mono, options, None, should_stop)
    f0 = np.where(probability >= min_voiced_prob, f0, np.nan)
    f0 = _refined_pitch(mono, f0)
    midi = librosa.hz_to_midi(f0)
    smooth, runs = _smooth_contour(midi, options)
    shortest = int(shortest_s * ANALYSIS_RATE / HOP)
    runs = [(start, stop) for start, stop in runs if stop - start >= shortest]
    if not runs:
        return data, TuningReading(None, False, 0.0, 0.0, 0.0)
    from_song = key is not None
    if key is None:
        key = _key_of(_sung_notes(_centre(smooth, runs), HOP / ANALYSIS_RATE))
    name, pitches = key if key is not None else (None, CHROMATIC)
    shift, _centre_line = corrections(smooth, runs, pitches, deadband)
    moved = shift != 0.0
    if not moved.any():
        return data, TuningReading(name, from_song, 0.0, 0.0, 0.0)
    pitch_hz = librosa.midi_to_hz(smooth)
    tuned = retuned(channels, sample_rate, pitch_hz, shift)
    tuned = tuned if data.ndim == 2 else tuned[:, 0]
    cents = np.abs(shift[moved]) * 100.0
    return tuned, TuningReading(
        name,
        from_song,
        float(cents.mean()),
        float(cents.max()),
        float(moved.sum() * HOP / ANALYSIS_RATE),
    )


def summary(reading):
    if not reading.changed:
        return "voice already in tune, so its pitch was kept"
    scale = reading.key if reading.key is not None else "the nearest notes"
    return (
        f"voice tuned to {scale} "
        f"(average {reading.average_cents:.0f} cents, "
        f"at most {reading.largest_cents:.0f})"
    )
