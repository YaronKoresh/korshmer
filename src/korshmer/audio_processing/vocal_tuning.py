from dataclasses import dataclass

import librosa
import numpy as np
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
FADE_S = 0.01
MAX_SHIFT = 4.0
MIN_SHIFT = 1e-3
SHIFT_WINDOW_S = 0.046
SHIFT_OVERLAP = 8
SHIFT_PADDING = 1
PEAK_FLOOR = 1e-3
PEAK_REACH = 2
LIFTER_SHARE = 0.7
MAX_FORMANT_GAIN = 4.0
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


def corrections(smooth, runs, pitches):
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
        wanted = np.sign(wanted) * np.maximum(np.abs(wanted) - DEADBAND, 0.0)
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
        if np.any(shift[run[0] : run[-1] + 1] != 0.0)
    ]


def _frame_size(sample_rate):
    size = 1 << int(np.ceil(np.log2(SHIFT_WINDOW_S * sample_rate)))
    return max(size, 256)


def _envelope(magnitude, lifter):
    cepstrum = np.fft.irfft(np.log(magnitude + 1e-9))
    cepstrum[lifter : len(cepstrum) - lifter + 1] = 0.0
    return np.exp(np.fft.rfft(cepstrum).real)


def _formant_gain(magnitude, ratio, lifter):
    envelope = _envelope(magnitude, lifter)
    bins = np.arange(len(magnitude))
    moved = np.interp(bins / ratio, bins, envelope)
    gain = envelope / np.maximum(moved, 1e-9)
    return np.clip(gain, 1.0 / MAX_FORMANT_GAIN, MAX_FORMANT_GAIN)


def _peak_regions(magnitude):
    floor = magnitude.max() * PEAK_FLOOR
    padded = np.pad(magnitude, PEAK_REACH, constant_values=-1.0)
    near = np.lib.stride_tricks.sliding_window_view(padded, 2 * PEAK_REACH + 1)
    peaks = np.flatnonzero(
        (magnitude >= near.max(axis=1)) & (magnitude > floor)
    )
    if peaks.size == 0:
        return peaks, np.zeros(len(magnitude), dtype=int)
    edges = (peaks[:-1] + peaks[1:]) // 2
    return peaks, np.searchsorted(edges, np.arange(len(magnitude)), "right")


def _shifted_frame(spectra, mono, previous, offsets, ratio, hop, lifter):
    size = 2 * (mono.shape[0] - 1)
    magnitude = np.abs(mono)
    peaks, region = _peak_regions(magnitude)
    bins = np.arange(len(magnitude))
    if peaks.size == 0:
        return spectra, np.zeros(len(magnitude))
    phase = np.angle(mono[peaks])
    expected = 2 * np.pi * peaks * hop / size
    drift = np.angle(np.exp(1j * (phase - previous[peaks] - expected)))
    omega = (expected + drift) / hop
    moves = np.rint(peaks * (ratio - 1.0)).astype(int)
    turned = offsets[peaks] + (ratio - 1.0) * omega * hop
    target = bins + moves[region]
    inside = (target >= 0) & (target < len(magnitude))
    rotation = np.exp(1j * (turned[region] - np.pi * moves[region]))
    gain = _formant_gain(magnitude, ratio, lifter)
    out = np.zeros_like(spectra)
    for channel in range(spectra.shape[0]):
        np.add.at(
            out[channel], target[inside], (spectra[channel] * rotation)[inside]
        )
        out[channel] *= gain
    return out, turned[region]


def _spectral_shift(data, sample_rate, frames_s, f0, shift):
    window = _frame_size(sample_rate)
    size = window * SHIFT_PADDING
    hop = window // SHIFT_OVERLAP
    spectra = np.stack(
        [
            librosa.stft(
                data[:, channel], n_fft=size, hop_length=hop, win_length=window
            )
            for channel in range(data.shape[1])
        ]
    )
    mono = spectra.mean(axis=0)
    times = np.arange(mono.shape[1]) * hop / sample_rate
    moved = np.interp(times, frames_s, shift)
    known = np.isfinite(f0)
    hz = np.interp(times, frames_s[known], f0[known])
    out = spectra.copy()
    previous = np.angle(mono[:, 0])
    offsets = np.zeros(mono.shape[0])
    for frame in range(mono.shape[1]):
        column = mono[:, frame]
        if abs(moved[frame]) < MIN_SHIFT:
            offsets[:] = 0.0
        else:
            lifter = max(
                int(LIFTER_SHARE * sample_rate / max(hz[frame], FMIN)), 2
            )
            out[:, :, frame], offsets = _shifted_frame(
                spectra[:, :, frame],
                column,
                previous,
                offsets,
                2.0 ** (moved[frame] / 12.0),
                hop,
                lifter,
            )
        previous = np.angle(column)
    return np.stack(
        [
            librosa.istft(
                out[channel],
                hop_length=hop,
                n_fft=size,
                win_length=window,
                length=data.shape[0],
            )
            for channel in range(data.shape[1])
        ],
        axis=1,
    )


def retuned(data, sample_rate, f0, shift):
    data = np.asarray(data, dtype=np.float64)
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
    fade = np.zeros(data.shape[0])
    ramp = max(int(FADE_S * sample_rate), 1)
    for start, stop in spans:
        first = int(frames[start] * sample_rate)
        last = min(int((frames[stop - 1] + hop_s) * sample_rate), data.shape[0])
        if last - first < 2 * ramp:
            continue
        fade[first:last] = 1.0
        rise = np.linspace(0.0, 1.0, ramp, endpoint=False)
        fade[first : first + ramp] = rise
        fade[last - ramp : last] = np.minimum(
            fade[last - ramp : last], rise[::-1]
        )
    if not fade.any():
        return data.copy()
    shifted = _spectral_shift(data, sample_rate, frames, f0, shift)
    return data + fade[:, None] * (shifted - data)


def tune_vocal(data, sample_rate, key=None, should_stop=None):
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
    f0 = np.where(probability >= MIN_VOICED_PROB, f0, np.nan)
    f0 = _refined_pitch(mono, f0)
    midi = librosa.hz_to_midi(f0)
    smooth, runs = _smooth_contour(midi, options)
    if not runs:
        return data, TuningReading(None, False, 0.0, 0.0, 0.0)
    from_song = key is not None
    if key is None:
        key = _key_of(_sung_notes(_centre(smooth, runs), HOP / ANALYSIS_RATE))
    name, pitches = key if key is not None else (None, CHROMATIC)
    shift, _centre_line = corrections(smooth, runs, pitches)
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
