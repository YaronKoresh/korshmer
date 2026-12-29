from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import linalg, signal
from scipy.ndimage import (
    gaussian_filter1d,
    maximum_filter1d,
    median_filter,
    minimum_filter,
)

FRAME = 2048
HOP = 512
BLOCK_FRAMES = 2048
NEIGHBOUR_FRAMES = 3
CONTEXT_FRAMES = 10
HOLE_DEPTH_DB = 4.0
FILL_BELOW_DB = 0.5
MAX_FILL_DB = 24.0
ACTIVE_RANGE_DB = 60.0
STEADY_FRAME_DB = 3.0
SILENT_LEVEL = 1e-7
SYNTHESIS_NORM = 1.5

DIP_LOW_HZ = 100.0
DIP_HIGH_HZ = 10000.0
DIP_FINE_OCTAVES = 1.0 / 6.0
DIP_WIDE_OCTAVES = 3.0
DIP_IGNORE_DB = 0.5
MAX_DIP_FILL_DB = 12.0
DIP_ROUNDS = 4
DIP_TAPS = 4097
SPECTRUM_SEGMENT = 8192
GRID_POINTS_PER_OCTAVE = 48

PHASE_BAND_EDGES_HZ = (150.0, 300.0, 600.0, 1200.0, 2400.0, 4800.0, 9600.0)
MAX_SIDE_TO_MID = 0.8
MIN_SIDE_GAIN = 0.35
POWER_FLOOR = 1e-20
PHASE_WINDOW_SECONDS = 0.5
PHASE_BURST_RATIO = 1.6
PHASE_BLOCK = 1024

WARBLE_FRAMES = 5
WARBLE_BINS = 9
WARBLE_OVER_TIME_DB = 12.0
WARBLE_OVER_FREQ_DB = 12.0
WARBLE_UNDER_TOP_DB = 20.0
WARBLE_TOP_FRAMES = 21
WARBLE_DAMAGED_SHARE = 0.005
WARBLE_DAMAGED_OVER_TIME_DB = 9.0
WARBLE_KEEP_DB = 3.0
WARBLE_DAMAGED_SPREAD_FRAMES = 3
WARBLE_LOW_HZ = 120.0

NOISE_SEGMENTS = 6
NOISE_BINS = 17
NOISE_RANDOM_DB = 6.0
NOISE_RMS_PER_FLOOR = 3.08
NOISE_OVER = 2.0
NOISE_ONSET = 4.0
NOISE_PERCENTILE = 10.0
NOISE_STEADY_DB = 3.0
NOISE_LOW_HZ = 1000.0
NOISE_MIN_STEADY_SHARE = 0.5
NOISE_MAX_CUT_DB = 12.0
NOISE_SMOOTH_FRAMES = 5
SAMPLE_CHUNK = 32
SAMPLE_EVERY = 4
NOISE_ACTIVE_DB = 40.0
NOISE_MUSIC_SWING_DB = 3.0

HARSH_LOW_HZ = 2500.0
HARSH_HIGH_HZ = 10000.0
BODY_LOW_HZ = 200.0
HARSH_MARGIN_DB = 6.0
HARSH_USUAL_PERCENTILE = 80.0
HARSH_RATIO = 0.6
HARSH_MAX_CUT_DB = 8.0
HARSH_SMOOTH_FRAMES = 2.0
HARSH_EDGE_OCTAVES = 0.5

CLICK_ORDER = 20
CLICK_BLOCK = 8192
CLICK_SIGMA_BLOCK = 128
CLICK_THRESHOLD = 8.0
CLICK_MERGE = 8
CLICK_PAD = 2
CLICK_MAX_SECONDS = 0.001
CLICK_AROUND = 256
CLICK_GUARD = 16
CLICK_STEADY_RATIO = 3.0
CLICK_MAX_PER_SECOND = 20.0

Progress = Callable[[float], None]


def _db(ratio):
    return 20.0 * np.log10(np.maximum(ratio, 1e-12))


def _octave_smooth(values_db, freqs, octaves):
    log_f = np.log2(np.maximum(freqs, 1.0))
    grid = np.arange(log_f[1], log_f[-1], 1.0 / GRID_POINTS_PER_OCTAVE)
    on_grid = np.interp(grid, log_f[1:], values_db[1:])
    sigma = max(octaves * GRID_POINTS_PER_OCTAVE / 2.355, 0.5)
    smoothed = gaussian_filter1d(on_grid, sigma, mode="nearest")
    result = np.interp(log_f, grid, smoothed)
    result[0] = result[1]
    return result


def dip_fill_db(mono, sr):
    segment = min(SPECTRUM_SEGMENT, len(mono))
    freqs, power = signal.welch(mono, fs=sr, nperseg=segment)
    level_db = 10.0 * np.log10(np.maximum(power, POWER_FLOOR))
    outside = (freqs < DIP_LOW_HZ) | (freqs > DIP_HIGH_HZ)
    fill = np.zeros_like(level_db)
    for _round in range(DIP_ROUNDS):
        filled = level_db + fill
        fine = _octave_smooth(filled, freqs, DIP_FINE_OCTAVES)
        wide = _octave_smooth(filled, freqs, DIP_WIDE_OCTAVES)
        more = np.clip(wide - fine - DIP_IGNORE_DB, 0.0, None)
        more[outside] = 0.0
        fill = np.minimum(fill + more, MAX_DIP_FILL_DB)
    fill = _octave_smooth(fill, freqs, DIP_FINE_OCTAVES)
    return freqs, fill


def fill_dips(audio, sr, strength=1.0):
    mono = audio.mean(axis=0)
    if len(mono) < DIP_TAPS or strength <= 0.0:
        return audio
    freqs, fill = dip_fill_db(mono, sr)
    if fill.max() <= 0.0:
        return audio
    gains = 10.0 ** (fill * strength / 20.0)
    nyquist = sr / 2.0
    points = np.concatenate(([0.0], freqs[1:-1] / nyquist, [1.0]))
    shape = np.concatenate(([gains[0]], gains[1:-1], [gains[-1]]))
    taps = signal.firwin2(DIP_TAPS, points, shape)
    return np.stack(
        [signal.oaconvolve(row, taps, mode="same") for row in audio]
    )


def _neighbour_level(magnitude, step):
    count, bins = magnitude.shape
    padded = np.zeros((count + 2 * NEIGHBOUR_FRAMES, bins), magnitude.dtype)
    padded[NEIGHBOUR_FRAMES : NEIGHBOUR_FRAMES + count] = magnitude
    shifted = [
        padded[
            NEIGHBOUR_FRAMES + step * k : NEIGHBOUR_FRAMES + step * k + count
        ]
        for k in range(1, NEIGHBOUR_FRAMES + 1)
    ]
    return np.median(np.stack(shifted), axis=0)


def _hole_gains(magnitude, strength):
    before = _neighbour_level(magnitude, -1)
    after = _neighbour_level(magnitude, 1)
    around = np.minimum(before, after)
    loudest = around.max(axis=1, keepdims=True)
    active = (around > loudest * 10.0 ** (-ACTIVE_RANGE_DB / 20.0)) & (
        around > SILENT_LEVEL
    )
    frame_power = np.sum(magnitude**2, axis=1)
    around_power = np.sum(around**2, axis=1)
    steady = frame_power >= around_power * 10.0 ** (-STEADY_FRAME_DB / 10.0)
    holes = (
        active
        & steady[:, None]
        & (magnitude < around * 10.0 ** (-HOLE_DEPTH_DB / 20.0))
    )
    gains = np.ones(magnitude.shape, dtype=np.float32)
    if not np.any(holes):
        return gains
    wanted = around[holes] * 10.0 ** (-FILL_BELOW_DB / 20.0)
    lift = wanted / np.maximum(magnitude[holes], SILENT_LEVEL)
    lift = np.minimum(lift, 10.0 ** (MAX_FILL_DB / 20.0)) ** strength
    gains[holes] = lift
    return gains


def _warble_islands(magnitude, over_time_db):
    over_time = median_filter(
        magnitude, size=(2 * WARBLE_FRAMES + 1, 1), mode="nearest"
    )
    top = maximum_filter1d(
        magnitude.max(axis=1), WARBLE_TOP_FRAMES, mode="nearest"
    )[:, None]
    islands = (
        (magnitude > over_time * 10.0 ** (over_time_db / 20.0))
        & (magnitude < top * 10.0 ** (-WARBLE_UNDER_TOP_DB / 20.0))
        & (magnitude > SILENT_LEVEL)
    )
    rows, cols = np.nonzero(islands)
    if len(rows):
        half = WARBLE_BINS // 2
        padded = np.pad(magnitude, ((0, 0), (half, half)), mode="edge")
        around = padded[rows[:, None], cols[:, None] + np.arange(WARBLE_BINS)]
        over_freq = np.median(around, axis=1)
        islands[rows, cols] = magnitude[rows, cols] > over_freq * 10.0 ** (
            WARBLE_OVER_FREQ_DB / 20.0
        )
    return islands, over_time


def _warble_gains(magnitude, strength, damaged, low_bin):
    over_time_db, frames = (
        (WARBLE_DAMAGED_OVER_TIME_DB, WARBLE_DAMAGED_SPREAD_FRAMES)
        if damaged
        else (WARBLE_OVER_TIME_DB, 1)
    )
    islands, over_time = _warble_islands(magnitude, over_time_db)
    islands[:, :low_bin] = False
    gains = np.ones(magnitude.shape, dtype=np.float32)
    if not np.any(islands):
        return gains
    keep = over_time[islands] * 10.0 ** (WARBLE_KEEP_DB / 20.0)
    gains[islands] = (keep / magnitude[islands]) ** strength
    return minimum_filter(gains, size=(frames, 3), mode="nearest")


def warble_damaged(chunks, sr):
    low_bin = int(WARBLE_LOW_HZ * FRAME / sr)
    found = active = 0
    for magnitude in chunks:
        islands, _ = _warble_islands(magnitude, WARBLE_OVER_TIME_DB)
        found += int(islands[:, low_bin:].sum())
        active += int((magnitude[:, low_bin:] > SILENT_LEVEL).sum())
    return found > WARBLE_DAMAGED_SHARE * max(active, 1)


def _smooth_frames(values, frames):
    return gaussian_filter1d(values, frames, axis=0, mode="nearest")


def _noise_gains(magnitude, floor, strength):
    if floor is None:
        return np.ones(magnitude.shape, dtype=np.float32)
    power = magnitude.astype(np.float64) ** 2
    smooth = median_filter(power, size=(NOISE_SMOOTH_FRAMES, 1), mode="nearest")
    power = np.where(power > NOISE_ONSET * smooth, power, smooth)
    noise = NOISE_OVER * floor[None, :] ** 2
    wiener = np.clip(1.0 - noise / np.maximum(power, POWER_FLOOR), 0.0, 1.0)
    least = 10.0 ** (-NOISE_MAX_CUT_DB * strength / 20.0)
    return np.maximum(np.sqrt(wiener), least).astype(np.float32)


def _band_power(magnitude, freqs, low, high):
    band = (freqs >= low) & (freqs < high)
    return np.sum(magnitude[:, band] ** 2, axis=1) + POWER_FLOOR


def _harsh_excess_db(magnitude, freqs, usual_db):
    if usual_db is None:
        return np.zeros(magnitude.shape[0])
    presence = _band_power(magnitude, freqs, HARSH_LOW_HZ, HARSH_HIGH_HZ)
    body = _band_power(magnitude, freqs, BODY_LOW_HZ, HARSH_LOW_HZ)
    ratio_db = 10.0 * np.log10(presence / body)
    ratio_db[presence + body < SILENT_LEVEL] = usual_db
    ratio_db = _smooth_frames(ratio_db, HARSH_SMOOTH_FRAMES)
    return np.maximum(ratio_db - usual_db - HARSH_MARGIN_DB, 0.0)


def _harsh_shape(freqs):
    octaves = np.log2(np.maximum(freqs, 1.0) / HARSH_LOW_HZ)
    rise = np.clip(octaves / HARSH_EDGE_OCTAVES + 1.0, 0.0, 1.0)
    above = np.log2(np.maximum(freqs, 1.0) / HARSH_HIGH_HZ)
    fall = np.clip(1.0 - above / HARSH_EDGE_OCTAVES, 0.0, 1.0)
    return rise * fall


def _harsh_gains(magnitude, freqs, usual_db, strength):
    excess = _harsh_excess_db(magnitude, freqs, usual_db)
    cut = np.minimum(excess * HARSH_RATIO, HARSH_MAX_CUT_DB) * strength
    if not np.any(cut > 0.0):
        return np.ones(magnitude.shape, dtype=np.float32)
    cut_db = cut[:, None] * _harsh_shape(freqs)[None, :]
    return (10.0 ** (-cut_db / 20.0)).astype(np.float32)


def _frames(channel):
    padded = np.pad(np.asarray(channel, dtype=np.float64), FRAME)
    count = 1 + (len(padded) - FRAME) // HOP
    view = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP]
    return view, count


def _spectra(view, window):
    return np.fft.rfft(view * window, axis=1).astype(np.complex64)


def _apply_gains(channel, gains_for, progress=None):
    window = signal.windows.hann(FRAME, sym=False)
    view, frames = _frames(channel)
    out = np.zeros(len(channel) + 3 * FRAME)
    for first in range(0, frames, BLOCK_FRAMES):
        if progress is not None:
            progress(first / frames)
        last = min(frames, first + BLOCK_FRAMES)
        lo = max(0, first - CONTEXT_FRAMES)
        hi = min(frames, last + CONTEXT_FRAMES)
        spectra = _spectra(view[lo:hi], window)
        gains = gains_for(np.abs(spectra))
        keep = slice(first - lo, first - lo + last - first)
        healed = np.fft.irfft(spectra[keep] * gains[keep], n=FRAME, axis=1)
        healed *= window / SYNTHESIS_NORM
        for index, frame in enumerate(healed):
            start = (first + index) * HOP
            out[start : start + FRAME] += frame
    return out[FRAME : FRAME + len(channel)]


def fill_holes(channel, strength=1.0, progress: Progress | None = None):
    channel = np.asarray(channel, dtype=np.float64)
    if len(channel) < FRAME or strength <= 0.0:
        return channel
    return _apply_gains(
        channel, lambda mag: _hole_gains(mag, strength), progress
    )


def suppress_warble(channel, sr, strength=1.0):
    channel = np.asarray(channel, dtype=np.float64)
    if len(channel) < FRAME or strength <= 0.0:
        return channel
    damaged = warble_damaged(_sampled_chunks(channel), sr)
    low_bin = int(WARBLE_LOW_HZ * FRAME / sr)
    return _apply_gains(
        channel, lambda mag: _warble_gains(mag, strength, damaged, low_bin)
    )


def _sampled_chunks(mono):
    window = signal.windows.hann(FRAME, sym=False)
    view, frames = _frames(mono)
    return [
        np.abs(_spectra(view[start : start + SAMPLE_CHUNK], window))
        for start in range(0, frames, SAMPLE_CHUNK * SAMPLE_EVERY)
    ]


def _stack(chunks):
    if not chunks:
        return np.zeros((0, FRAME // 2 + 1), dtype=np.float32)
    return np.concatenate(chunks)


def _sampled_magnitude(mono):
    return _stack(_sampled_chunks(mono))


def _active_frames(magnitude):
    power = np.sum(magnitude**2, axis=1)
    if not len(power) or power.max() <= POWER_FLOOR:
        return magnitude[:0]
    loud = np.percentile(power, 95.0)
    return magnitude[power > loud * 10.0 ** (-NOISE_ACTIVE_DB / 10.0)]


def noise_floor(magnitude, sr):
    active = _active_frames(magnitude)
    freqs = np.fft.rfftfreq(FRAME, 1.0 / sr)
    upper = freqs >= NOISE_LOW_HZ
    if len(active) < NOISE_SEGMENTS * 8 or not np.any(upper):
        return None
    loudness = 10.0 * np.log10(np.sum(active**2, axis=1) + POWER_FLOOR)
    if np.ptp(np.percentile(loudness, [10.0, 90.0])) < NOISE_MUSIC_SWING_DB:
        return None
    floors = np.stack(
        [
            np.percentile(part, NOISE_PERCENTILE, axis=0)
            for part in np.array_split(active, NOISE_SEGMENTS)
        ]
    )
    floors = median_filter(floors, size=(1, NOISE_BINS), mode="nearest")
    middles = np.median(active, axis=0)
    floors_db = _db(floors)
    spread = floors_db.max(axis=0) - floors_db.min(axis=0)
    floor = np.median(floors, axis=0)
    steady = (
        upper
        & (spread < NOISE_STEADY_DB)
        & (floor > SILENT_LEVEL)
        & (_db(middles / np.maximum(floor, SILENT_LEVEL)) > NOISE_RANDOM_DB)
    )
    if steady[upper].mean() < NOISE_MIN_STEADY_SHARE:
        return None
    known = np.flatnonzero(steady)
    filled = np.interp(np.arange(len(floor)), known, floor[known])
    return np.where(upper, filled * NOISE_RMS_PER_FLOOR, 0.0)


def usual_harshness_db(magnitude, sr):
    active = _active_frames(magnitude)
    if len(active) < 8:
        return None
    freqs = np.fft.rfftfreq(FRAME, 1.0 / sr)
    ratio = 10.0 * np.log10(
        _band_power(active, freqs, HARSH_LOW_HZ, HARSH_HIGH_HZ)
        / _band_power(active, freqs, BODY_LOW_HZ, HARSH_LOW_HZ)
    )
    return float(np.percentile(ratio, HARSH_USUAL_PERCENTILE))


def reduce_noise(channel, sr, strength=1.0):
    channel = np.asarray(channel, dtype=np.float64)
    if len(channel) < FRAME or strength <= 0.0:
        return channel
    floor = noise_floor(_sampled_magnitude(channel), sr)
    if floor is None:
        return channel
    return _apply_gains(channel, lambda mag: _noise_gains(mag, floor, strength))


def tame_harshness(channel, sr, strength=1.0):
    channel = np.asarray(channel, dtype=np.float64)
    if len(channel) < FRAME or strength <= 0.0:
        return channel
    usual = usual_harshness_db(_sampled_magnitude(channel), sr)
    freqs = np.fft.rfftfreq(FRAME, 1.0 / sr)
    return _apply_gains(
        channel, lambda mag: _harsh_gains(mag, freqs, usual, strength)
    )


def _ar_coefficients(block, order):
    block = block * signal.windows.hann(len(block))
    spectrum = np.fft.rfft(block, 2 * max(len(block), order + 1))
    corr = np.fft.irfft(np.abs(spectrum) ** 2)[: order + 1]
    if corr[0] <= POWER_FLOOR:
        return None
    corr[0] *= 1.0 + 1e-6
    try:
        a = linalg.solve_toeplitz(corr[:order], -corr[1 : order + 1])
    except linalg.LinAlgError:
        return None
    return np.concatenate(([1.0], a))


def _residual(channel, order):
    residual = np.zeros_like(channel)
    coefficients = []
    for start in range(0, len(channel), CLICK_BLOCK):
        lo = max(0, start - order)
        block = channel[lo : start + CLICK_BLOCK]
        a = _ar_coefficients(channel[start : start + CLICK_BLOCK], order)
        coefficients.append(a)
        if a is None:
            continue
        e = signal.lfilter(a, [1.0], block)[start - lo :]
        residual[start : start + len(e)] = e
    return residual, coefficients


def _click_spans(residual, sr):
    count = len(residual) // CLICK_SIGMA_BLOCK
    if count < 3:
        return []
    blocks = np.abs(residual[: count * CLICK_SIGMA_BLOCK])
    sigma = np.median(blocks.reshape(count, -1), axis=1) / 0.6745
    sigma = np.maximum.reduce([sigma, np.roll(sigma, 1), np.roll(sigma, -1)])
    sigma = np.repeat(sigma, CLICK_SIGMA_BLOCK)
    sigma = np.concatenate(
        (sigma, np.full(len(residual) - len(sigma), sigma[-1]))
    )
    hits = np.flatnonzero(
        np.abs(residual) > CLICK_THRESHOLD * sigma + SILENT_LEVEL
    )
    if not len(hits):
        return []
    breaks = np.flatnonzero(np.diff(hits) > CLICK_MERGE)
    starts = np.concatenate(([hits[0]], hits[breaks + 1]))
    ends = np.concatenate((hits[breaks], [hits[-1]])) + 1
    longest = max(int(CLICK_MAX_SECONDS * sr), 1)
    calm = np.abs(residual)
    calm[hits] = np.nan
    spans = []
    for start, end in zip(starts, ends, strict=True):
        if end - start > longest:
            continue
        before = calm[
            max(0, start - CLICK_AROUND) : max(0, start - CLICK_GUARD)
        ]
        after = calm[end + CLICK_GUARD : end + CLICK_AROUND]
        if np.sum(~np.isnan(before)) < CLICK_GUARD:
            continue
        if np.sum(~np.isnan(after)) < CLICK_GUARD:
            continue
        pre = np.sqrt(np.nanmean(before**2)) + SILENT_LEVEL
        post = np.sqrt(np.nanmean(after**2)) + SILENT_LEVEL
        if post > CLICK_STEADY_RATIO * pre or pre > CLICK_STEADY_RATIO * post:
            continue
        spans.append((max(0, start - CLICK_PAD), end + CLICK_PAD))
    return spans


def _interpolate(channel, start, end, a):
    order = len(a) - 1
    lo = start - order
    hi = end + order
    if lo < 0 or hi > len(channel):
        return
    segment = channel[lo:hi].copy()
    rows = len(segment) - order
    matrix = np.zeros((rows, len(segment)))
    for row in range(rows):
        matrix[row, row : row + order + 1] = a[::-1]
    unknown = np.arange(start - lo, end - lo)
    known = np.setdiff1d(np.arange(len(segment)), unknown)
    a_u = matrix[:, unknown]
    a_k = matrix[:, known]
    try:
        guess = linalg.lstsq(a_u, -a_k @ segment[known])[0]
    except linalg.LinAlgError:
        return
    channel[start:end] = guess


def find_clicks(channel, sr):
    channel = np.asarray(channel, dtype=np.float64)
    if len(channel) < CLICK_BLOCK:
        return [], []
    residual, coefficients = _residual(channel, CLICK_ORDER)
    spans = _click_spans(residual, sr)
    if len(spans) > CLICK_MAX_PER_SECOND * len(channel) / sr:
        return [], coefficients
    return spans, coefficients


def remove_clicks(channel, sr, strength=1.0):
    channel = np.array(channel, dtype=np.float64)
    if strength <= 0.0:
        return channel, 0
    spans, coefficients = find_clicks(channel, sr)
    original = channel.copy()
    for start, end in spans:
        a = coefficients[min(start // CLICK_BLOCK, len(coefficients) - 1)]
        if a is not None:
            _interpolate(channel, start, end, a)
    if strength < 1.0:
        channel = original + strength * (channel - original)
    return channel, len(spans)


def _block_power(band):
    count = max(len(band) // PHASE_BLOCK, 1)
    power = (
        np.square(band[: count * PHASE_BLOCK]).reshape(count, -1).mean(axis=1)
    )
    return power, (np.arange(count) + 0.5) * PHASE_BLOCK


def _side_gains(side_band, mid_band, sr):
    side_power, centres = _block_power(side_band)
    mid_power, _ = _block_power(mid_band)
    sigma = PHASE_WINDOW_SECONDS * sr / PHASE_BLOCK / 2.0
    side_power = gaussian_filter1d(side_power, sigma, mode="nearest")
    mid_power = gaussian_filter1d(mid_power, sigma, mode="nearest")
    ratio = np.sqrt(side_power / np.maximum(mid_power, POWER_FLOOR))
    usual = float(np.median(ratio))
    limit = MAX_SIDE_TO_MID
    if usual <= MAX_SIDE_TO_MID:
        limit = max(MAX_SIDE_TO_MID, usual * PHASE_BURST_RATIO)
    gain = np.clip(limit / np.maximum(ratio, POWER_FLOOR), MIN_SIDE_GAIN, 1.0)
    return np.interp(np.arange(len(side_band)), centres, gain)


def repair_phasey_bands(audio, sr):
    if audio.shape[0] != 2 or audio.shape[-1] < FRAME:
        return audio
    mid = (audio[0] + audio[1]) * 0.5
    side = (audio[0] - audio[1]) * 0.5
    nyquist = sr / 2.0
    edges = [edge for edge in PHASE_BAND_EDGES_HZ if edge < nyquist * 0.95]
    removed = np.zeros_like(side)
    for low, high in zip(edges, edges[1:], strict=False):
        sos = signal.butter(
            2, [low / nyquist, high / nyquist], btype="band", output="sos"
        )
        side_band = signal.sosfiltfilt(sos, side)
        if float(np.mean(side_band**2)) <= POWER_FLOOR:
            continue
        mid_band = signal.sosfiltfilt(sos, mid)
        gain = _side_gains(side_band, mid_band, sr)
        if np.all(gain >= 1.0):
            continue
        removed += (1.0 - gain) * side_band
    if not np.any(removed):
        return audio
    side = side - removed
    return np.stack([mid + side, mid - side])


@dataclass
class HealPlan:
    warble_damaged: bool
    noise_floor: np.ndarray | None
    usual_harshness_db: float | None
    low_bin: int
    freqs: np.ndarray


def plan_healing(audio, sr):
    chunks = _sampled_chunks(np.atleast_2d(audio).mean(axis=0))
    magnitude = _stack(chunks)
    return HealPlan(
        warble_damaged=warble_damaged(chunks, sr),
        noise_floor=noise_floor(magnitude, sr),
        usual_harshness_db=usual_harshness_db(magnitude, sr),
        low_bin=int(WARBLE_LOW_HZ * FRAME / sr),
        freqs=np.fft.rfftfreq(FRAME, 1.0 / sr),
    )


def _combined_gains(magnitude, plan, strength):
    gains = _hole_gains(magnitude, strength)
    gains *= _warble_gains(
        magnitude, strength, plan.warble_damaged, plan.low_bin
    )
    gains *= _noise_gains(magnitude, plan.noise_floor, strength)
    gains *= _harsh_gains(
        magnitude, plan.freqs, plan.usual_harshness_db, strength
    )
    return gains


def heal(
    audio,
    sr,
    strength=1.0,
    progress: Progress | None = None,
    findings: dict | None = None,
):
    audio = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    if strength <= 0.0 or audio.shape[-1] < FRAME:
        return audio
    channels = audio.shape[0]
    healed = np.empty_like(audio)
    clicks = 0
    for index, row in enumerate(audio):
        healed[index], found = remove_clicks(row, sr, strength)
        clicks += found
    if progress is not None:
        progress(0.1)
    plan = plan_healing(healed, sr)
    for index, row in enumerate(healed):

        def report(share, index=index):
            if progress is not None:
                progress(0.1 + 0.7 * (index + share) / channels)

        healed[index] = _apply_gains(
            row, lambda mag: _combined_gains(mag, plan, strength), report
        )
    healed = repair_phasey_bands(healed, sr)
    if progress is not None:
        progress(0.9)
    if findings is not None:
        findings.update(
            clicks=clicks,
            warble=plan.warble_damaged,
            noise=plan.noise_floor is not None,
        )
    return fill_dips(healed, sr, strength)
