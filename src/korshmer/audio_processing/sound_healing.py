from collections.abc import Callable

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

FRAME = 2048
HOP = 512
BLOCK_FRAMES = 2048
NEIGHBOUR_FRAMES = 3
HOLE_DEPTH_DB = 5.0
FILL_BELOW_DB = 1.5
MAX_FILL_DB = 12.0
ACTIVE_RANGE_DB = 60.0
STEADY_FRAME_DB = 3.0
SILENT_LEVEL = 1e-7
SYNTHESIS_NORM = 1.5

DIP_LOW_HZ = 100.0
DIP_HIGH_HZ = 10000.0
DIP_FINE_OCTAVES = 1.0 / 6.0
DIP_WIDE_OCTAVES = 3.0
DIP_IGNORE_DB = 0.5
MAX_DIP_FILL_DB = 6.0
DIP_TAPS = 4097
SPECTRUM_SEGMENT = 8192
GRID_POINTS_PER_OCTAVE = 48

PHASE_BAND_EDGES_HZ = (150.0, 300.0, 600.0, 1200.0, 2400.0, 4800.0, 9600.0)
MAX_SIDE_TO_MID = 0.8
MIN_SIDE_GAIN = 0.35
POWER_FLOOR = 1e-20

Progress = Callable[[float], None]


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
    fine = _octave_smooth(level_db, freqs, DIP_FINE_OCTAVES)
    wide = _octave_smooth(level_db, freqs, DIP_WIDE_OCTAVES)
    fill = np.clip(wide - fine - DIP_IGNORE_DB, 0.0, MAX_DIP_FILL_DB)
    fill[(freqs < DIP_LOW_HZ) | (freqs > DIP_HIGH_HZ)] = 0.0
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


def fill_holes(channel, strength=1.0, progress: Progress | None = None):
    channel = np.asarray(channel, dtype=np.float64)
    if len(channel) < FRAME or strength <= 0.0:
        return channel
    window = signal.windows.hann(FRAME, sym=False)
    padded = np.pad(channel, FRAME)
    frames = 1 + (len(padded) - FRAME) // HOP
    out = np.zeros(len(padded) + FRAME)
    view = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP]
    for first in range(0, frames, BLOCK_FRAMES):
        if progress is not None:
            progress(first / frames)
        last = min(frames, first + BLOCK_FRAMES)
        lo = max(0, first - NEIGHBOUR_FRAMES)
        hi = min(frames, last + NEIGHBOUR_FRAMES)
        spectra = np.fft.rfft(view[lo:hi] * window, axis=1).astype(np.complex64)
        gains = _hole_gains(np.abs(spectra), strength)
        keep = slice(first - lo, first - lo + last - first)
        healed = np.fft.irfft(spectra[keep] * gains[keep], n=FRAME, axis=1)
        healed *= window / SYNTHESIS_NORM
        for index, frame in enumerate(healed):
            start = (first + index) * HOP
            out[start : start + FRAME] += frame
    return out[FRAME : FRAME + len(channel)]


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
        side_power = float(np.mean(side_band**2))
        mid_power = float(np.mean(signal.sosfiltfilt(sos, mid) ** 2))
        if side_power <= POWER_FLOOR:
            continue
        ratio = np.sqrt(side_power / max(mid_power, POWER_FLOOR))
        if ratio <= MAX_SIDE_TO_MID:
            continue
        gain = max(MAX_SIDE_TO_MID / ratio, MIN_SIDE_GAIN)
        removed += (1.0 - gain) * side_band
    if not np.any(removed):
        return audio
    side = side - removed
    return np.stack([mid + side, mid - side])


def heal(audio, sr, strength=1.0, progress: Progress | None = None):
    audio = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    if strength <= 0.0 or audio.shape[-1] < FRAME:
        return audio
    channels = audio.shape[0]
    healed = np.empty_like(audio)
    for index, row in enumerate(audio):

        def report(share, index=index):
            if progress is not None:
                progress(0.8 * (index + share) / channels)

        healed[index] = fill_holes(row, strength, report)
    healed = repair_phasey_bands(healed, sr)
    if progress is not None:
        progress(0.9)
    return fill_dips(healed, sr, strength)
