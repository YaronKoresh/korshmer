from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FRAME = 2048
HOP = FRAME // 2
SILENT_DB = -90.0
ACTIVE_PERCENTILE = 90.0
FLOOR_PERCENTILE = 10.0
CLEAN_FLOOR_DB = -55.0
NOISY_FLOOR_DB = -20.0
NOISE_COST = 40.0
LOWEST_HZ = 80.0
HIGHEST_HZ = 12000.0
BANDS = 12
TREND_S = 2.0
MIN_FRAMES = 16
CLEAN_LEAK = 0.2
LEAKY = 0.8
LEAK_COST = 35.0
LONE_UNDER_DB = 12.0
LONE_ACTIVE_DB = 40.0
LONE_NEAR_BINS = 9
CLEAN_LONE_SHARE = 0.02
ROUGH_LONE_SHARE = 0.2
ARTIFACT_COST = 25.0
CLEAN_SCORE = 75
USABLE_SCORE = 50
CLEAN, USABLE, ROUGH = "clean", "usable", "rough"
GATE_NEEDS_PAUSES_DB = -15.0
GATE_OVER_FLOOR_DB = 6.0
GATE_KNEE_DB = 6.0
GATE_DEPTH_DB = 12.0
GATE_SMOOTH_S = 0.06


@dataclass(frozen=True)
class StemQuality:
    score: int
    label: str
    noise_floor_db: float
    leak: float
    artifacts: float

    def told(self):
        return f"{self.label} ({self.score}/100)"


def _mono(part):
    mono = np.asarray(part, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=0)
    return np.nan_to_num(mono, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _power(mono):
    if mono.shape[0] < FRAME:
        return np.zeros((0, FRAME // 2 + 1), dtype=np.float32)
    frames = sliding_window_view(mono, FRAME)[::HOP]
    window = np.hanning(FRAME).astype(np.float32)
    return (np.abs(np.fft.rfft(frames * window, axis=1)) ** 2).astype(
        np.float32
    )


def _levels_db(power):
    return 10.0 * np.log10(power.sum(axis=1) + 1e-20)


def _share(value, clean, rough):
    return float(np.clip((value - clean) / (rough - clean), 0.0, 1.0))


def noise_floor_db(power):
    """How far the quiet moments sit under the loud ones."""
    levels = _levels_db(power)
    if levels.size < MIN_FRAMES or levels.max() <= SILENT_DB:
        return SILENT_DB
    active = float(np.percentile(levels, ACTIVE_PERCENTILE))
    floor = float(np.percentile(levels, FLOOR_PERCENTILE))
    return max(floor - active, SILENT_DB)


def _band_moves(power, sample_rate):
    from scipy.ndimage import uniform_filter1d

    bins = np.fft.rfftfreq(FRAME, 1.0 / sample_rate)
    edges = np.geomspace(LOWEST_HZ, HIGHEST_HZ, BANDS + 1)
    band = np.digitize(bins, edges) - 1
    members = (band[:, np.newaxis] == np.arange(BANDS)).astype(np.float32)
    levels = 10.0 * np.log10(power @ members + 1e-20)
    levels = np.maximum(levels, levels.max() - 80.0)
    trend = max(1, int(TREND_S * sample_rate / HOP))
    return levels - uniform_filter1d(levels, trend, axis=0, mode="nearest")


def leak(power, other_power, sample_rate):
    """How closely the stem's quiet moments move with the other stem:
    0 is none of it left, 1 is the other stem still playing in it."""
    frames = min(len(power), len(other_power))
    if frames < MIN_FRAMES:
        return 0.0
    power, other_power = power[:frames], other_power[:frames]
    levels = _levels_db(power)
    quiet = levels < np.percentile(levels, 50.0)
    loud_other = _levels_db(other_power)
    quiet &= loud_other > loud_other.max() - LONE_ACTIVE_DB
    if int(quiet.sum()) < MIN_FRAMES:
        return 0.0
    own = _band_moves(power, sample_rate)[quiet]
    other = _band_moves(other_power, sample_rate)[quiet]
    own = own - own.mean(axis=0)
    other = other - other.mean(axis=0)
    spread = np.sqrt(np.sum(own**2, axis=0) * np.sum(other**2, axis=0))
    heard = spread > 0
    if not heard.any():
        return 0.0
    together = np.sum(own * other, axis=0)[heard] / spread[heard]
    return float(np.clip(np.median(together), 0.0, 1.0))


def artifacts(power):
    """The share of the sound that flickers on for a single moment, the
    watery chirps a separation leaves behind."""
    if len(power) < MIN_FRAMES:
        return 0.0
    levels = _levels_db(power)
    active = levels > levels.max() - LONE_ACTIVE_DB
    ratio = 10.0 ** (LONE_UNDER_DB / 10.0)
    from scipy.ndimage import maximum_filter1d

    near = maximum_filter1d(power, LONE_NEAR_BINS, axis=1, mode="nearest")
    middle = power[1:-1]
    lone = (middle > ratio * near[:-2]) & (middle > ratio * near[2:])
    kept = active[1:-1]
    total = float(middle[kept].sum())
    if total <= 0.0:
        return 0.0
    return float((middle * lone)[kept].sum() / total)


def rate_stem(stem, other, sample_rate):
    power = _power(_mono(stem))
    floor = noise_floor_db(power)
    leaked = (
        leak(power, _power(_mono(other)), sample_rate)
        if other is not None
        else 0.0
    )
    flicker = artifacts(power)
    cost = (
        NOISE_COST * _share(floor, CLEAN_FLOOR_DB, NOISY_FLOOR_DB)
        + LEAK_COST * _share(leaked, CLEAN_LEAK, LEAKY)
        + ARTIFACT_COST * _share(flicker, CLEAN_LONE_SHARE, ROUGH_LONE_SHARE)
    )
    score = int(round(100.0 - cost))
    label = (
        CLEAN
        if score >= CLEAN_SCORE
        else USABLE
        if score >= USABLE_SCORE
        else ROUGH
    )
    return StemQuality(score, label, round(floor, 1), leaked, flicker)


def cleaned(stem, sample_rate):
    """Turns the quiet moments down a little, so noise, reverb tails and
    leftovers fade in the pauses while the sound itself keeps its tone."""
    from scipy.ndimage import uniform_filter1d

    stem = np.asarray(stem, dtype=np.float32)
    mono = np.abs(_mono(stem))
    size = max(1, int(GATE_SMOOTH_S * sample_rate))
    level = uniform_filter1d(mono, size, mode="nearest")
    heard = level[level > 0]
    if heard.size == 0:
        return stem
    active = float(np.percentile(heard, ACTIVE_PERCENTILE))
    level_db = 20.0 * np.log10(np.maximum(level, 1e-10) / max(active, 1e-10))
    floor = float(np.percentile(level_db, FLOOR_PERCENTILE))
    if floor > GATE_NEEDS_PAUSES_DB:
        return stem
    under = np.clip(
        (floor + GATE_OVER_FLOOR_DB + GATE_KNEE_DB - level_db) / GATE_KNEE_DB,
        0.0,
        1.0,
    )
    gain_db = -GATE_DEPTH_DB * uniform_filter1d(under, size, mode="nearest")
    gain = (10.0 ** (gain_db / 20.0)).astype(np.float32)
    return stem * gain if stem.ndim == 1 else stem * gain[np.newaxis, :]
