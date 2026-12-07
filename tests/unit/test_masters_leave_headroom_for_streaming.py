import numpy as np
from scipy.signal import resample_poly

from korshmer.audio_processing.smart_mastering import (
    TRUE_PEAK_GUARD_DB,
    LimiterParams,
    SmartMastering,
    SmartMasteringConfig,
)
from korshmer.constants import EXPORT_TRUE_PEAK_CEILING_DB

RATE = 44100
TOLERANCE_DB = 0.05


def _loud_song(seconds=6):
    time = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(11)
    kick = np.sin(2 * np.pi * 55 * time) * np.exp(-np.mod(time, 0.5) * 10)
    hats = rng.normal(0, 0.3, time.shape) * (np.mod(time, 0.125) < 0.02)
    chord = 0.3 * sum(
        np.sin(2 * np.pi * pitch * time + index)
        for index, pitch in enumerate((196.0, 246.94, 293.66, 5274.0))
    )
    left = kick + hats + chord
    right = kick + np.roll(hats, 220) + 0.8 * chord
    return np.stack([left, right]) * 0.5


def _true_peak_db(audio):
    finer = resample_poly(audio, 4, 1, axis=-1)
    return 20 * np.log10(np.abs(finer).max())


def test_the_default_ceiling_matches_the_export_ceiling():
    assert LimiterParams().ceil_db == EXPORT_TRUE_PEAK_CEILING_DB
    assert SmartMasteringConfig().limiter.ceil_db == EXPORT_TRUE_PEAK_CEILING_DB


def test_a_default_master_peaks_at_least_one_db_under_full_scale():
    out, _ = SmartMastering().process(_loud_song(), sr=RATE)

    peak = _true_peak_db(out)
    assert peak <= -1.0 - TRUE_PEAK_GUARD_DB + TOLERANCE_DB
    assert peak >= -1.0 - TRUE_PEAK_GUARD_DB - 1.0
