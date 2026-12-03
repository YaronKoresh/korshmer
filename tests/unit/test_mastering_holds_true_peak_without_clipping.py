import numpy as np
import pytest
from scipy.signal import resample_poly

from korshmer.audio_processing.smart_mastering import (
    TRUE_PEAK_GUARD_DB,
    LimiterParams,
    SmartMastering,
    SmartMasteringConfig,
)

RATE = 44100
CEILING_DB = -1.0
TOLERANCE_DB = 0.05


def _loud_song(seconds=6):
    time = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(7)
    kick = np.sin(2 * np.pi * 50 * time) * np.exp(-np.mod(time, 0.5) * 12)
    snare = rng.normal(0, 0.4, time.shape) * (np.mod(time + 0.25, 0.5) < 0.05)
    chord = 0.3 * sum(
        np.sin(2 * np.pi * pitch * time + index)
        for index, pitch in enumerate((220, 277.18, 329.63, 3520))
    )
    left = kick + snare + chord
    right = kick + np.roll(snare, 300) + 0.9 * chord
    return np.stack([left, right]) * 0.6


def _bright_square(frequency, seconds=2):
    time = np.arange(int(seconds * RATE)) / RATE
    wave = 2.0 * np.sign(np.sin(2 * np.pi * frequency * time + 0.3))
    return np.stack([wave, 0.9 * wave])


def _true_peak_db(audio):
    finer = resample_poly(audio, 4, 1, axis=-1)
    return 20 * np.log10(np.abs(finer).max())


def _mastering(**limiter):
    return SmartMastering(
        SmartMasteringConfig(
            target_lufs=-7.0,
            limiter=LimiterParams(ceil_db=CEILING_DB, **limiter),
        )
    )


@pytest.mark.parametrize("frequency", [3000.0, 9922.5])
def test_the_limiter_keeps_bright_true_peaks_under_its_ceiling(frequency):
    out = _mastering()._apply_limiter(
        _bright_square(frequency), drive_db=6.0, ceil_db=CEILING_DB
    )
    assert _true_peak_db(out) <= CEILING_DB


@pytest.mark.parametrize("limiter", [{}, {"drive_db": 18.0}])
def test_a_loud_master_keeps_its_true_peak_under_the_ceiling(limiter):
    out, _ = _mastering(**limiter).process(_loud_song(), sr=RATE)
    assert _true_peak_db(out) <= CEILING_DB - TRUE_PEAK_GUARD_DB + TOLERANCE_DB


def test_a_quiet_master_is_left_untouched_by_the_peak_hold():
    mastering = _mastering()
    quiet = 0.05 * _loud_song(seconds=1)
    held = mastering._hold_true_peak(
        quiet, CEILING_DB, mastering.limiter_defaults
    )
    assert np.array_equal(held, quiet)
