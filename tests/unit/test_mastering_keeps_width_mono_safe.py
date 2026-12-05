import numpy as np
import pytest

from korshmer.audio_processing.smart_mastering import (
    SmartMastering,
    SmartMasteringConfig,
)

SR = 44100


def _mix(side_gain, seed=0):
    rng = np.random.default_rng(seed)
    mid = rng.standard_normal(SR) * 0.2
    side = rng.standard_normal(SR) * 0.2 * side_gain
    return np.stack([mid + side, mid - side])


def _side_ratio(y):
    mid = (y[0] + y[1]) / 2
    side = (y[0] - y[1]) / 2
    return float(np.mean(side**2) / np.mean(mid**2))


def _mid(y):
    return (y[0] + y[1]) / 2


def test_a_normal_mix_gets_the_configured_widening():
    m = SmartMastering()
    mix = _mix(0.3)
    out = m._stereo_widen(mix)
    assert _side_ratio(out) > 1.2 * _side_ratio(mix)
    assert np.allclose(_mid(out), _mid(mix))


def test_a_mix_near_the_limit_is_widened_only_up_to_it():
    m = SmartMastering()
    mix = _mix(0.68)
    assert _side_ratio(mix) < 0.5
    out = m._stereo_widen(mix)
    assert _side_ratio(mix) < _side_ratio(out) <= 0.5 + 0.02


def test_an_over_wide_mix_is_narrowed_toward_mono_safety():
    m = SmartMastering()
    mix = _mix(1.0)
    out = m._stereo_widen(mix)
    assert _side_ratio(out) < _side_ratio(mix)
    assert _side_ratio(out) <= 0.5 + 0.02
    assert np.allclose(_mid(out), _mid(mix))


def test_a_mostly_out_of_phase_mix_is_narrowed_as_far_as_allowed():
    m = SmartMastering()
    mix = _mix(4.0)
    out = m._stereo_widen(mix)
    narrowest = m._stereo_widen(mix, width=m.min_stereo_width)
    assert _side_ratio(out) < _side_ratio(mix)
    assert _side_ratio(out) == pytest.approx(_side_ratio(narrowest), rel=0.01)


def test_mono_safety_can_be_switched_off_and_explicit_width_is_kept():
    free = SmartMastering(SmartMasteringConfig(max_side_ratio=None))
    mix = _mix(1.0)
    assert _side_ratio(free._stereo_widen(mix)) > _side_ratio(mix)
    m = SmartMastering()
    assert _side_ratio(m._stereo_widen(mix, width=2.0)) > _side_ratio(mix)


def test_a_mono_mix_stays_mono():
    m = SmartMastering()
    mono = _mix(0.0)
    out = m._stereo_widen(mono)
    assert np.allclose(out[0], out[1])
