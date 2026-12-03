import numpy as np
import pytest

from korshmer.audio_processing.metering import (
    SILENCE_LUFS,
    Analyzer,
    AudioMetering,
)

SR = 44100


def _tone(seconds, amplitude=0.5, freq=1000.0):
    t = np.arange(int(seconds * SR)) / SR
    return amplitude * np.sin(2 * np.pi * freq * t)


def test_integrated_loudness_agrees_with_pyloudnorm():
    pyln = pytest.importorskip("pyloudnorm")
    audio = np.vstack([_tone(5.0, 0.3), _tone(5.0, 0.2, 440.0)])
    expected = pyln.Meter(SR).integrated_loudness(audio.T)
    assert AudioMetering(SR).integrated_loudness(audio) == pytest.approx(
        expected, abs=0.5
    )


def test_silence_reads_as_the_silence_floor():
    assert AudioMetering(SR).integrated_loudness(np.zeros(SR)) == SILENCE_LUFS


def test_a_steady_tone_has_almost_no_loudness_range():
    assert AudioMetering(SR).loudness_range(_tone(12.0)) < 1.0


def test_a_quiet_half_widens_the_loudness_range():
    audio = np.concatenate([_tone(10.0, 0.5), _tone(10.0, 0.05)])
    assert 15.0 < AudioMetering(SR).loudness_range(audio) < 21.0


def test_loudness_range_of_a_short_clip_is_zero():
    assert AudioMetering(SR).loudness_range(_tone(1.0)) == 0.0


def test_short_term_peak_follows_the_loud_part():
    audio = np.concatenate([_tone(6.0, 0.05), _tone(6.0, 0.5)])
    meter = AudioMetering(SR)
    loud = meter.integrated_loudness(_tone(6.0, 0.5))
    assert meter.max_short_term_loudness(audio) == pytest.approx(loud, abs=0.5)


def test_peak_to_loudness_grows_with_headroom():
    meter = AudioMetering(SR)
    tone = _tone(4.0, 0.5)
    spiky = tone.copy()
    spiky[::SR] = 1.0
    assert meter.peak_to_loudness(spiky) > meter.peak_to_loudness(tone)


def test_clipped_samples_and_dc_offset_are_counted():
    meter = AudioMetering(SR)
    audio = np.clip(_tone(1.0, 2.0), -1.0, 1.0)
    assert 0.5 < meter.clipped_ratio(audio) < 1.0
    assert meter.clipped_ratio(_tone(1.0)) == 0.0
    shifted = np.vstack([_tone(1.0) + 0.1, _tone(1.0)])
    assert meter.dc_offset(shifted) == pytest.approx(0.1, abs=1e-3)


def test_stereo_width_and_mono_loss():
    meter = AudioMetering(SR)
    tone = _tone(1.0)
    same = np.vstack([tone, tone])
    opposite = np.vstack([tone, -tone])
    assert meter.side_to_mid(same) < -60.0
    assert meter.side_to_mid(opposite) > 60.0
    assert meter.mono_loss(same) == pytest.approx(0.0, abs=1e-6)
    assert meter.mono_loss(opposite) < -60.0
    assert meter.mono_loss(tone) == 0.0


def test_spectral_tilt_tells_bright_from_dark():
    rng = np.random.default_rng(0)
    white = rng.standard_normal(SR * 2) * 0.1
    dark = np.cumsum(white)
    dark = dark / np.max(np.abs(dark)) * 0.5
    meter = AudioMetering(SR)
    assert abs(meter.spectral_tilt(white)) < 1.5
    assert meter.spectral_tilt(dark) < -4.0


def test_the_analysis_lists_every_new_metric():
    rng = np.random.default_rng(1)
    audio = rng.standard_normal((2, 2000)) * 0.1
    analysis = Analyzer(SR).analyze_audio(audio)
    for key in (
        "integrated_lufs",
        "loudness_range_lu",
        "max_short_term_lufs",
        "peak_to_loudness_db",
        "clipped_ratio",
        "dc_offset",
        "spectral_tilt_db_per_octave",
        "side_to_mid_db",
        "mono_loss_db",
    ):
        assert np.isfinite(analysis[key]), key
