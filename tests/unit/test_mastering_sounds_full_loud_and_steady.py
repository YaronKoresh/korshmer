import numpy as np
import pyloudnorm as pyln
import pytest
from scipy.signal import butter, sosfilt, sosfiltfilt

from korshmer.audio_processing.smart_mastering import (
    MASTERING_STAGE_NAMES,
    STAGE_DYNAMICS,
    STAGE_HEAL,
    MultibandParams,
    SmartMastering,
    SmartMasteringConfig,
)

RATE = 44100
STEADY_HZ = 2003.0
TARGET_LUFS = SmartMasteringConfig().target_lufs


def _beat(time):
    phase = np.mod(time, 0.5)
    sweep = 50 + 60 * np.exp(-phase * 30)
    kick = np.sin(2 * np.pi * np.cumsum(sweep) / RATE) * np.exp(-phase * 7)
    bass = 0.35 * sum(
        np.sin(2 * np.pi * k * 55.0 * time) / k for k in range(1, 6)
    )
    return 0.9 * kick + bass * (0.6 + 0.4 * np.exp(-np.mod(time, 0.25) * 6))


def _song(seconds=10):
    time = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(3)
    snare_phase = np.mod(time + 0.5, 1.0)
    snare = rng.normal(0, 0.35, time.shape) * np.exp(-snare_phase * 18)
    hats = sosfilt(
        butter(4, 7000, "high", fs=RATE, output="sos"),
        rng.normal(0, 1, time.shape),
    ) * (0.08 * np.exp(-np.mod(time, 0.125) * 60))
    chords = 0.08 * sum(
        np.sin(2 * np.pi * pitch * time + index)
        for index, pitch in enumerate((220.0, 277.2, 329.6))
    )
    voice = 0.1 * sum(
        np.sin(2 * np.pi * k * 440.0 * time) / k for k in range(1, 8)
    )
    mix = _beat(time) + snare + hats + chords + voice
    mix = np.stack([mix, mix + 0.1 * np.roll(hats, 400)])
    return 0.5 * mix / np.abs(mix).max()


def _ducking_db(audio):
    time = np.arange(audio.shape[-1]) / RATE
    shifted = audio.mean(axis=0) * np.exp(-2j * np.pi * STEADY_HZ * time)
    smooth = butter(4, 30, fs=RATE, output="sos")
    level = np.abs(
        sosfiltfilt(smooth, shifted.real)
        + 1j * sosfiltfilt(smooth, shifted.imag)
    )
    level_db = 20 * np.log10(level[2 * RATE : -RATE])
    return np.percentile(level_db, 98) - np.percentile(level_db, 2)


def _tone_above_target_db(mastering, audio, hz):
    level, freqs = mastering._measure_spectrum(audio.mean(axis=0))
    level = mastering._smooth_target_curve(level, freqs, 1 / 3)
    above = level - mastering._build_target_spectrum(freqs)
    middle = above[(freqs >= 500) & (freqs <= 2000)].mean()
    return above[np.argmin(np.abs(freqs - hz))] - middle


@pytest.fixture(scope="module")
def mastered():
    mastering = SmartMastering()
    out, _ = mastering.process(_song(), sr=RATE)
    return mastering, out


def test_a_master_reaches_its_loudness_target(mastered):
    _mastering, out = mastered
    loudness = pyln.Meter(RATE).integrated_loudness(out.T)
    assert loudness == pytest.approx(TARGET_LUFS, abs=0.7)


def test_the_bass_is_not_thinned_below_the_presence(mastered):
    mastering, out = mastered
    bass = _tone_above_target_db(mastering, out, 90.0)
    presence = _tone_above_target_db(mastering, out, 3000.0)
    assert bass - presence >= -3.0


def _with_a_steady_tone(song):
    time = np.arange(song.shape[-1]) / RATE
    level = 0.25 * np.sqrt(np.mean(song**2))
    return song + level * np.sin(2 * np.pi * STEADY_HZ * time)


def test_a_steady_tone_breathes_less_without_band_compression():
    song = _with_a_steady_tone(_song(12))
    plain, _ = SmartMastering().process(song, sr=RATE)
    squeezed, _ = SmartMastering(
        SmartMasteringConfig(multiband=MultibandParams(intensity=1.0))
    ).process(song, sr=RATE)
    assert _ducking_db(plain) < _ducking_db(squeezed) - 1.0


def test_band_compression_is_off_unless_asked_for():
    stages = []
    SmartMastering().process(
        _song(3),
        sr=RATE,
        progress_callback=lambda _p, name: stages.append(name),
    )
    assert MASTERING_STAGE_NAMES[STAGE_DYNAMICS] not in stages


def test_healing_is_a_mastering_stage_that_can_be_turned_off():
    stages = []
    SmartMastering().process(
        _song(3),
        sr=RATE,
        progress_callback=lambda _p, name: stages.append(name),
    )
    assert MASTERING_STAGE_NAMES[STAGE_HEAL] in stages
    stages.clear()
    SmartMastering(SmartMasteringConfig(heal_strength=0.0)).process(
        _song(3),
        sr=RATE,
        progress_callback=lambda _p, name: stages.append(name),
    )
    assert MASTERING_STAGE_NAMES[STAGE_HEAL] not in stages
