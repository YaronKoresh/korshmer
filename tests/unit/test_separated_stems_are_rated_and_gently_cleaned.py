import numpy as np
import pytest
import soundfile as sf

from korshmer.audio_processing import clip_stems, stem_quality

RATE = 44100
SECONDS = 8


def _time():
    return np.arange(RATE * SECONDS) / RATE


def _phrases():
    """A voice that sings for a second and rests for a second."""
    t = _time()
    singing = (np.sin(2 * np.pi * 0.5 * t) > 0).astype(np.float32)
    wobble = 1 + 0.01 * np.sin(2 * np.pi * 5 * t)
    return (0.4 * np.sin(2 * np.pi * 220 * t * wobble) * singing).astype(
        np.float32
    ), singing > 0


def _band():
    t = _time()
    bass = (
        0.3 * np.sin(2 * np.pi * 110 * t) * (0.6 + 0.4 * np.sin(4 * np.pi * t))
    )
    stabs = 0.2 * np.sin(2 * np.pi * 660 * t) * (np.sin(2.6 * np.pi * t) > 0)
    return (bass + stabs).astype(np.float32)


def _stereo(mono):
    return np.stack([mono, mono]).astype(np.float32)


def _hiss(level, seed=1):
    noise = np.random.default_rng(seed).standard_normal(RATE * SECONDS)
    return (level * noise).astype(np.float32)


def test_a_stem_with_silent_pauses_is_clean():
    voice, _singing = _phrases()

    found = stem_quality.rate_stem(_stereo(voice), _stereo(_band()), RATE)

    assert found.label == stem_quality.CLEAN
    assert found.score == 100
    assert found.told() == "clean (100/100)"


def test_background_noise_lowers_the_score():
    voice, _singing = _phrases()

    found = stem_quality.rate_stem(
        _stereo(voice + _hiss(0.02)), _stereo(_band()), RATE
    )

    assert found.label == stem_quality.USABLE
    assert found.noise_floor_db > stem_quality.CLEAN_FLOOR_DB
    assert found.leak < stem_quality.CLEAN_LEAK


def test_music_left_in_the_vocals_is_heard_as_a_leak():
    voice, _singing = _phrases()
    band = _band()

    found = stem_quality.rate_stem(
        _stereo(voice + 0.15 * band), _stereo(band), RATE
    )

    assert found.leak > 0.6
    assert found.label == stem_quality.ROUGH


def test_watery_chirps_are_heard_as_artifacts():
    voice, _singing = _phrases()
    t = _time()
    rng = np.random.default_rng(3)
    chirpy = voice.copy()
    for _ in range(400):
        at = int(rng.integers(0, len(t) - 600))
        chirp = np.sin(2 * np.pi * rng.uniform(500, 6000) * t[:500])
        chirpy[at : at + 500] += 0.3 * chirp * np.hanning(500)

    clean = stem_quality.rate_stem(_stereo(voice), None, RATE)
    found = stem_quality.rate_stem(_stereo(chirpy), None, RATE)

    assert clean.artifacts < stem_quality.CLEAN_LONE_SHARE
    assert found.artifacts > 3 * stem_quality.CLEAN_LONE_SHARE
    assert found.score < clean.score


def test_cleaning_turns_the_pauses_down_and_leaves_the_singing_alone():
    voice, singing = _phrases()
    noisy = _stereo(voice + _hiss(0.02))

    cleaned = stem_quality.cleaned(noisy, RATE)

    def change_db(where):
        before = np.abs(noisy[0][where]).mean()
        return 20 * np.log10(np.abs(cleaned[0][where]).mean() / before)

    assert change_db(~singing) < -9.0
    assert abs(change_db(singing)) < 0.1
    assert cleaned.shape == noisy.shape


def test_a_stem_without_pauses_is_left_as_it_is():
    band = _stereo(_band() + _hiss(0.02))

    assert np.array_equal(stem_quality.cleaned(band, RATE), band)


def test_a_short_or_silent_stem_is_rated_without_failing():
    silent = np.zeros((2, RATE), dtype=np.float32)
    short = np.zeros((2, 100), dtype=np.float32)

    assert stem_quality.rate_stem(silent, silent, RATE).score == 100
    assert stem_quality.rate_stem(short, None, RATE).score == 100
    assert stem_quality.cleaned(silent, RATE).shape == silent.shape


def test_splitting_a_clip_rates_its_parts_and_cleans_a_noisy_one(
    tmp_path, monkeypatch
):
    voice, singing = _phrases()
    left_over = voice + _hiss(0.02)
    band = _band()
    monkeypatch.setattr(
        clip_stems,
        "vocals_of",
        lambda mix, progress=None, should_stop=None: _stereo(left_over),
    )
    path = tmp_path / "song.wav"
    sf.write(str(path), _stereo(left_over + band).T, RATE, subtype="FLOAT")
    rated = {}

    parts = dict(
        clip_stems.separate_clip_file(str(path), folder=tmp_path, rated=rated)
    )

    assert set(rated) == {clip_stems.VOCALS, clip_stems.MUSIC}
    assert rated[clip_stems.VOCALS].label == stem_quality.USABLE
    vocals, _rate = sf.read(parts[clip_stems.VOCALS])
    pause = np.abs(vocals[:, 0][~singing]).mean()
    assert pause < 0.5 * np.abs(left_over[~singing]).mean()
    sung = np.abs(vocals[:, 0][singing]).mean()
    assert sung == pytest.approx(np.abs(left_over[singing]).mean(), rel=0.01)
