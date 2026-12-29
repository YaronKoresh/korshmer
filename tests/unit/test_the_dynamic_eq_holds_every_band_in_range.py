import numpy as np
import pytest

from korshmer.audio_processing import dynamic_eq

RATE = 44100
EDGES = dynamic_eq.EDGES_HZ
SHAPE = (-9.0,) * (len(EDGES) - 1)


def _tones(levels_db, seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    middles = np.sqrt(np.multiply(EDGES[:-1], EDGES[1:]))
    mono = sum(
        10 ** (level / 20) * 0.1 * np.sin(2 * np.pi * hz * t)
        for level, hz in zip(levels_db, middles, strict=True)
    )
    return np.repeat(mono[:, None], 2, axis=1).astype(np.float32)


def _levels(audio, first, last):
    powers = dynamic_eq.band_levels(audio, RATE)
    frame = RATE / dynamic_eq.HOP
    part = powers[int(first * frame) : int(last * frame)].mean(axis=0)
    return 10 * np.log10(part + 1e-14)


def _held(audio, **options):
    return dynamic_eq.held_in_range(audio, RATE, SHAPE, **options)


def test_audio_that_is_not_changed_comes_back_whole():
    noise = np.random.default_rng(1).normal(size=(70001, 2)) * 0.1
    noise = noise.astype(np.float32)
    ones = np.ones((1, dynamic_eq.FFT // 2 + 1), dtype=np.float32)

    out = dynamic_eq.with_gains(noise, lambda _first, _count: ones)

    assert out.shape == noise.shape
    assert np.allclose(out, noise, atol=1e-5)


def test_a_band_that_sticks_out_goes_down_and_a_lost_band_comes_up():
    levels = [0.0] * 9
    levels[4], levels[6] = 14.0, -14.0
    audio = _tones(levels, 6.0)

    out = _held(audio)

    before, after = _levels(audio, 2, 4), _levels(out, 2, 4)
    assert after[4] < before[4] - 3.0
    assert after[6] > before[6] + 3.0
    assert np.ptp(after) < np.ptp(before) - 6.0


def test_it_follows_a_band_that_changes_during_the_song():
    calm = [0.0] * 9
    harsh = [0.0] * 9
    harsh[6] = 14.0
    audio = np.concatenate([_tones(calm, 6.0), _tones(harsh, 6.0)])

    out = _held(audio)

    moved = _levels(out, 8, 10)[6] - _levels(audio, 8, 10)[6]
    still = _levels(out, 2, 4)[6] - _levels(audio, 2, 4)[6]
    assert moved < still - 3.0


def test_sound_inside_the_range_is_left_alone():
    audio = _tones([0.0] * 9, 4.0)

    out = _held(audio)

    assert np.abs(_levels(out, 1, 3) - _levels(audio, 1, 3)).max() < 0.3


def test_quiet_noise_between_phrases_is_not_brought_up():
    audio = _tones([0.0] * 9, 9.0)
    hiss = np.random.default_rng(2).normal(size=(3 * RATE, 2)) * 1e-4
    audio[3 * RATE : 6 * RATE] = hiss

    out = _held(audio)

    quiet = slice(4 * RATE, 5 * RATE)
    assert np.std(out[quiet]) <= 1.1 * np.std(audio[quiet])


def test_the_lift_can_be_limited():
    levels = [0.0] * 9
    levels[6] = -14.0
    audio = _tones(levels, 6.0)

    out = _held(audio, most_up_db=3.0)

    lift = _levels(out, 2, 4)[6] - _levels(audio, 2, 4)[6]
    assert 1.0 < lift < 3.3


@pytest.mark.parametrize("length", [0, 10, 2047, 2048, 44101])
def test_silence_and_short_pieces_are_safe(length):
    silent = np.zeros((length, 2), dtype=np.float32)

    out = _held(silent)

    assert out.shape == silent.shape
    assert not np.any(out)
