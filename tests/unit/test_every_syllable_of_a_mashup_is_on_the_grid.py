import numpy as np
import pytest

from korshmer.audio_processing import mashup, mashup_grid

RATE = mashup.SAMPLE_RATE


def _syllables(places, seconds, seed=0, length=0.16):
    rng = np.random.default_rng(seed)
    out = np.zeros((int(seconds * RATE), 2), dtype=np.float32)
    t = np.arange(int(length * RATE)) / RATE
    shape = np.minimum(1, t / 0.004) * np.minimum(1, (length - t) / 0.03)
    for place in places:
        hz = rng.uniform(160, 420)
        tone = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 6))
        at = int(place * RATE)
        size = min(len(t), len(out) - at)
        out[at : at + size] += (0.2 * tone * shape)[:size, None].astype(
            np.float32
        )
    return out


def _starts(audio):
    loud = np.abs(audio).max(axis=1)
    size = int(0.005 * RATE)
    count = len(loud) // size
    frames = loud[: count * size].reshape(count, size).max(axis=1)
    on = frames > 0.05
    rises = np.flatnonzero(on[4:] & ~on[3:-1] & ~on[2:-2] & ~on[1:-3]) + 4
    return rises * size / RATE


def _far(times, beat_s, slots):
    marks = np.r_[slots, 1.0]
    places = (np.asarray(times) / beat_s) % 1.0
    return np.min(np.abs(places[:, None] - marks), axis=1) * beat_s


@pytest.mark.parametrize("bpm", [84.0, 100.0, 128.0, 141.0])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_free_voice_lands_on_the_grid(bpm, seed):
    rng = np.random.default_rng(seed)
    beat_s = 60.0 / bpm
    places = np.cumsum(rng.uniform(0.27, 0.6, 40)) + 0.3
    voice = _syllables(places, places[-1] + 1.0, seed)

    out = mashup_grid.seated(voice, beat_s * RATE)

    starts = _starts(out)
    far = _far(starts, beat_s, mashup_grid.STRAIGHT_SLOTS)
    assert len(out) == len(voice)
    assert len(starts) >= 38
    assert np.max(far) < 0.03
    assert np.median(far) < 0.012


def test_a_free_voice_follows_swung_music():
    beat_s = 0.6
    slots = mashup_grid.slots_for(0.67)
    places = np.cumsum(np.random.default_rng(4).uniform(0.3, 0.7, 30)) + 0.3
    voice = _syllables(places, places[-1] + 1.0)

    out = mashup_grid.seated(
        voice, beat_s * RATE, mashup_grid.everywhere(slots)
    )

    assert np.max(_far(_starts(out), beat_s, slots)) < 0.03


def test_a_voice_already_on_the_grid_does_not_move():
    beat_s = 0.5
    places = np.arange(1, 40) * beat_s
    voice = _syllables(places, 21.0)

    out = mashup_grid.seated(voice, beat_s * RATE)

    assert np.max(np.abs(_starts(out) - places)) <= 0.011


def test_moving_a_voice_keeps_its_pitch_and_level():
    t = np.arange(8 * RATE) / RATE
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    voice = np.repeat(tone[:, None], 2, axis=1).astype(np.float32)
    sources = np.array([1.0, 3.0, 5.0]) * RATE
    targets = np.array([1.1, 2.9, 5.15]) * RATE

    out = mashup_grid._warped(voice, sources, targets)

    middle = out[RATE // 2 : -RATE // 2, 0]
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
    hz = np.argmax(spectrum) * RATE / len(middle)
    assert hz == pytest.approx(220, abs=1.0)
    assert mashup._rms(middle) == pytest.approx(0.3 / np.sqrt(2), rel=0.05)
    assert np.max(np.abs(np.diff(middle))) < 0.02


def test_silence_and_very_short_pieces_are_left_alone():
    for length in (0, 100, RATE):
        silent = np.zeros((length, 2), dtype=np.float32)
        assert mashup_grid.seated(silent, 20000.0) is silent


def test_music_that_drifts_late_is_put_back_on_its_beat():
    beats = np.arange(1, 65) * 0.5
    music = _syllables(beats + 0.025, 33.0, length=0.1)

    found = mashup_grid.in_phase(beats, music)

    assert np.median(found - beats) == pytest.approx(0.025, abs=0.008)
