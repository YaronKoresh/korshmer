import numpy as np
import pytest

from korshmer.audio_processing import mashup, mashup_voice

RATE = mashup.SAMPLE_RATE


def _sound(seconds, level, hz=800.0):
    t = np.arange(int(seconds * RATE)) / RATE
    wave = level * np.sin(2 * np.pi * hz * t)
    return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)


def _db(audio, first, last):
    return 20 * np.log10(
        mashup._rms(audio[int(first * RATE) : int(last * RATE)]) + 1e-12
    )


def _over(voice, music, first, last):
    return _db(voice, first, last) - _db(music, first, last)


def test_the_voice_stays_in_one_narrow_range_over_the_music():
    voice = np.concatenate(
        [_sound(6, 0.4), np.zeros((RATE, 2)), _sound(5, 0.1)]
    ).astype(np.float32)
    music = np.concatenate([_sound(6, 0.1, 900.0), _sound(6, 0.2, 900.0)])

    out = mashup_voice.balanced(voice, music)

    low, high = mashup_voice.VOICE_OVER_DB
    assert low > 0.0
    for first, last in ((1, 5), (8.5, 11)):
        assert low - 0.3 <= _over(out, music, first, last) <= high + 0.3
    assert not np.any(out[int(6.1 * RATE) : int(6.9 * RATE)])


def test_silence_stays_silence():
    silent = np.zeros((RATE, 2), dtype=np.float32)
    music = _sound(1, 0.2)

    assert mashup_voice.held(silent) is silent
    assert mashup_voice.balanced(silent, music) is silent
    assert mashup_voice.under_voice(music, silent) is music


def test_what_leaks_between_the_words_goes_back_to_the_music():
    vocal = _sound(6, 0.3)
    vocal[2 * RATE : 4 * RATE] *= 0.002
    music = _sound(6, 0.1, 200.0)
    track = mashup.Track(
        "a", mashup.Song(120.0), np.hstack([vocal, music]), True, True
    )
    whole = mashup.vocal_of(track) + mashup.music_of(track)

    mashup_voice.rests_to_music(track)

    after = mashup.vocal_of(track) + mashup.music_of(track)
    assert np.allclose(after, whole, atol=1e-6)
    left = mashup.vocal_of(track)
    assert not np.any(left[int(2.5 * RATE) : int(3.5 * RATE)])
    assert np.allclose(left[RATE : 3 * RATE // 2], vocal[RATE : 3 * RATE // 2])


def test_loud_music_goes_down_until_the_voice_is_over_it():
    voice = _sound(8, 0.1)
    music = _sound(8, 0.1, 1200.0)

    out = mashup_voice.under_voice(music, voice)

    over = _db(voice, 2, 6) - _db(out, 2, 6)
    assert over == pytest.approx(mashup_voice.VOICE_OVER_MUSIC_DB, abs=1.0)


def test_music_already_under_the_voice_is_left_alone():
    music = _sound(8, 0.02, 1200.0)

    out = mashup_voice.under_voice(music, _sound(8, 0.2))

    assert np.allclose(out, music, atol=1e-6)
