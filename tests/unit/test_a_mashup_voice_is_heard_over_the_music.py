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


def test_a_quiet_spoken_phrase_is_brought_up_to_the_singing():
    voice = np.concatenate(
        [_sound(6, 0.2), np.zeros((RATE, 2)), _sound(4, 0.05)]
    )

    out = mashup_voice.steadied(voice)

    assert _db(out, 1, 5) == pytest.approx(_db(voice, 1, 5), abs=0.5)
    lift = _db(out, 8, 10) - _db(voice, 8, 10)
    assert lift == pytest.approx(mashup_voice.MOST_LIFT_DB, abs=0.5)
    assert not np.any(out[int(6.2 * RATE) : int(6.8 * RATE)])


def test_silence_stays_silence():
    silent = np.zeros((RATE, 2), dtype=np.float32)
    music = _sound(1, 0.2)

    assert mashup_voice.steadied(silent) is silent
    assert mashup_voice.under_voice(music, silent) is music


def test_loud_music_goes_down_until_the_voice_is_over_it():
    voice = _sound(8, 0.1)
    music = _sound(8, 0.12, 1200.0)

    out = mashup_voice.under_voice(music, voice)

    over = _db(voice, 2, 6) - _db(out, 2, 6)
    assert over == pytest.approx(mashup_voice.VOICE_OVER_MUSIC_DB, abs=1.0)


def test_music_already_under_the_voice_is_left_alone():
    music = _sound(8, 0.02, 1200.0)

    out = mashup_voice.under_voice(music, _sound(8, 0.2))

    assert np.allclose(out, music, atol=1e-6)
