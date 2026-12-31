import numpy as np
import pytest

from korshmer.audio_processing import mashup, mashup_breaks as breaks

RATE = mashup.SAMPLE_RATE
BEAT = RATE // 2
BAR = 4 * BEAT


def _tone(seconds, level=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    return np.repeat((level * np.sin(2 * np.pi * 300 * t))[:, None], 2, axis=1)


def _voice(*parts):
    pieces = [
        np.zeros((int(-part * RATE), 2))
        if isinstance(part, float)
        else _tone(*part)
        for part in parts
    ]
    return np.concatenate(pieces).astype(np.float32)


def _level(audio, first, last):
    return mashup._power_db(audio[int(first * RATE) : int(last * RATE)])


def test_a_sudden_stop_gets_a_scratch_or_a_glitch_and_the_others_fade():
    phrase = (1.5, 0.3)
    voice = _voice(*[phrase, -1.5] * 4, phrase)
    made = breaks.counts()

    out = breaks.clean_stops(voice.copy(), BEAT, made)

    assert (made["scratch"], made["glitch"]) == (1, 1)
    for stop, cue in ((1.5, True), (4.5, False), (7.5, True), (10.5, False)):
        assert (_level(out, stop + 0.1, stop + 0.6) > -40) is cue
        if not cue:
            fall = [_level(out, stop - x, stop - x + 0.05) for x in (0.35, 0.1)]
            assert fall[0] - fall[1] > 6
    assert not np.any(out[int(2.9 * RATE) : int(2.92 * RATE)])


def test_mumbled_bits_are_replaced_by_an_effect():
    bits = [(0.12, 0.03), -0.15] * 4
    voice = _voice((3.0, 0.3), -0.5, *bits, -0.5, (2.0, 0.3))
    made = breaks.counts()

    ((first, last),) = breaks.broken_spots(breaks._levels(voice))
    out = breaks.clean_stops(voice.copy(), BEAT, made)

    seconds = breaks.FRAME / RATE
    assert first * seconds == pytest.approx(3.5, abs=0.05)
    assert last * seconds == pytest.approx(4.43, abs=0.05)
    assert made["scratch"] + made["glitch"] == 1
    assert np.allclose(out[: int(2.9 * RATE)], voice[: int(2.9 * RATE)])


def test_fast_words_and_quiet_speech_are_not_broken():
    fast = _voice(*[(0.12, 0.3), -0.1] * 20)
    quiet = _voice((3.0, 0.3), -0.5, (0.9, 0.05), -0.2, (0.7, 0.05))

    assert breaks.broken_spots(breaks._levels(fast)) == []
    assert breaks.broken_spots(breaks._levels(quiet)) == []


def test_a_voice_that_goes_on_in_the_next_part_is_not_faded():
    voice = _voice((4.0, 0.3))

    out = breaks.clean_stops(voice.copy(), BEAT, breaks.counts())

    assert np.allclose(out, voice)


def _music(bars):
    held = 0.1 * np.random.default_rng(2).standard_normal((bars * BAR, 2))
    return held.astype(np.float32)


def test_music_with_holes_is_glitched_from_a_clean_bar():
    music = _music(6)
    for beat in (1.0, 1.5, 2.2):
        at = 3 * BAR + int(beat * BEAT)
        music[at : at + BEAT // 4] = 0.0
    before = music.copy()
    made = breaks.counts()

    out = breaks.mended_music(music, 0, BAR, BEAT, made)

    assert made["glitch"] == 1
    assert np.array_equal(out[: 3 * BAR], before[: 3 * BAR])
    assert np.array_equal(out[4 * BAR :], before[4 * BAR :])
    assert not np.array_equal(out[3 * BAR : 4 * BAR], before[3 * BAR : 4 * BAR])


def test_music_that_rests_in_every_bar_is_left_alone():
    music = _music(6)
    for bar in range(6):
        for beat in (1.0, 2.5):
            at = bar * BAR + int(beat * BEAT)
            music[at : at + BEAT // 4] = 0.0
    before = music.copy()

    out = breaks.mended_music(music, 0, BAR, BEAT, breaks.counts())

    assert np.array_equal(out, before)
