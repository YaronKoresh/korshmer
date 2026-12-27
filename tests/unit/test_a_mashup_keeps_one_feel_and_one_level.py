import numpy as np
import pytest

from korshmer.audio_processing import (
    mashup,
    mashup_feel,
    mashup_grid,
    mashup_voice,
)

RATE = mashup.SAMPLE_RATE
BPM = 120.0
BEAT = 60.0 / BPM


def _clicks(places, seconds, hz=900.0):
    out = np.zeros((int(seconds * RATE), 2), dtype=np.float32)
    t = np.arange(int(0.05 * RATE)) / RATE
    tick = 0.5 * np.sin(2 * np.pi * hz * t) * np.exp(-60 * t)
    for place in places:
        at = int(place * RATE)
        size = min(len(tick), len(out) - at)
        out[at : at + size] += tick[:size, None].astype(np.float32)
    return out


def _groove(half, beats=48):
    whole = np.arange(beats) * BEAT
    places = np.sort(np.r_[whole, whole + half * BEAT])
    return _clicks(places, beats * BEAT)


def _track(name, vocal, music):
    silent = np.zeros_like(vocal if vocal is not None else music)
    audio = np.hstack(
        [silent if vocal is None else vocal, silent if music is None else music]
    )
    track = mashup.Track(
        name, mashup.Song(BPM), audio, vocal is not None, music is not None
    )
    track.beats = np.arange(48) * BEAT
    track.bpm = BPM
    return track


def _feel(audio):
    times, weights = mashup_feel.hits_of(audio)
    return mashup_feel.feel_of(times, weights, np.arange(48) * BEAT)


@pytest.mark.parametrize(("sung", "played"), [(0.67, 0.5), (0.5, 0.67)])
def test_a_singer_takes_the_feel_of_the_music(sung, played):
    singer = _track("singer", _groove(sung), None)
    player = _track("player", None, _groove(played))
    stems = mashup.Stems([singer, player], BPM)

    alone = stems.get(0, 0, 0, 0, len(singer.audio))
    together = stems.get(0, 0, 0, 0, len(singer.audio), player=1)
    together = mashup_grid.seated(
        together, stems.beat, mashup_grid.everywhere(stems.slots(1))
    )

    assert _feel(alone) == pytest.approx(sung, abs=0.02)
    assert _feel(together) == pytest.approx(played, abs=0.03)


def test_a_singer_with_the_same_feel_is_left_alone():
    singer = _track("singer", _groove(0.5), None)
    player = _track("player", None, _groove(0.5))
    stems = mashup.Stems([singer, player], BPM)

    found, _wanted = stems.halves(0, 1, singer.beats)

    assert not np.any(np.isfinite(found))


def _tone(seconds, level, hz):
    t = np.arange(int(seconds * RATE)) / RATE
    wave = level * np.sin(2 * np.pi * hz * t)
    return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)


def _db(audio, first, last):
    piece = audio[int(first * RATE) : int(last * RATE)]
    return 20 * np.log10(mashup._rms(piece) + 1e-12)


def test_the_level_holds_when_the_voice_stops():
    music = _tone(40, 0.1, 200.0)
    voice = _tone(40, 0.2, 900.0)
    voice[20 * RATE :] = 0.0
    mix = music + voice

    out = mashup_voice.evened(mix)

    drop = _db(mix, 10, 15) - _db(mix, 28, 33)
    left = _db(out, 10, 15) - _db(out, 28, 33)
    assert drop > 6.0
    assert left < drop / 2


def test_the_bass_stays_while_a_quiet_voice_sings():
    music = _tone(20, 0.3, 60.0) + _tone(20, 0.2, 1200.0)

    out = mashup_voice.under_voice(music, _tone(20, 0.03, 900.0))

    low = mashup._band(music, None, 120.0), mashup._band(out, None, 120.0)
    assert _db(low[0], 5, 15) - _db(low[1], 5, 15) < 2.0


def test_a_shout_does_not_push_the_whole_mashup_down():
    voice = _tone(20, 0.1, 900.0)
    voice[10 * RATE : 10 * RATE + 4000] *= 12.0

    out = mashup_voice.steadied(voice)

    assert np.max(np.abs(out)) < 0.5
    ready = mashup_voice.with_headroom(_tone(4, 5.0, 900.0), -1.0)
    assert np.max(np.abs(ready)) < 1.2
