import numpy as np
import pytest

from korshmer.audio_processing import mashup, mashup_layers
from korshmer.audio_processing.mashup import Part, Song, Stems, Track

RATE = mashup.SAMPLE_RATE
BEAT = RATE // 2
BAR = 4 * BEAT


def _voice(seconds, rests=()):
    voice = np.full((int(seconds * RATE), 4), 0.0, dtype=np.float32)
    t = np.arange(len(voice)) / RATE
    voice[:, 0] = voice[:, 1] = 0.3 * np.sin(2 * np.pi * 330.0 * t)
    voice[:, 2] = voice[:, 3] = 0.2 * np.sin(2 * np.pi * 110.0 * t)
    for first, last in rests:
        voice[int(first * RATE) : int(last * RATE), :2] = 0.0
    return voice


def _line(rests):
    audio = _voice(20.0, rests)
    track = Track("a", Song(120.0), audio, True, True)
    track.beats = np.arange(0.0, 20.0, 0.5)
    parts = [Part("chorus", 2, 0, 0, 0, 0), Part("release", 2, 0, 2)]
    stems = Stems([track], 120.0)
    return mashup._vocal_line(parts, stems, BAR, float(BEAT), 4 * BAR)


def _sounds(line, first, last):
    return float(np.abs(line[int(first * RATE) : int(last * RATE)]).max())


def test_a_singer_finishes_the_phrase_before_stopping():
    line = _line([(5.0, 5.6)])

    assert _sounds(line, 4.1, 4.9) > 0.05
    assert _sounds(line, 5.1, 8.0) < 1e-3


def test_a_singer_who_does_not_rest_soon_stops_at_the_rest_just_before():
    line = _line([(3.3, 3.7)])

    assert _sounds(line, 2.0, 3.2) > 0.05
    assert _sounds(line, 3.4, 8.0) < 1e-3


def test_a_singer_who_never_rests_fades_out_with_an_echo():
    line = _line([])

    assert _sounds(line, 3.0, 3.9) > 0.05
    assert 0.0 < _sounds(line, 4.6, 5.2) < _sounds(line, 3.0, 3.9) * 0.5
    assert _sounds(line, 5.5, 8.0) < 1e-3


def _beat_music(seconds=4.0, seed=3):
    noise = np.random.default_rng(seed).standard_normal(int(seconds * RATE))
    t = np.arange(len(noise)) / RATE
    wave = 0.3 * np.sin(2 * np.pi * 60.0 * t) + 0.05 * noise
    return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)


def _low(audio):
    return mashup._rms(mashup._band(audio, None, 150.0))


def test_the_next_song_is_scratched_in_over_the_last_beat():
    record = _beat_music(3.0, 5)

    cue = mashup.scratch_cue(record, BEAT, 0.2, 0)

    assert len(cue) == BEAT
    assert mashup._rms(cue) == pytest.approx(
        0.2 * 10 ** (-mashup.SCRATCH_UNDER_MUSIC_DB / 20), rel=0.05
    )
    assert abs(cue[0, 0]) < 1e-3 and abs(cue[-1, 0]) < 1e-3
    other = mashup.scratch_cue(record, BEAT, 0.2, 1)
    assert not np.allclose(cue, other)
    assert not np.any(mashup.scratch_cue(record[:BEAT], BEAT, 0.2))


def test_a_scratch_marks_a_change_of_song_and_not_a_jump_in_one_song(
    monkeypatch,
):
    tracks = []
    for seed in (1, 2):
        audio = np.zeros((20 * RATE, 4), dtype=np.float32)
        audio[:, 2:] = _beat_music(20.0, seed)
        track = Track(str(seed), Song(120.0), audio, False, True)
        track.beats = np.arange(0.0, 20.0, 0.5)
        tracks.append(track)
    parts = [
        Part("verse", 2, 0, 0),
        Part("chorus", 2, 0, 6),
        Part("break", 2, 1, 0),
    ]

    def bed():
        stems = Stems(tracks, 120.0)
        return mashup._music_bed(parts, stems, BAR, float(BEAT), 6 * BAR)

    heard = bed()
    monkeypatch.setattr(
        mashup,
        "scratch_cue",
        lambda record, length, level, turn=0: np.zeros((length, 2)),
    )
    added = heard - bed()

    assert np.any(added[4 * BAR - BEAT : 4 * BAR])
    assert not np.any(added[: 4 * BAR - BEAT])
    assert not np.any(added[4 * BAR :])
    assert mashup.scratches_of(parts) == [2]
    assert mashup.builds_of(parts) == [1]


def test_the_next_song_is_heard_before_it_leads_and_the_last_one_after(
    monkeypatch,
):
    tracks = []
    for seed in (1, 2):
        audio = np.zeros((40 * RATE, 4), dtype=np.float32)
        audio[:, 2:] = _beat_music(40.0, seed)
        track = Track(str(seed), Song(120.0), audio, False, True)
        track.beats = np.arange(0.0, 40.0, 0.5)
        tracks.append(track)
    parts = [Part("verse", 8, 0, 0), Part("chorus", 8, 1, 0)]

    def bed():
        stems = Stems(tracks, 120.0)
        return mashup._music_bed(parts, stems, BAR, float(BEAT), 16 * BAR)

    heard = bed()
    monkeypatch.setattr(mashup_layers, "add", lambda *given: None)
    added = heard - bed()

    edge, reach = 8 * BAR, mashup_layers.BARS * BAR
    assert np.any(added[edge - reach : edge]) and np.any(
        added[edge : edge + reach]
    )
    assert not np.any(added[: edge - reach])
    assert not np.any(added[edge + reach :])
    early = mashup._rms(added[edge - reach : edge - reach + BAR])
    assert mashup._rms(added[edge - 2 * BAR : edge - BAR]) > 1.5 * early
    late = mashup._rms(added[edge + reach - BAR : edge + reach])
    assert mashup._rms(added[edge + BAR : edge + 2 * BAR]) > 1.5 * late
    assert _low(added) < 0.4 * mashup._rms(added)


def test_songs_that_were_not_heard_are_named():
    result = mashup.MashupResult(
        "x.wav", ("a",), ("b",), (), 3, unheard=("c", "d")
    )

    assert "'c' and 'd' not heard" in mashup.summary(result)
