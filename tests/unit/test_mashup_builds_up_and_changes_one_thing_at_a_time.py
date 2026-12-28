import numpy as np
import pytest

from korshmer.audio_processing import mashup
from korshmer.audio_processing.mashup import Part, Section, Song, Stems, Track

RATE = mashup.SAMPLE_RATE
BEAT = RATE // 2
BAR = 4 * BEAT


def _track(name, kinds, bars=None, drive=0.0, section=8):
    track = Track(name, Song(120.0), np.zeros((10, 4)), True, True)
    sections, at = [], 0
    for kind in kinds:
        sung = kind in ("verse", "chorus")
        sections.append(Section(at, section, kind, sung))
        at += section
    bars = bars or at
    track.sections = tuple(sections)
    track.played = np.full(bars, -20.0)
    track.sung = np.zeros(bars)
    track.tones = np.tile(np.eye(12)[0], (bars, 1))
    track.drive = drive
    return track


def _song(kinds=("intro", "verse", "chorus", "break", "outro"), **more):
    return [_track(name, kinds, **more) for name in "abcd"]


def test_singers_take_turns_from_the_calmest_song_to_the_hardest():
    tracks = _song()
    for track, drive in zip(tracks, (3.0, 1.0, 4.0, 2.0), strict=True):
        track.drive = drive

    parts = mashup.arrange(tracks)

    order = list(dict.fromkeys(p.vocal for p in parts if p.vocal is not None))
    assert order == [1, 3, 2, 0]


def test_the_music_grows_from_the_first_turn_to_the_last():
    parts = mashup.arrange(_song())

    lifts = [p.lift for p in parts if p.kind == "chorus"]
    assert lifts[0] == pytest.approx(-mashup.ARC_LIFT_DB)
    assert lifts == sorted(lifts) and lifts[-1] == 0.0
    assert parts[0].lift == lifts[0] and parts[-1].lift == 0.0


def test_a_singer_stops_and_the_music_plays_on_before_the_next_singer():
    parts = mashup.arrange(_song())

    ends = [
        i
        for i, p in enumerate(parts[:-2])
        if p.kind == "chorus" and parts[i + 1].vocal is None
    ]
    back = [i for i in ends if parts[i + 2].vocal is not None]
    assert [parts[i + 2].kind for i in back] == ["chorus", "bridge"]
    assert len(ends) - len(back) == 7
    for index in set(ends) - set(back):
        chorus, alone, lead, sung = parts[index : index + 4]
        assert alone.kind == "release" and alone.vocal is None
        assert alone.music == chorus.music
        assert alone.music_bar == chorus.music_bar + chorus.bars
        assert lead.kind == "break" and lead.vocal is None
        assert lead.music == sung.music != sung.vocal
        assert sung.vocal is not None


def test_the_last_singer_ends_on_a_chorus_that_plays_out():
    parts = mashup.arrange(_song())

    assert [p.kind for p in parts[-2:]] == ["chorus", "outro"]
    assert parts[-1].music == parts[-2].music


@pytest.mark.parametrize(("count", "phrase"), [(6, 16), (10, 8)])
def test_many_songs_all_sing_in_shorter_turns(count, phrase):
    kinds = ("intro", "verse", "chorus", "break", "outro")
    tracks = [_track(str(n), kinds, section=16, bars=96) for n in range(count)]

    parts = mashup.arrange(tracks)

    assert {p.vocal for p in parts if p.vocal is not None} == set(range(count))
    assert {p.music for p in parts if p.vocal} == {0}
    sung = [p for p in parts if p.vocal is not None and p.kind != "bridge"]
    assert {p.bars for p in sung} == {phrase}
    assert sum(p.bars for p in parts) <= mashup.MOST_BARS


def test_very_many_songs_each_sing_their_chorus():
    kinds = ("intro", "verse", "chorus", "break", "outro")
    tracks = [_track(str(n), kinds, section=16, bars=96) for n in range(15)]

    parts = mashup.arrange(tracks)

    sung = [p for p in parts if p.vocal is not None]
    assert {p.vocal for p in sung} == set(range(15))
    assert {p.kind for p in sung} == {"chorus"}


def test_a_singer_no_whole_turn_fits_still_sings_the_chorus():
    tracks = _song(bars=64)[:2]
    tracks[0].sections = (
        Section(0, 8, "intro", False),
        Section(8, 16, "verse", True),
        Section(24, 8, "chorus", True),
        Section(32, 32, "outro", False),
    )
    tracks[0].has_music = False
    tracks[1].played[:] = -80.0
    tracks[1].played[16:24] = -20.0

    parts = mashup.arrange(tracks)

    first = [(p.kind, p.bars) for p in parts if p.vocal == 0]
    assert first and set(first) == {("chorus", 8)}


def test_a_section_of_twelve_bars_is_sung_whole():
    track = _track("a", ("intro", "verse", "chorus", "outro"), bars=64)
    track.sections = (
        Section(0, 8, "intro", False),
        Section(8, 12, "verse", True),
        Section(20, 12, "chorus", True),
        Section(32, 32, "outro", False),
    )

    assert mashup.sung_turns(track) == [[("verse", 8, 12), ("chorus", 20, 12)]]
    assert mashup.sung_turns(track, 8, False)[0] == [("chorus", 20, 8)]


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


def test_a_build_up_thins_the_bass_and_stutters_the_last_beat(monkeypatch):
    music = _beat_music()
    at = 2 * BAR

    out = mashup.build_up(music, at, BAR, float(BEAT))
    monkeypatch.setattr(mashup, "BUILD_ROLL_BEATS", 0.0)
    plain = mashup.build_up(music, at, BAR, float(BEAT))

    assert len(out) == BAR and np.isfinite(out).all()
    assert _low(out[-BEAT:]) < 0.5 * _low(music[at - BEAT : at])
    assert _low(out[:BEAT]) > 0.8 * _low(music[at - BAR : at - 3 * BEAT])
    assert np.allclose(out[:-BEAT], plain[:-BEAT])
    assert mashup._rms(out[-BEAT:] - plain[-BEAT:]) > 0.01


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


def test_songs_that_were_not_heard_are_named():
    result = mashup.MashupResult(
        "x.wav", ("a",), ("b",), (), 3, unheard=("c", "d")
    )

    assert "'c' and 'd' not heard" in mashup.summary(result)


def test_a_pushing_song_scores_higher_than_a_calm_one():
    t = np.arange(4 * RATE) / RATE
    calm = 0.3 * np.sin(2 * np.pi * 220.0 * t)
    busy = calm * (np.sin(2 * np.pi * 8.0 * t) > 0)

    assert mashup.drive_of(busy * 0.1) > mashup.drive_of(calm)
    assert mashup.drive_of(np.zeros(4 * RATE)) == 0.0
