import numpy as np
import pytest

from korshmer.audio_processing import (
    mashup,
    mashup_harmony,
    mashup_phrases,
    mashup_score,
)
from korshmer.audio_processing.mashup import Answer, Part, Song, Stems, Track
from tests.fixtures.mashup_songs import feel_of, planned_song

RATE = mashup.SAMPLE_RATE
BEAT = RATE // 2
BAR = 4 * BEAT
LONG = ("intro", "verse", "chorus", "verse", "chorus", "outro")


def _sung(parts):
    return [part for part in parts if part.vocal is not None]


def _heard(seconds, spans, hz=330.0):
    audio = np.zeros((int(seconds * RATE), 2), dtype=np.float32)
    for first, last in spans:
        low, high = int(first * RATE), int(last * RATE)
        t = np.arange(high - low) / RATE
        audio[low:high] = 0.3 * np.sin(2 * np.pi * hz * t)[:, None]
    return audio


def _singer(seconds, spans, hz=330.0, music=False):
    audio = np.zeros((int(seconds * RATE), 4), dtype=np.float32)
    audio[:, :2] = _heard(seconds, spans, hz)
    if music:
        audio[:, 2:] = _heard(seconds, [(0.0, seconds)], 110.0)
    track = Track("a", Song(120.0), audio, True, music)
    track.beats = np.arange(0.0, seconds, 0.5)
    track.bpm = 120.0
    track.phrases = mashup_phrases.sung_phrases(track)
    return track


def test_phrases_are_found_between_the_rests():
    spans = [(0.5, 3.0), (3.5, 7.0), (8.0, 12.0)]

    found = mashup_phrases.phrase_times(_heard(14.0, spans))

    assert np.allclose(found, spans, atol=0.05)


def test_a_long_line_without_silence_is_split_where_the_voice_dips():
    voice = _heard(16.0, [(0.0, 16.0)])
    voice[int(7.6 * RATE) : int(8.0 * RATE)] *= 0.1

    found = mashup_phrases.phrase_times(voice)

    assert len(found) == 2
    assert found[0][1] == pytest.approx(7.6, abs=0.05)


def test_a_singer_is_only_cut_where_the_singer_rests():
    lines = [(at + 0.3, at + 4.4) for at in np.arange(0.0, 60.0, 5.0)]
    track = _singer(64.0, lines)

    pieces = mashup_phrases.pieces_of(track, 0)

    assert pieces
    for piece in pieces:
        start = piece.first * 4 + piece.enter
        stop = (piece.first + piece.bars) * 4 + piece.leave
        for edge in (start, stop):
            assert not any(first < edge < last for first, last in track.phrases)


@pytest.mark.parametrize(
    "lines", [[(0.0, 40.0)], [(3.0, 3.6)], [(1.0, 2.0), (38.0, 39.0)]]
)
def test_every_voice_gets_something_to_sing(lines):
    track = _singer(42.0, lines)

    pieces = mashup_phrases.pieces_of(track, 0)

    assert pieces
    assert all(piece.bars <= 16 for piece in pieces)


def _rated(tracks):
    for track in tracks:
        bars = len(track.played)
        ramp = np.linspace(-14.0, 0.0, bars)
        track.music_feel = feel_of(ramp)
    return tracks


def test_loud_singing_gets_loud_music_and_calm_singing_calm_music():
    tracks = _rated([planned_song(name, LONG, bars=96) for name in "ab"])

    parts = _sung(mashup.arrange(tracks))

    def energy(part, name):
        values = getattr(tracks[getattr(part, name)], f"{name}_energy")
        first = getattr(part, f"{name}_bar")
        return float(np.mean(values[first : first + part.bars]))

    for track in tracks:
        track.vocal_energy = track.voice_energy
    pairs = [(energy(p, "vocal"), energy(p, "music")) for p in parts]
    calm = [music for voice, music in pairs if voice < 0.4]
    loud = [music for voice, music in pairs if voice > 0.6]
    assert calm and loud
    assert min(loud) > max(calm)


def test_the_music_changes_and_every_song_sings_and_plays():
    tracks = [planned_song(name) for name in "abcd"]

    parts = mashup.arrange(tracks)

    players = [part.music for part in parts]
    changes = sum(a != b for a, b in zip(players, players[1:], strict=False))
    assert set(players) == {0, 1, 2, 3}
    assert {part.vocal for part in _sung(parts)} == {0, 1, 2, 3}
    assert changes >= 5
    assert all(part.music != part.vocal for part in _sung(parts))


def test_singers_answer_each_other_and_come_back_later():
    tracks = [planned_song(name, LONG) for name in "abc"]

    parts = mashup.arrange(tracks)

    voices = [part.vocal for part in _sung(parts)]
    runs = [
        voice
        for number, voice in enumerate(voices)
        if not number or voices[number - 1] != voice
    ]
    assert len(runs) >= 2 * len(set(runs))


def test_two_singers_trade_lines_over_music_that_plays_on():
    tracks = [planned_song(name) for name in "ab"]
    mashup_phrases.rate_energy(tracks)
    pieces = [
        piece
        for number, track in enumerate(tracks)
        for piece in mashup_phrases.pieces_of(track, number)
    ]
    desk = mashup_score.Desk(tracks, [0, 1], pieces, 4, 2)
    desk.heard = {number: np.zeros(40) for number in (0, 1)}

    trade, _owners = mashup_score.best_trade(desk, None, True, 64)
    parts = mashup_score._written(desk, trade, "rise", _owners)

    first, second = parts[0].vocal, parts[1].vocal
    assert first != second
    assert [part.vocal for part in parts] == [first, second] * 2
    assert parts[2].vocal_bar == parts[0].vocal_bar + parts[0].bars
    for before, after in zip(parts, parts[1:], strict=False):
        assert after.music == before.music
        assert after.music_bar == before.music_bar + before.bars


def test_the_strongest_chorus_returns_at_the_end_after_a_calm_part():
    parts = mashup.arrange([planned_song(name) for name in "abcd"])

    bridge, last, outro = parts[-3:]
    assert (bridge.kind, last.kind, outro.kind) == (
        "bridge",
        "chorus",
        "outro",
    )
    assert bridge.vocal == last.vocal
    same = [
        part
        for part in _sung(parts)
        if (part.vocal, part.vocal_bar) == (last.vocal, last.vocal_bar)
    ]
    assert len(same) >= 3
    assert last.stage == "peak" and last.lift == 0.0
    lifts = [part.lift for part in parts if part.stage == "peak"]
    assert lifts == sorted(lifts) and lifts[0] < 0.0


@pytest.mark.parametrize("count", [6, 10, 15])
def test_many_songs_all_sing_within_the_longest_length(count):
    tracks = [
        planned_song(str(number), section=16, bars=96)
        for number in range(count)
    ]

    parts = mashup.arrange(tracks)

    assert {part.vocal for part in _sung(parts)} == set(range(count))
    assert sum(part.bars for part in parts) <= mashup.MOST_BARS


def test_a_song_far_in_tempo_only_sings():
    tracks = [planned_song(name) for name in "abc"]
    tracks[2].vocal_only = True

    parts = mashup.arrange(tracks)

    assert 2 in {part.vocal for part in parts}
    assert 2 not in {part.music for part in parts}


def test_music_of_a_few_bars_still_carries_a_mashup():
    tracks = [planned_song("a", vocal=False, bars=9, kinds=("chorus",))]
    tracks.append(planned_song("b", LONG))
    tracks[1].vocal_only = True

    parts = mashup.arrange(tracks)

    assert len(_sung(parts)) >= 4
    for part in parts:
        assert part.music == 0 and part.music_bar + part.bars <= 9


def _in_key(tracks, notes):
    for track, (sung, played) in zip(tracks, notes, strict=True):
        bars = len(track.played)
        track.notes = np.tile(np.eye(12)[sung], (bars, 1))
        track.chords = np.tile(np.eye(12)[played] * 3 - 0.25, (bars, 1))


def test_a_voice_that_agrees_with_no_other_song_sings_over_its_own():
    tracks = [planned_song(name) for name in "ab"]
    _in_key(tracks, [(0, 0), (6, 6)])

    parts = _sung(mashup.arrange(tracks))

    assert mashup.clashing_parts(parts, tracks) == set()
    assert all(part.music == part.vocal for part in parts)


def test_a_voice_is_moved_into_the_key_only_as_far_as_it_sounds_natural():
    tracks = [planned_song(name) for name in "ab"]
    tracks[1].has_music = False
    _in_key(tracks, [(0, 0), (10, 0)])

    parts = _sung(mashup.arrange(tracks))

    moved = {part.tune for part in parts if part.vocal == 1}
    assert moved == {2}
    assert all(abs(part.tune) <= mashup.MOST_VOICE_SHIFT for part in parts)
    fits = [
        mashup_harmony.fit(tracks[1], 8, tracks[0], 8, 8, tune)
        for tune in moved
    ]
    assert min(fits) > mashup_harmony.REAL_SONG_FIT


def _line(parts, tracks, bars):
    stems = Stems(tracks, 120.0)
    return mashup._vocal_line(parts, stems, BAR, float(BEAT), bars * BAR)


def _level(line, first, last):
    return float(np.abs(line[int(first * RATE) : int(last * RATE)]).max())


def test_a_line_that_starts_early_and_ends_late_is_sung_whole():
    track = _singer(24.0, [(7.4, 12.6)], music=True)
    part = Part("chorus", 2, 0, 4, 0, 4, enter=-1.4, leave=1.5, stage="peak")
    parts = [Part("intro", 4, 0, 0), part, Part("outro", 4, 0, 6)]

    line = _line(parts, [track], 10)

    assert _level(line, 7.5, 7.9) > 0.05
    assert _level(line, 12.1, 12.5) > 0.05
    assert _level(line, 6.0, 7.2) < 1e-3
    assert _level(line, 13.2, 18.0) < 1e-3


def test_an_answer_is_heard_in_the_rest_of_the_lead():
    lead = _singer(24.0, [(0.1, 1.9)], music=True)
    other = _singer(24.0, [(4.0, 5.0)], hz=440.0, music=True)
    answer = Answer(1, 8.0, 2.0, 5.0, 0)
    part = Part(
        "chorus",
        4,
        0,
        0,
        0,
        0,
        enter=0.0,
        leave=0.0,
        stage="peak",
        answers=(answer,),
    )
    end = Part("outro", 4, 0, 4)

    plain = _line([mashup.replace(part, answers=()), end], [lead, other], 8)
    line = _line([part, end], [lead, other], 8)

    assert _level(plain, 2.3, 2.4) > 0.05
    assert _level(plain, 2.9, 3.4) < 1e-3
    assert _level(line, 2.3, 2.4) < 0.01
    assert _level(line, 2.6, 3.4) > 0.05
    assert _level(line, 4.2, 8.0) < 1e-2


def test_answers_never_cover_the_lead():
    tracks = [planned_song(name, LONG) for name in "abc"]
    for track in tracks:
        track.phrases = tuple(
            (first, first + size)
            for start in range(8 * 4, 40 * 4, 16)
            for first, size in ((start + 0.5, 6.0), (start + 8.0, 2.0))
        )

    parts = mashup.arrange(tracks)

    answered = [
        part for part in parts if part.answers and part.vocal is not None
    ]
    assert answered
    for part in answered:
        low = part.vocal_bar * 4
        for answer in part.answers:
            assert answer.vocal != part.vocal
            for first, last in tracks[part.vocal].phrases:
                assert (
                    last - low <= answer.at
                    or first - low >= answer.at + answer.beats
                )
