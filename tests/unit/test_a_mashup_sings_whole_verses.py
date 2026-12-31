import numpy as np
import pytest

from korshmer.audio_processing import (
    mashup,
    mashup_phrases,
    mashup_scenes,
    mashup_score,
    mashup_stanzas,
)
from korshmer.audio_processing.mashup import Part
from tests.fixtures.mashup_songs import planned_song

SONG = ("intro", "verse", "verse", "chorus", "verse", "verse", "chorus")


def _tracks(names="abc", kinds=SONG):
    return [planned_song(name, (*kinds, "outro")) for name in names]


def _stanzas(tracks):
    mashup_phrases.rate_energy(tracks)
    return [
        stanza
        for number, track in enumerate(tracks)
        for stanza in mashup_stanzas.stanzas_of(
            track, mashup_phrases.pieces_of(track, number)
        )
    ]


def _runs(parts):
    out = []
    for part in parts:
        if part.vocal is None:
            continue
        before = out[-1][-1] if out else None
        if mashup._follows(before, part, "vocal"):
            out[-1].append(part)
        else:
            out.append([part])
    return out


def test_a_verse_ends_where_the_song_climbs_to_its_chorus():
    stanzas = _stanzas(_tracks("a"))

    found = [(s.first, s.bars, s.leads, s.peak) for s in stanzas]
    assert found == [
        (8, 16, True, False),
        (24, 8, False, True),
        (32, 16, True, False),
        (48, 8, False, True),
    ]
    assert stanzas[0].ahead > stanzas[0].level


def test_a_singer_is_never_replaced_in_the_middle_of_a_verse():
    tracks = _tracks()
    stanzas = _stanzas(_tracks())
    starts = {(s.vocal, s.first) for s in stanzas}
    ends = {(s.vocal, s.first + s.bars) for s in stanzas}

    runs = _runs(mashup.arrange(tracks))

    sung = {
        (run[0].vocal, run[0].vocal_bar, run[-1].vocal_bar + run[-1].bars)
        for run in runs
    }
    assert len(runs) > 4
    assert {(vocal, first) for vocal, first, _last in sung} <= starts
    assert {(vocal, last) for vocal, _first, last in sung} <= ends
    assert {vocal for vocal, _first, _last in sung} == {0, 1, 2}


def test_a_verse_that_leads_to_a_chorus_lands_on_a_chorus():
    tracks = _tracks()
    leads = {
        (s.vocal, s.first + s.bars): s.ahead
        for s in _stanzas(_tracks())
        if s.leads
    }

    parts = [p for p in mashup.arrange(tracks) if p.vocal is not None]

    checked = 0
    for part, lands in zip(parts, parts[1:], strict=False):
        ahead = leads.get((part.vocal, part.vocal_bar + part.bars))
        if ahead is None or part.kind == "bridge":
            continue
        energy = mashup_stanzas._level(
            tracks[lands.vocal], lands.vocal_bar, lands.vocal_bar + 8
        )
        assert lands.stage == "peak"
        assert energy >= ahead - mashup_scenes.PROMISE_ROOM
        checked += 1
    assert checked >= 2


def test_the_chorus_comes_at_once_after_the_verse_that_leads_to_it():
    parts = mashup.arrange(_tracks())

    for before, part in zip(parts, parts[1:], strict=False):
        if part.stage == "peak" and before.vocal is not None:
            assert before.stage in ("rise", "peak") or before.kind == "bridge"
    rises = [n for n, part in enumerate(parts) if part.stage == "rise"]
    assert rises
    assert all(parts[n + 1].stage in ("rise", "peak") for n in rises)


def test_a_weak_song_never_gives_the_chorus():
    stanzas = [
        mashup_stanzas.Stanza(vocal, (), level=level, peak=True)
        for vocal, level in enumerate((0.8, 0.7, 0.2))
    ]

    kept = mashup_score._without_weak_peaks(stanzas)

    assert [stanza.peak for stanza in kept] == [True, True, False]


@pytest.mark.parametrize("bars", [8, 12, 24, 40])
def test_a_long_song_part_is_parted_only_between_its_lines(bars):
    turns = tuple(
        mashup_phrases.Piece(0, at, 4, 0.0, -1.0) for at in range(0, bars, 4)
    )

    parts = list(mashup_stanzas._parted(turns))

    assert sum(len(part) for part in parts) == len(turns)
    sizes = [sum(turn.bars for turn in part) for part in parts]
    assert all(8 <= size <= 24 for size in sizes)
    assert len(sizes) == (2 if bars > 24 else 1)


def test_a_song_without_a_voice_has_no_verses():
    assert mashup_stanzas.stanzas_of(planned_song("a", vocal=False), []) == []


def test_a_verse_in_two_steps_is_sung_and_played_as_one():
    calm = Part("verse", 8, 0, 4, 1, 16, tune=1, enter=-1.0, leave=0.5)
    rise = Part("verse", 8, 0, 12, 1, 24, tune=1, enter=-1.0, leave=0.5)
    other = Part("chorus", 8, 0, 20, 0, 24, tune=0, enter=0.0, leave=0.5)

    joined = mashup._played_on([calm, rise, other], 3)

    assert [(part.bars, part.vocal_bar) for part in joined] == [
        (16, 16),
        (8, 24),
    ]


def test_answers_wait_until_the_verse_is_over():
    parts = mashup.arrange(_tracks())

    assert all(
        not part.answers
        for part in parts
        if part.vocal is not None and part.stage != "peak"
    )


def test_a_mashup_of_voices_only_still_gets_a_chorus():
    tracks = _tracks("a", ("chorus",) * 5)
    tracks.append(planned_song("b", ("verse",), vocal=True))
    tracks[1].has_music = False
    tracks[1].music_feel = np.zeros((8, 4))

    parts = mashup.arrange(tracks)

    assert {"peak"} <= {part.stage for part in parts}
    assert {part.vocal for part in parts if part.vocal is not None} == {0, 1}
