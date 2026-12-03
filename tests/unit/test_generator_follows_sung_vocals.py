import pretty_midi
import pytest

from korshmer.midi_generation import (
    ComposeOptions,
    compose,
    song_match,
    sung_lead as sung,
)
from korshmer.ui.viewmodels.editor_vm import ClipModel

LINE = tuple(
    (0.5 * i, 0.5 * i + 0.4, pitch, 90)
    for i, pitch in enumerate([69, 71, 72, 74, 76, 74, 72, 71, 69, 67, 69, 72])
)


def _clip(clip_id, kind="vocals", **kw):
    options = {"start": 2.0, "duration": 6.0, "length": 6.0}
    options.update(kw)
    return ClipModel(
        clip_id, f"/songs/take{clip_id}.wav", "Take", kind=kind, **options
    )


def _notes_for(path):
    return LINE


def test_sung_notes_land_where_the_clip_plays():
    lead = sung.sung_lead([_clip(1)], _notes_for)
    assert [n.pitch for n in lead.notes] == [p for _s, _e, p, _v in LINE]
    assert lead.notes[0].start == pytest.approx(2.0)
    assert lead.notes[3].end == pytest.approx(2.0 + 1.9)


def test_a_trimmed_clip_only_lends_the_notes_still_heard():
    clip = _clip(1)
    clip.trim(3.0, 5.0)
    lead = sung.sung_lead([clip], _notes_for)
    assert lead.notes
    assert all(
        3.0 - 1e-9 <= n.start and n.end <= 5.0 + 1e-9 for n in lead.notes
    )


def test_muted_other_and_unsoloed_clips_are_not_followed():
    muted = _clip(1, muted=True)
    drums = _clip(2, kind="drums")
    assert not sung.sung_lead([muted, drums], _notes_for).notes
    soloed = _clip(3, solo=True, start=20.0)
    lead = sung.sung_lead([_clip(4), soloed], _notes_for)
    assert min(n.start for n in lead.notes) == pytest.approx(20.0)


def test_the_sung_line_becomes_the_lead_the_generator_follows():
    song = pretty_midi.PrettyMIDI(initial_tempo=120)
    chords = pretty_midi.Instrument(program=0, name="Chords")
    chords.notes.append(pretty_midi.Note(80, 57, 0.0, 8.0))
    song.instruments.append(chords)
    followed = sung.with_sung_lead(song, [_clip(1)], _notes_for)
    assert song_match.has_vocal_lead(followed)
    lead = song_match.find_lead(followed)
    assert [n.pitch for n in lead] == [p for _s, _e, p, _v in LINE]


VERSES = tuple(
    (bar * 2.0 + i * 0.5, bar * 2.0 + i * 0.5 + 0.45, pitch, 90)
    for bar in range(0, 16, 2)
    for i, pitch in enumerate([69, 71, 72, 74, 72, 71, 69, 67])
)


def _layered(sung_line):
    song = pretty_midi.PrettyMIDI(initial_tempo=120)
    chords = pretty_midi.Instrument(program=0, name="Chords")
    chords.notes.append(pretty_midi.Note(80, 57, 0.0, 64.0))
    song.instruments.append(chords)
    if sung_line:
        clip = _clip(1, start=0.0, duration=64.0, length=64.0)
        song = sung.with_sung_lead(song, [clip], lambda path: VERSES)
    return compose(
        ComposeOptions(
            root="A",
            scale="Minor",
            bpm=120.0,
            bars=16,
            seed=1,
            mode="Layer over editor",
            roles=("melody", "bass", "chords"),
        ),
        existing=song,
    )


def _melody_over_singing(composition):
    return [
        n
        for inst in composition.instruments
        if inst.name.startswith("Melody")
        for n in inst.notes
        if any(start <= n.start < end for start, end, _p, _v in VERSES)
    ]


def test_the_generated_melody_answers_in_the_gaps_of_the_singing():
    assert _melody_over_singing(_layered(False))
    followed = _layered(True)
    assert any(i.name.startswith("Melody") for i in followed.instruments)
    assert _melody_over_singing(followed) == []
    names = [i.name for i in followed.instruments]
    assert sung.SUNG_LEAD_NAME not in names


def test_a_song_with_its_own_vocal_track_or_too_few_notes_is_kept():
    song = pretty_midi.PrettyMIDI()
    vocal = pretty_midi.Instrument(program=52, name="Vocal")
    vocal.notes = [
        pretty_midi.Note(90, 60 + i % 5, i * 0.5, i * 0.5 + 0.4)
        for i in range(10)
    ]
    song.instruments.append(vocal)
    assert (
        len(sung.with_sung_lead(song, [_clip(1)], _notes_for).instruments) == 1
    )
    empty = pretty_midi.PrettyMIDI()
    assert not sung.with_sung_lead(
        empty, [_clip(1)], lambda path: LINE[:3]
    ).instruments
    assert sung.with_sung_lead(None, [_clip(1)], _notes_for) is None


def test_each_recording_is_transcribed_once(tmp_path, monkeypatch):
    take = tmp_path / "take.wav"
    take.write_bytes(b"RIFF")
    calls = []

    def fake(path):
        calls.append(path)
        return LINE

    monkeypatch.setattr(sung, "_transcribe", fake)
    sung._cached_notes.cache_clear()
    assert sung.sung_notes(str(take)) == LINE
    assert sung.sung_notes(str(take)) == LINE
    assert len(calls) == 1
    assert sung.sung_notes(str(tmp_path / "missing.wav")) == ()
