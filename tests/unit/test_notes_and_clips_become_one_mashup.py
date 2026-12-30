import sys
import time

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication, QFileDialog

from korshmer.audio_processing import clip_polish, mashup, mashup_notes
from korshmer.mixins.actions import editor as editor_actions
from korshmer.ui.viewmodels.editor_vm import ClipModel, TrackModel
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline
from tests.fixtures.mashup_songs import with_phrases

RATE = 22050


@pytest.fixture
def timeline(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    _app = QApplication.instance() or QApplication(sys.argv)
    made = ArrangerTimeline()
    made.model.tempo = 120.0
    return made


@pytest.fixture
def built(monkeypatch, tmp_path):
    seen = []

    def notes_take(notes, bpm, bar_s, origin=0.0, **_more):
        path = _wav(tmp_path / f"notes{len(seen)}.wav", 4.0)
        return mashup.Take("Notes", mashup.Song(bpm), None, path)

    def build(takes, bar_beats=4, folder=None, step=None):
        seen.append([(take.name, take.vocal or take.music) for take in takes])
        if not any(take.music for take in takes):
            return mashup.MashupResult(None, why="music")
        path = _wav(tmp_path / f"mashup{len(seen)}.wav", 6.0)
        return mashup.MashupResult(path, report={"bpm": 120.0})

    monkeypatch.setattr(mashup_notes, "notes_take", notes_take)
    monkeypatch.setattr(mashup, "build_mashup", build)
    monkeypatch.setattr(mashup, "song_of", lambda path: mashup.Song(120.0))
    monkeypatch.setattr(mashup, "summary", lambda result: "made")
    monkeypatch.setattr(ArrangerTimeline, "find_best_tempo", _nothing)
    monkeypatch.setattr(ArrangerTimeline, "find_clip_tempo", _nothing)
    return seen


def _nothing(*_args, **_more):
    return None


def _wav(path, seconds=2.0):
    t = np.arange(int(RATE * seconds)) / RATE
    sf.write(str(path), 0.3 * np.sin(2 * np.pi * 220.0 * t), RATE)
    return str(path)


def _voice(timeline, path, seconds=2.0):
    return timeline.add_audio_clip(_wav(path, seconds), kind="vocals")


def _notes(timeline, starts=(0.0, 1.0)):
    track = timeline.model.add_track("Mine")
    for start in starts:
        timeline.model.add_note(track.id, 60, start, 0.5)
    timeline.piano_roll.load_model()
    return track


def _make(timeline):
    ready = []
    timeline.music_ready.connect(lambda: ready.append(True))
    assert timeline.make_music() is True
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and (
        timeline.music_running() or timeline.clip_edit_running()
    ):
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert ready == [True]


def test_a_clip_and_the_notes_become_a_mashup_and_not_a_remix(
    timeline, built, tmp_path, monkeypatch
):
    monkeypatch.setattr(timeline, "make_remix", pytest.fail)
    clip = _voice(timeline, tmp_path / "me.wav")
    track = _notes(timeline)

    _make(timeline)

    made = timeline.model.clips[-1]
    assert [name for name, _path in built[0]] == [clip.name, "Notes"]
    assert timeline.model.clip_by_id(clip.id).muted
    assert timeline.model.tracks[track.id].muted
    assert [c.id for c in timeline.model.clips if not c.muted] == [made.id]
    assert timeline.finished_clip_id == made.id
    assert timeline.music_from_records is True


def test_a_short_recording_alone_gets_a_song_written_around_it(
    timeline, built, tmp_path, monkeypatch
):
    monkeypatch.setattr(timeline, "make_remix", pytest.fail)
    _voice(timeline, tmp_path / "me.wav")

    _make(timeline)

    assert [name for name, _path in built[-1]][-1] == "Notes"
    end = max(note.end for note in timeline.model.notes)
    assert end > 40 * 2.0
    assert all(
        timeline.model.tracks[note.track_id].muted
        for note in timeline.model.notes
    )


def test_notes_that_cannot_be_played_leave_the_remix(
    timeline, built, tmp_path, monkeypatch
):
    asked = []
    monkeypatch.setattr(mashup_notes, "notes_take", _nothing)
    monkeypatch.setattr(timeline, "_music_key", lambda: True)
    monkeypatch.setattr(timeline, "_music_remix", lambda: asked.append(1))
    monkeypatch.setattr(timeline, "_music_fix", lambda: True)
    _voice(timeline, tmp_path / "me.wav")
    _notes(timeline)

    _make(timeline)

    assert asked == [1]
    assert timeline.finished_clip_id is None


def test_recordings_without_music_get_one_song_together(
    timeline, built, tmp_path
):
    for name in ("one", "two", "three"):
        _voice(timeline, tmp_path / f"{name}.wav")

    _make(timeline)

    assert [name for name, _path in built[0]] == ["one", "two", "three"]
    assert [name for name, _path in built[-1]] == [
        "one",
        "two",
        "three",
        "Notes",
    ]


def test_the_songs_of_an_earlier_mashup_join_the_next_one(
    timeline, built, tmp_path
):
    first = _voice(timeline, tmp_path / "first.wav")
    _notes(timeline)
    _make(timeline)
    earlier = timeline.model.clips[-1]
    _voice(timeline, tmp_path / "second.wav")

    _make(timeline)

    assert [name for name, _path in built[-1]] == ["first", "second", "Notes"]
    assert timeline.model.clip_by_id(earlier.id).muted
    timeline.model.set_clip_mute(first.id, True)
    timeline.model.remove_clip(timeline.model.clips[-1].id)
    songs, _tracks = timeline._music_material()
    assert first.id not in songs


def test_a_mashup_reads_the_recording_and_not_its_stretched_copy(
    timeline, built, tmp_path
):
    clip = _voice(timeline, tmp_path / "me.wav", 4.0)
    recorded = clip.path
    clip.path = _wav(tmp_path / "followed.wav", 2.0)
    clip.rescale(2.0)
    clip.tempo_base = (recorded, 60.0)
    clip.trim(0.5, 1.5)
    _notes(timeline)

    path, offset, length = timeline._as_recorded(clip)
    _make(timeline)

    assert path == recorded
    assert (offset, length) == pytest.approx((1.0, 2.0), abs=0.01)
    assert built[0][0][1] == recorded


def test_only_the_mashup_is_rendered_when_it_holds_everything(tmp_path):
    class Editor:
        finished_clip_id = 2
        music_from_records = True

        def get_audio_clips(self):
            return [{"id": 1}, {"id": 2}]

        get_all_clips = get_audio_clips

    class Window(editor_actions.EditorActionsMixin):
        arranger = Editor()

        def _editor_midi(self):
            return pretty_midi.PrettyMIDI()

        def _song_exports_folder(self):
            return str(tmp_path)

        def _render_editor_mix(self, pm, clips, *_rest):
            self.rendered = pm, clips

    window = Window()
    window.master_editor_music()

    assert window.rendered == (None, [{"id": 2}])


def test_a_short_pattern_becomes_a_whole_piece_that_starts_on_its_bar():
    notes = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    part = pretty_midi.Instrument(program=0)
    part.notes = [
        pretty_midi.Note(90, 60, start, start + 0.5) for start in (8.5, 11.0)
    ]
    notes.instruments.append(part)

    piece = mashup_notes.whole_piece(notes, 2.0)

    starts = [note.start for note in piece.instruments[0].notes]
    assert starts[:4] == pytest.approx([0.5, 3.0, 4.5, 7.0])
    assert len(starts) == 32
    assert part.notes[0].start == 8.5


def test_several_files_are_added_at_once_with_one_undo(
    timeline, built, tmp_path
):
    paths = [_wav(tmp_path / f"{n}.wav") for n in range(3)]

    timeline._on_audio_dropped(*paths)

    assert [clip.name for clip in timeline.model.clips] == ["0", "1", "2"]
    timeline.undo()
    assert timeline.model.clips == []


def test_the_dialog_adds_every_chosen_file(tmp_path, monkeypatch):
    chosen = ["one.wav", "bad.wav", "two.wav"]
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileNames",
        staticmethod(lambda *_a, **_k: (chosen, "")),
    )
    said, added = [], []
    monkeypatch.setattr(
        editor_actions, "publish", lambda _event, text: said.append(text)
    )

    class Window(editor_actions.EditorActionsMixin):
        def send_audio_to_editor(self, path, **options):
            added.append((path, options))
            return path != "bad.wav"

    Window().editor_add_audio_clip_dialog()

    assert added == [
        ("one.wav", {}),
        ("bad.wav", {"snapshot": False}),
        ("two.wav", {"snapshot": False}),
    ]
    assert "2 of 3" in said[-1] and "bad.wav" in said[-1]


def test_the_first_of_several_songs_sets_the_tempo(
    timeline, tmp_path, monkeypatch
):
    monkeypatch.setattr(timeline, "find_clip_tempo", _nothing)
    monkeypatch.setattr(timeline, "stretch_clips_to_tempo", _nothing)
    first, second = timeline.add_audio_clips(
        [_wav(tmp_path / f"{n}.wav") for n in range(2)]
    )
    for clip, bpm in ((second, 90.0), (first, 100.0)):
        timeline._apply_found_tempo(
            clip, {"tempo_found": bpm, "tempo_path": clip.path}
        )

    assert timeline.model.tempo == pytest.approx(100.0)


def test_what_a_mashup_used_is_kept_with_the_song():
    clip = ClipModel(1, "a.wav", "a")
    clip.in_mashup = clip.is_mashup = True
    track = TrackModel(1, "Mine", in_mashup=True)

    kept = ClipModel.from_dict(clip.copy().to_dict())
    assert (kept.in_mashup, kept.is_mashup) == (True, True)
    assert TrackModel.from_dict(track.copy().to_dict()).in_mashup is True


def _track(name, bars, vocal, music, placed=False, sung=()):
    played = np.full(bars, -15.0 if music else mashup.SILENT_DB)
    track = mashup.Track(
        name=name,
        song=mashup.Song(120.0),
        audio=np.zeros((16, 4), dtype=np.float32),
        has_vocal=vocal,
        has_music=music,
        beats=np.arange(bars * 4 + 1) * 0.5,
        bpm=120.0,
        placed=placed,
        played=played,
        tones=np.zeros((bars, 12)),
        sung=np.array([bar in sung for bar in range(bars)], dtype=float),
        sections=tuple(
            mashup.Section(first, 8, "chorus", first in sung)
            for first in range(0, bars, 8)
        ),
    )
    return with_phrases(track)


def test_a_short_voice_is_spread_over_the_whole_song():
    voice = _track("voice", 8, True, False, placed=True, sung=(0,))
    song = _track("song", 96, False, True)

    parts = mashup.arrange([voice, song])

    heard = {
        bar
        for part in parts
        for bar in range(part.music_bar, part.music_bar + part.bars)
    }
    assert len(heard) > 60
    assert sum(part.vocal is not None for part in parts) >= 4


def test_a_song_keeps_its_own_singer_next_to_a_short_voice():
    voice = _track("voice", 8, True, False, placed=True, sung=(0,))
    song = _track("song", 96, True, True, sung=(16, 48, 72))

    parts = mashup.arrange([voice, song])

    own = [part for part in parts if part.vocal == 1]
    assert {part.vocal_bar for part in own} >= {16, 48, 72}
    assert any(part.music_bar == part.vocal_bar for part in own)
    assert any(part.vocal == 0 for part in parts)
