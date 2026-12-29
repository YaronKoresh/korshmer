import sys
import threading
import time

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication, QMessageBox

from korshmer.audio_processing import clip_polish
from korshmer.mixins.actions import editor as editor_actions
from korshmer.ui.widgets.arranger import timeline as timeline_module
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

RATE = 22050
BAR = 2.0


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture(autouse=True)
def edits_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")


def _wav(path, seconds=2.0):
    t = np.arange(int(RATE * seconds)) / RATE
    sf.write(str(path), 0.3 * np.sin(2 * np.pi * 220.0 * t), RATE)
    return str(path)


def _timeline(qapp):
    timeline = ArrangerTimeline()
    timeline.resize(1100, 600)
    timeline.show()
    qapp.processEvents()
    timeline.btn_snap.setChecked(False)
    timeline.model.tempo = 120.0
    return timeline


def _work(timeline, clip_id, label):
    clip = timeline.model.clip_by_id(clip_id)
    return timeline._start_clip_edit(
        clip_id, label, (), lambda report, cancelled: {"path": clip.path}
    )


def _staged(timeline, monkeypatch, backing=True, vocal=True):
    calls = []

    def remix(clip_id, choice=None):
        calls.append(("remix", clip_id, choice.style))
        if backing:
            track = timeline.model.add_track("Backing")
            clip = timeline.model.clip_by_id(clip_id)
            timeline.model.add_note(track.id, 60, clip.start, 0.5)
            timeline.piano_roll.load_model()
        if vocal:
            timeline.remix_ready.emit(clip_id, choice, None)
        return _work(timeline, clip_id, "remix")

    def fix(clip_id):
        calls.append(("fix", clip_id))
        return _work(timeline, clip_id, "fix")

    def tempo(clip_id, choose=None):
        calls.append(("tempo", clip_id, choose is not None))
        return _work(timeline, clip_id, "tempo")

    def mashup(clip_id, clip_ids=None):
        calls.append(("mashup", tuple(clip_ids)))
        made = timeline.model.add_clip(
            timeline.model.clip_by_id(clip_id).path, start=6.5, name="mashup"
        )
        for ident in clip_ids:
            timeline.model.clip_by_id(ident).muted = True
        timeline.piano_roll.sync_with_model()
        return _work(timeline, made.id, "mashup")

    monkeypatch.setattr(timeline, "make_remix", remix)
    monkeypatch.setattr(timeline, "fix_clip_automatically", fix)
    monkeypatch.setattr(timeline, "find_best_tempo", tempo)
    monkeypatch.setattr(timeline, "make_mashup", mashup)
    return calls


def _finish(timeline):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if not timeline.music_running() and not timeline.clip_edit_running():
            break
        time.sleep(0.01)
    QApplication.processEvents()
    assert not timeline.music_running()


def _listen(timeline):
    said, ready = [], []
    timeline.clip_edit_status.connect(said.append)
    timeline.music_ready.connect(lambda: ready.append(True))
    return said, ready


def test_one_clip_is_remixed_fixed_moved_to_the_start_and_given_its_best_bpm(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "me.wav"), 3 * BAR + 0.4)
    calls = _staged(timeline, monkeypatch)
    said, ready = _listen(timeline)

    assert timeline.make_music() is True
    _finish(timeline)

    assert calls == [
        ("remix", clip.id, "Auto"),
        ("fix", clip.id),
        ("tempo", clip.id, False),
    ]
    assert ready == [True]
    assert timeline.music_from_records is False
    assert timeline.model.clip_by_id(clip.id).start == pytest.approx(0.4)
    assert [n.start for n in timeline.model.notes] == [pytest.approx(0.4)]
    assert timeline_module.MUSIC_MASTERING in said[-1]


def test_several_songs_become_a_mashup_without_selecting_them(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    clips = [
        timeline.add_audio_clip(_wav(tmp_path / f"s{n}.wav"), 3.0 * n + 6.5)
        for n in range(3)
    ]
    timeline.piano_roll.scene.clearSelection()
    calls = _staged(timeline, monkeypatch)
    _said, ready = _listen(timeline)

    assert timeline.make_music() is True
    _finish(timeline)

    made = [c for c in timeline.model.clips if not c.muted]
    assert calls == [
        ("mashup", tuple(clip.id for clip in clips)),
        ("tempo", made[0].id, False),
    ]
    assert ready == [True]
    assert timeline.music_from_records is True
    assert [c.start for c in made] == [pytest.approx(0.5)]


def test_one_selected_song_among_several_does_not_narrow_the_mashup(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    clips = [
        timeline.add_audio_clip(_wav(tmp_path / f"s{n}.wav"), 3.0 * n)
        for n in range(3)
    ]
    timeline.piano_roll.scene.clearSelection()
    timeline.piano_roll._clip_items[clips[2].id].setSelected(True)
    calls = _staged(timeline, monkeypatch)

    timeline.make_music()
    _finish(timeline)

    assert [call[0] for call in calls] == ["mashup", "tempo"]
    assert set(calls[0][1]) == {clip.id for clip in clips}


def test_only_the_selected_songs_are_mashed_up(qapp, tmp_path, monkeypatch):
    timeline = _timeline(qapp)
    clips = [
        timeline.add_audio_clip(_wav(tmp_path / f"s{n}.wav"), 3.0 * n)
        for n in range(3)
    ]
    timeline.piano_roll.scene.clearSelection()
    for clip in clips[1:]:
        timeline.piano_roll._clip_items[clip.id].setSelected(True)
    calls = _staged(timeline, monkeypatch)

    timeline.make_music()
    _finish(timeline)

    mashups = [call for call in calls if call[0] == "mashup"]
    assert [set(call[1]) for call in mashups] == [{clips[1].id, clips[2].id}]


def test_it_stops_when_no_music_could_be_made_for_the_clip(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    timeline.add_audio_clip(_wav(tmp_path / "noise.wav"), 0.0)
    calls = _staged(timeline, monkeypatch, backing=False, vocal=False)
    said, ready = _listen(timeline)

    timeline.make_music()
    _finish(timeline)

    assert [call[0] for call in calls] == ["remix"]
    assert ready == []
    assert timeline_module.MUSIC_NO_BACKING in said[-1]
    assert timeline_module.MUSIC_STOPPED in said[-1]


def test_a_step_waits_for_the_result_of_the_step_before_it(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    timeline.add_audio_clip(_wav(tmp_path / "noise.wav"), 0.0)
    _staged(timeline, monkeypatch, backing=False, vocal=False)
    remix = timeline.make_remix

    def quick(clip_id, choice=None):
        worker = remix(clip_id, choice)
        worker.wait()
        return worker

    monkeypatch.setattr(timeline, "make_remix", quick)
    said, _ready = _listen(timeline)

    timeline.make_music()
    _finish(timeline)

    assert timeline_module.MUSIC_NO_BACKING in said[-1]
    assert timeline_module.MUSIC_STOPPED in said[-1]


def test_a_failing_step_stops_the_rest(qapp, tmp_path, monkeypatch):
    timeline = _timeline(qapp)
    timeline.add_audio_clip(_wav(tmp_path / "me.wav"), 0.0)
    calls = _staged(timeline, monkeypatch)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)

    def broken(clip_id):
        calls.append(("fix", clip_id))

        def job(report, cancelled):
            raise RuntimeError("no disk space")

        return timeline._start_clip_edit(clip_id, "fix", (), job)

    monkeypatch.setattr(timeline, "fix_clip_automatically", broken)
    _said, ready = _listen(timeline)

    timeline.make_music()
    _finish(timeline)

    assert [call[0] for call in calls] == ["remix", "fix"]
    assert ready == []


def test_an_empty_editor_asks_for_a_recording_or_a_song(qapp):
    timeline = _timeline(qapp)
    said, ready = _listen(timeline)

    assert timeline.make_music() is False

    assert timeline_module.MUSIC_NO_CLIP in said[-1]
    assert ready == []


def test_make_music_is_a_button_and_not_a_clip_action(qapp, tmp_path):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "me.wav"), 0.0)

    labels = [label for label, _run in timeline.clip_actions(clip.id)]

    assert "Make Music" not in labels
    assert not {"Make a Remix", "Make a Mashup"} & set(labels)
    assert "Fix Clip Automatically" in labels
    assert timeline.btn_make_music.isVisible()
    assert timeline.btn_make_music.toolTip() == timeline_module.MAKE_MUSIC_TIP


class _Window(editor_actions.EditorActionsMixin):
    def __init__(self, folder, pm, clips):
        self.folder, self.pm, self.clips = folder, pm, clips
        self.rendered, self.mastered, self.asked = [], [], []
        self.records = False

    def _editor(self):
        clips = self.clips
        return type(
            "Editor",
            (),
            {
                "get_audio_clips": lambda self: clips,
                "music_from_records": self.records,
            },
        )()

    def _editor_midi(self):
        return self.pm

    def _song_exports_folder(self):
        return str(self.folder)

    def _render_editor_mix(self, pm, clips, save_path, on_done, on_fail):
        self.rendered.append(save_path)
        on_done(save_path)

    def _run_action(self, action, path, **options):
        self.mastered.append((action.__name__, path, options["success_msg"]))
        self.asked.append(options)


def test_the_finished_song_is_rendered_to_exports_and_mastered(tmp_path):
    pm = pretty_midi.PrettyMIDI()
    lead = pretty_midi.Instrument(program=0)
    lead.notes.append(pretty_midi.Note(90, 60, 0.0, 1.0))
    pm.instruments.append(lead)
    window = _Window(tmp_path, pm, [])

    path = window.master_editor_music()

    assert path.startswith(str(tmp_path)) and path.endswith(".wav")
    assert window.rendered == [path]
    assert window.mastered == [
        ("process_smart_mastering_file", path, editor_actions.MUSIC_READY)
    ]


def test_a_mashup_of_finished_songs_is_mastered_gently(tmp_path):
    from korshmer.audio_processing.smart_mastering import FINISHED_RECORDS

    window = _Window(tmp_path, pretty_midi.PrettyMIDI(), [object()])
    window.master_editor_music()
    window.records = True
    window.master_editor_music()

    usual, gentle = window.asked
    assert "target_lufs" not in usual
    assert FINISHED_RECORDS.items() <= gentle.items()


def test_an_empty_editor_is_not_rendered(tmp_path):
    window = _Window(tmp_path, pretty_midi.PrettyMIDI(), [])

    assert window.master_editor_music() is None
    assert window.rendered == []


def _own_notes(timeline, pitches, starts):
    track = timeline.model.add_track("Mine")
    notes = [
        timeline.model.add_note(track.id, pitch, start, 0.5)
        for pitch, start in zip(pitches, starts, strict=True)
    ]
    timeline.piano_roll.load_model()
    return track, [note.id for note in notes]


def _hears(monkeypatch, root, scale):
    from korshmer.audio_processing import stem_session

    monkeypatch.setattr(
        stem_session, "detect_session_key", lambda path: (root, scale)
    )


def test_the_button_shows_its_name_as_plain_text(qapp):
    timeline = _timeline(qapp)

    assert timeline.btn_make_music.text() == "Make Music"


def test_notes_in_another_key_follow_the_key_of_the_recording(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    timeline.add_audio_clip(_wav(tmp_path / "me.wav", 8.0), 0.0)
    _track, mine = _own_notes(
        timeline, [61, 63, 65, 66, 68, 70, 72, 73], np.arange(8.0)
    )
    _hears(monkeypatch, "C", "Major")
    calls = _staged(timeline, monkeypatch)
    said, ready = _listen(timeline)

    assert timeline.make_music() is True
    _finish(timeline)

    notes = timeline.model.notes_by_id()
    assert [notes[ident].pitch for ident in mine] == [
        60,
        62,
        64,
        65,
        67,
        69,
        71,
        72,
    ]
    assert [call[0] for call in calls] == ["remix", "fix", "tempo"]
    assert ready == [True]
    assert any(timeline_module.MUSIC_NOTES_KEY in text for text in said)


def test_a_short_pattern_of_notes_repeats_until_the_recording_ends(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    timeline.add_audio_clip(_wav(tmp_path / "me.wav", 8.0), 0.0)
    track, _mine = _own_notes(timeline, [60, 64], [0.0, 1.0])
    _hears(monkeypatch, "C", "Major")
    _staged(timeline, monkeypatch, backing=True)

    timeline.make_music()
    _finish(timeline)

    played = sorted(
        (note.start, note.pitch)
        for note in timeline.model.notes
        if note.track_id == track.id
    )
    assert played == [
        (pytest.approx(float(beat)), 60 if beat % 2 == 0 else 64)
        for beat in range(8)
    ]


def test_notes_after_the_end_of_the_recording_are_left_out(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    timeline.add_audio_clip(_wav(tmp_path / "me.wav", 8.0), 0.0)
    track, _mine = _own_notes(
        timeline, [60, 62, 64, 65, 67], [0.0, 2.0, 4.0, 6.0, 12.0]
    )
    _hears(monkeypatch, "C", "Major")
    _staged(timeline, monkeypatch)

    timeline.make_music()
    _finish(timeline)

    starts = sorted(
        note.start for note in timeline.model.notes if note.track_id == track.id
    )
    assert starts == [pytest.approx(s) for s in (0.0, 2.0, 4.0, 6.0)]


def test_drum_notes_keep_their_pitch(qapp, tmp_path, monkeypatch):
    timeline = _timeline(qapp)
    timeline.add_audio_clip(_wav(tmp_path / "me.wav", 8.0), 0.0)
    track, mine = _own_notes(timeline, [37, 39, 37, 39], np.arange(4.0) * 2)
    track.is_drum = True
    _hears(monkeypatch, "C", "Major")
    _staged(timeline, monkeypatch)

    timeline.make_music()
    _finish(timeline)

    notes = timeline.model.notes_by_id()
    assert [notes[ident].pitch for ident in mine] == [37, 39, 37, 39]


def test_notes_follow_the_key_and_tempo_of_a_mashup(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    clips = [
        timeline.add_audio_clip(_wav(tmp_path / f"s{n}.wav", 8.0), 0.0)
        for n in range(2)
    ]
    timeline.piano_roll.scene.clearSelection()
    _track, mine = _own_notes(
        timeline, [61, 63, 65, 66, 68, 70, 72, 73], np.arange(8.0)
    )
    _hears(monkeypatch, "C", "Major")
    calls = _staged(timeline, monkeypatch)
    _said, ready = _listen(timeline)

    timeline.make_music()
    _finish(timeline)

    made = [c for c in timeline.model.clips if not c.muted]
    notes = timeline.model.notes_by_id()
    assert calls == [
        ("mashup", tuple(clip.id for clip in clips)),
        ("tempo", made[0].id, False),
    ]
    assert [notes[ident].pitch % 12 for ident in mine] == [
        0,
        2,
        4,
        5,
        7,
        9,
        11,
        0,
    ]
    assert ready == [True]


def test_make_music_finishes_after_the_clips_follow_the_new_tempo(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    timeline.add_audio_clip(_wav(tmp_path / "me.wav"), 3 * BAR + 0.4)
    _staged(timeline, monkeypatch)
    tempo_done = threading.Event()

    def follow(path, _recorded, _bpm):
        tempo_done.wait(5)
        return path, 2.0

    monkeypatch.setattr(clip_polish, "follow_tempo_file", follow)

    def tempo(clip_id, choose=None):
        clip = timeline.model.clip_by_id(clip_id)
        clip.tempo_base = (clip.path, 110.0)
        worker = _work(timeline, clip_id, "tempo")
        worker.edit_ready.connect(lambda *_: timeline.stretch_clips_to_tempo())
        worker.finished.connect(tempo_done.set)
        return worker

    monkeypatch.setattr(timeline, "find_best_tempo", tempo)
    _said, ready = _listen(timeline)

    assert timeline.make_music() is True
    _finish(timeline)
    assert ready == [True]


def _voices(timeline, tmp_path, monkeypatch, why="music"):
    clips = [
        timeline.add_audio_clip(
            _wav(tmp_path / f"v{n}.wav", 1.5 + 2 * n), 9.0 * n + 4.3
        )
        for n in range(3)
    ]
    calls = _staged(timeline, monkeypatch)

    def mashup(clip_id, clip_ids=None):
        calls.append(("mashup", tuple(clip_ids)))
        return timeline._start_clip_edit(
            clip_id,
            "mashup",
            (),
            lambda report, cancelled: {"mashup": None, "made": [], "why": why},
        )

    monkeypatch.setattr(timeline, "make_mashup", mashup)
    monkeypatch.setattr(
        timeline,
        "_music_key",
        lambda: calls.append(("key", timeline._music["clip"])) or True,
    )
    return clips, calls


@pytest.mark.parametrize("notes", [True, False])
def test_recordings_without_music_play_in_turn_over_a_backing(
    qapp, tmp_path, monkeypatch, notes
):
    timeline = _timeline(qapp)
    clips, calls = _voices(timeline, tmp_path, monkeypatch)
    if notes:
        track = timeline.model.add_track("Mine")
        timeline.model.add_note(track.id, 60, 4.0, 1.0)
        timeline.piano_roll.load_model()
    said, ready = _listen(timeline)

    timeline.make_music()
    _finish(timeline)

    starts = [timeline.model.clip_by_id(clip.id).start for clip in clips]
    assert starts == pytest.approx([0.0, BAR, 3 * BAR])
    assert [call for call in calls if call[0] == "fix"] == [
        ("fix", clip.id) for clip in clips
    ]
    assert (("remix", clips[2].id, "Auto") in calls) is not notes
    assert ("key", clips[2].id) in calls
    assert max(note.start for note in timeline.model.notes) >= 3 * BAR
    assert ready == [True]
    assert timeline.music_from_records is False
    assert any(timeline_module.MUSIC_IN_TURN in line for line in said)


def test_songs_that_cannot_be_joined_say_why(qapp, tmp_path, monkeypatch):
    timeline = _timeline(qapp)
    clips, _calls = _voices(timeline, tmp_path, monkeypatch, why="tempo")
    said, ready = _listen(timeline)

    timeline.make_music()
    _finish(timeline)

    assert ready == []
    assert timeline_module.MASHUP_PROBLEMS["tempo"] in said[-1]
    assert timeline_module.MUSIC_STOPPED in said[-1]
    kept = [timeline.model.clip_by_id(clip.id).start for clip in clips]
    assert kept == pytest.approx([4.3, 13.3, 22.3])
