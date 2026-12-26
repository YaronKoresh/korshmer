import os

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.mixins.actions import editor
from korshmer.ui.widgets.arranger import track_panel
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

LONG = "A very long song name (Official Video) [Remastered 4K] " * 4


@pytest.fixture
def arranger(tmp_path):
    app = QApplication.instance() or QApplication([])
    timeline = ArrangerTimeline()
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    for name, program, pitch in (("Keys", 4, 60), ("Strings", 48, 72)):
        track = pretty_midi.Instrument(program=program, name=name)
        track.notes.append(pretty_midi.Note(90, pitch, 0.0, 0.5))
        track.notes.append(pretty_midi.Note(90, pitch + 2, 1.0, 1.5))
        midi.instruments.append(track)
    timeline.model.load_midi(midi)
    for name in ("Vocal", LONG):
        path = str(tmp_path / f"{name[:5]}.wav")
        sf.write(path, np.zeros(22050), 22050)
        timeline.model.add_clip(path, name=name)
    timeline.piano_roll.load_model()
    timeline.track_panel.refresh()
    yield timeline
    timeline.close()
    app.processEvents()


def _mix(arranger):
    midi, clips, names, chosen = arranger.mix_content()
    pitches = sorted(n.pitch for i in midi.instruments for n in i.notes)
    return pitches, [clip["name"] for clip in clips], names, chosen


def _rows(arranger, tracks=(), clips=()):
    model = arranger.model
    keys = [
        (track_panel.TRACK, t.id)
        for t in model.tracks.values()
        if t.name in tracks
    ]
    keys += [(track_panel.CLIP, c.id) for c in model.clips if c.name in clips]
    arranger.track_panel._set_selection(keys)


def test_without_a_selection_everything_is_mixed(arranger):
    pitches, clips, names, chosen = _mix(arranger)

    assert pitches == [60, 62, 72, 74]
    assert clips == ["Vocal", LONG]
    assert names == ["Keys", "Strings", "Vocal", LONG]
    assert chosen is False


def test_the_list_on_the_left_and_the_editor_choose_together(arranger):
    _rows(arranger, tracks=["Keys"])
    note = next(n for n in arranger.model.notes if n.pitch == 74)
    clip = arranger.model.clips[0]
    arranger.piano_roll._note_items[note.id].setSelected(True)
    arranger.piano_roll._clip_items[clip.id].setSelected(True)

    assert _mix(arranger) == (
        [60, 62, 74],
        ["Vocal"],
        ["Keys", "Strings", "Vocal"],
        True,
    )


def test_solo_outside_the_selection_does_not_silence_it(arranger):
    arranger.model.clips[0].solo = True
    _rows(arranger, tracks=["Strings"])
    assert _mix(arranger)[0] == [72, 74]

    next(iter(arranger.model.tracks.values())).muted = True
    _rows(arranger, tracks=["Keys"])
    assert _mix(arranger) == ([], [], [], True)


def test_a_mix_of_one_thing_gets_its_full_name(tmp_path):
    folder = str(tmp_path)
    first = editor.mix_file_path(folder, [LONG])
    assert os.path.basename(first) == f"{LONG[:200].rstrip()}.wav"
    assert os.path.basename(
        editor.mix_file_path(folder, ["What? A/B: live"])
    ) == ("What_ A_B_ live.wav")

    (tmp_path / "Vocal.wav").write_bytes(b"")
    again = editor.mix_file_path(folder, ["Vocal"])
    assert os.path.basename(again) == "Vocal (2).wav"
    many = os.path.basename(editor.mix_file_path(folder, ["a", "b"]))
    assert many.startswith("EditorMix_")


def test_the_dialog_offers_the_name_and_tells_about_the_selection(
    arranger, monkeypatch
):
    asked = []

    class Window(editor.EditorActionsMixin):
        def _song_exports_folder(self):
            return "exports"

    window = Window()
    window.arranger = arranger
    monkeypatch.setattr(
        editor.QFileDialog,
        "getSaveFileName",
        lambda _w, title, path, _f: asked.append((title, path)) or ("", ""),
    )
    _rows(arranger, clips=["Vocal"])

    window.export_editor_mix_action()

    path = os.path.join("exports", "Vocal.wav")
    assert asked == [(editor.MIX_CHOICE_TITLE, path)]


def test_a_long_clip_name_is_shortened_and_told_in_full(arranger):
    arranger.resize(1100, 600)
    arranger.show()
    QApplication.processEvents()
    short, long = (
        row.name_label for row in arranger.track_panel._shown_clip_rows()
    )

    assert long.text() == LONG
    assert long.shown_text().endswith("…")
    assert len(long.shown_text()) < 60
    assert LONG in long.toolTip()
    assert short.shown_text() == "Vocal"
    assert long.sizeHint().width() <= track_panel.CLIP_NAME_WIDTH
