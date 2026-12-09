import sys

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import clip_polish, clip_stems
from korshmer.audio_processing.vocal_processing import VocalNote
from korshmer.midi_generation import sung_lead
from korshmer.ui.managers.context_menu import ContextMenuManager
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

RATE = 22050


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def edits_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    return tmp_path / "data"


def _wav(path, seconds=4.0):
    t = np.arange(int(RATE * seconds)) / RATE
    sf.write(str(path), 0.3 * np.sin(2 * np.pi * 220 * t), RATE)
    return str(path)


def _timeline(qapp):
    timeline = ArrangerTimeline()
    timeline.resize(1100, 600)
    timeline.show()
    qapp.processEvents()
    timeline.btn_snap.setChecked(False)
    timeline.model.tempo = 120.0
    return timeline


def _remix(timeline, clip, parts, monkeypatch, tmp_path):
    made = [(kind, _wav(tmp_path / f"{kind}.wav")) for kind in parts]
    monkeypatch.setattr(
        clip_stems, "separate_clip_file", lambda *a, **k: list(made)
    )
    said, ready = [], []
    timeline.clip_edit_status.connect(said.append)
    timeline.remix_ready.connect(ready.append)
    item = timeline.piano_roll._clip_items[clip.id]
    spot = timeline.piano_roll.mapFromScene(item.sceneBoundingRect().center())
    menu = ContextMenuManager().create_piano_roll_menu(
        None, timeline.clip_menu_actions(spot)
    )
    next(a for a in menu.actions() if a.text() == "Make a Remix").trigger()
    timeline.wait_for_clip_edits()
    QApplication.processEvents()
    return said, ready


def test_a_remix_keeps_the_vocal_and_mutes_the_old_backing(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "song.wav"), 1.0)

    _said, ready = _remix(
        timeline, clip, ("vocals", "music"), monkeypatch, tmp_path
    )

    clips = {c.kind: c for c in timeline.model.clips}
    assert set(clips) == {"vocals", "music"}
    assert not clips["vocals"].muted and clips["music"].muted
    assert all(c.start == 1.0 for c in clips.values())
    assert ready == [clips["vocals"].id]

    timeline.undo()
    assert [c.id for c in timeline.model.clips] == [clip.id]


def test_a_song_without_a_vocal_is_left_alone_with_a_reason(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "song.wav"), 0.0)

    said, ready = _remix(timeline, clip, ("music",), monkeypatch, tmp_path)

    assert ready == []
    assert [c.id for c in timeline.model.clips] == [clip.id]
    assert "no vocal was found" in said[-1]


def test_a_lone_voice_is_remixed_as_it_is(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    original = _wav(tmp_path / "voice.wav")
    clip = timeline.add_audio_clip(original, 0.0)

    _said, ready = _remix(timeline, clip, ("vocals",), monkeypatch, tmp_path)

    kept = timeline.model.clip_by_id(clip.id)
    assert kept.path == original and kept.kind == "vocals"
    assert ready == [clip.id]


def test_a_vocal_clip_is_remixed_without_splitting_it_again(
    qapp, tmp_path, monkeypatch
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(
        _wav(tmp_path / "voice.wav"), 0.0, kind="vocals"
    )

    def split(*_a, **_k):
        raise AssertionError("a vocal clip is not split again")

    monkeypatch.setattr(clip_stems, "separate_clip_file", split)
    ready = []
    timeline.remix_ready.connect(ready.append)

    assert timeline.make_remix(clip.id) is True
    assert ready == [clip.id]


def test_the_sung_melody_is_read_from_the_vocal(monkeypatch):
    from korshmer.audio_processing import vocal_melody

    heard = [VocalNote(0.5, 0.9, 64, velocity=80), VocalNote(1.0, 1.5, 67)]
    monkeypatch.setattr(
        vocal_melody, "transcribe_vocal_melody", lambda path: heard
    )

    assert sung_lead._transcribe("voice.wav") == (
        (0.5, 0.9, 64, 80),
        (1.0, 1.5, 67, 100),
    )
