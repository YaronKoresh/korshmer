import os
import sys

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import (
    clip_polish,
    clip_stems,
    new_tune,
    remix_structure,
)
from korshmer.audio_processing.remix_structure import RemixChoice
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


def _remix(timeline, clip, parts, monkeypatch, tmp_path, choice=None):
    made = [(kind, _wav(tmp_path / f"{kind}.wav")) for kind in parts]
    monkeypatch.setattr(
        clip_stems, "separate_clip_file", lambda *a, **k: list(made)
    )
    monkeypatch.setattr(
        timeline, "_ask_remix_choice", lambda: choice or RemixChoice()
    )
    said, ready = [], []
    timeline.clip_edit_status.connect(said.append)
    timeline.remix_ready.connect(lambda *sent: ready.append(sent))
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
    assert [sent[0] for sent in ready] == [clips["vocals"].id]
    assert ready[0][2] is None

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
    assert [sent[0] for sent in ready] == [clip.id]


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
    timeline.remix_ready.connect(lambda *sent: ready.append(sent))
    choice = RemixChoice(style="Pop", lead=True)

    assert timeline.make_remix(clip.id, choice) is True
    assert ready == [(clip.id, choice, None)]


def test_closing_the_remix_choice_changes_nothing(qapp, tmp_path, monkeypatch):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "song.wav"), 0.0)
    monkeypatch.setattr(timeline, "_ask_remix_choice", lambda: None)
    ready = []
    timeline.remix_ready.connect(lambda *sent: ready.append(sent))

    assert timeline.make_remix(clip.id) is None
    assert ready == [] and [c.id for c in timeline.model.clips] == [clip.id]


def test_the_vocal_can_sing_a_new_tune(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "song.wav"), 0.0)
    retuned = _wav(tmp_path / "retuned.wav")
    seeds = []

    def sing(path, seed, _stop=None, _style=None, **_kw):
        seeds.append(seed)
        return retuned, new_tune.NewTune("C Major", (), (), 0.8, 3)

    monkeypatch.setattr(new_tune, "sing_new_tune_file", sing)
    choice = RemixChoice(new_tune=True)

    _said, ready = _remix(
        timeline, clip, ("vocals", "music"), monkeypatch, tmp_path, choice
    )

    vocal = next(c for c in timeline.model.clips if c.kind == "vocals")
    assert vocal.path == retuned and "tuned to new chords" in vocal.name
    assert os.path.isfile(retuned)
    assert not os.path.isfile(tmp_path / "vocals.wav")
    assert ready == [(vocal.id, choice, None)]
    _remix(timeline, vocal, ("vocals",), monkeypatch, tmp_path, choice)
    assert len(set(seeds)) == 2


def test_the_structure_adds_an_intro_a_break_and_an_outro(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "song.wav", 4.0), 0.0)
    monkeypatch.setattr(
        remix_structure,
        "file_spans",
        lambda _path: [(0.1, 1.2), (1.4, 2.2), (2.7, 3.2), (3.4, 3.9)],
    )
    monkeypatch.setattr(remix_structure, "file_profile", lambda *_a: None)
    monkeypatch.setattr(remix_structure, "SHORT_BARS", 1)
    choice = RemixChoice(structure=True)

    _said, ready = _remix(
        timeline, clip, ("vocals", "music"), monkeypatch, tmp_path, choice
    )

    plan = ready[0][2]
    assert plan.break_after is not None and len(plan.pieces) >= 2
    vocals = sorted(
        (c for c in timeline.model.clips if c.kind == "vocals"),
        key=lambda c: c.start,
    )
    music = [c for c in timeline.model.clips if c.kind == "music"]
    assert len(vocals) == len(plan.pieces) == len(music)
    assert all(c.muted for c in music)
    for vocal, piece in zip(vocals, plan.pieces, strict=True):
        assert vocal.offset == pytest.approx(max(piece.src_from, 0.0))
        assert vocal.start == pytest.approx(
            max(piece.src_from, 0.0) + piece.shift
        )
    assert vocals[0].start > 0.0
    assert ready[0][0] == vocals[0].id

    timeline.undo()
    assert [c.id for c in timeline.model.clips] == [clip.id]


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
