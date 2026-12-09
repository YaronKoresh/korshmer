import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import clip_polish
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

RATE = 44100


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def fixed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    return tmp_path / "data"


def _click_loop(path, bpm, seconds=24):
    audio = np.zeros(int(RATE * seconds), dtype=np.float32)
    click = np.hanning(2000) * np.sin(np.arange(2000) * 0.2) * 0.4
    beat = 60.0 / bpm
    for index in range(int(seconds / beat) - 1):
        first = int(index * beat * RATE)
        audio[first : first + 2000] += click * (1.0 if index % 4 else 1.6)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, RATE)
    return str(path)


def _timeline(qapp, tempo=120.0):
    timeline = ArrangerTimeline()
    timeline.resize(1100, 600)
    timeline.show()
    qapp.processEvents()
    timeline.btn_snap.setChecked(False)
    timeline.piano_roll.set_tempo(tempo)
    return timeline


def _settle(timeline):
    for _ in range(3):
        timeline.wait_for_clip_edits()
        timeline.stretch_clips_to_tempo()
        timeline.wait_for_clip_edits()
        QApplication.processEvents()


def test_the_tempo_of_an_imported_clip_is_measured(tmp_path):
    loop = _click_loop(tmp_path / "loop.wav", 80.0)

    assert clip_polish.clip_file_tempo(loop) == pytest.approx(80.0, abs=0.5)


def test_a_clip_alone_in_the_editor_sets_the_editor_bpm(
    qapp, tmp_path, fixed_files
):
    timeline = _timeline(qapp, 120.0)
    told = []
    timeline.tempo_changed.connect(told.append)
    loop = _click_loop(tmp_path / "loop.wav", 80.0)

    clip = timeline.add_audio_clip(loop, 0.0, find_tempo=True)
    _settle(timeline)

    assert float(timeline.model.tempo) == pytest.approx(80.0, abs=0.5)
    assert told and told[-1] == pytest.approx(80.0, abs=0.5)
    clip = timeline.model.clip_by_id(clip.id)
    assert clip.path == loop and clip.duration == pytest.approx(24.0)


def test_slowing_the_editor_then_slows_the_clip_only_by_that_much(
    qapp, tmp_path, fixed_files
):
    timeline = _timeline(qapp, 120.0)
    loop = _click_loop(tmp_path / "loop.wav", 80.0)
    clip = timeline.add_audio_clip(loop, 0.0, find_tempo=True)
    _settle(timeline)
    found = float(timeline.model.tempo)

    timeline.piano_roll.set_tempo(70.0)
    _settle(timeline)

    clip = timeline.model.clip_by_id(clip.id)
    assert clip.duration == pytest.approx(24.0 * found / 70.0, rel=0.01)


def test_a_clip_added_to_a_song_follows_the_song_bpm(
    qapp, tmp_path, fixed_files
):
    timeline = _timeline(qapp, 120.0)
    timeline.model.add_note(timeline.model.first_track_id(), 60, 0.0, 0.5)
    said = []
    timeline.clip_edit_status.connect(said.append)
    loop = _click_loop(tmp_path / "loop.wav", 100.0)

    clip = timeline.add_audio_clip(loop, 0.0, find_tempo=True)
    _settle(timeline)

    assert float(timeline.model.tempo) == pytest.approx(120.0)
    clip = timeline.model.clip_by_id(clip.id)
    assert clip.path != loop
    assert clip.duration == pytest.approx(24.0 * 100.0 / 120.0, rel=0.01)
    assert any("plays at 100" in text for text in said)


def test_a_clip_without_a_beat_keeps_the_editor_as_it_was(
    qapp, tmp_path, fixed_files, monkeypatch
):
    timeline = _timeline(qapp, 120.0)
    monkeypatch.setattr(clip_polish, "clip_file_tempo", lambda _path: None)
    loop = _click_loop(tmp_path / "pad.wav", 80.0)

    clip = timeline.add_audio_clip(loop, 0.0, find_tempo=True)
    _settle(timeline)

    assert float(timeline.model.tempo) == pytest.approx(120.0)
    assert timeline.model.clip_by_id(clip.id).tempo_base is None


def test_a_dropped_file_has_its_tempo_measured(qapp, tmp_path, monkeypatch):
    timeline = _timeline(qapp, 120.0)
    asked = []
    monkeypatch.setattr(timeline, "find_clip_tempo", asked.append)

    timeline._on_audio_dropped(_click_loop(tmp_path / "loop.wav", 80.0))

    assert asked == [timeline.model.clips[0].id]
