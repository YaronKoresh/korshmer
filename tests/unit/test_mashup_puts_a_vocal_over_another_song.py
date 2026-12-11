import sys

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import clip_polish, clip_stems, mashup
from korshmer.audio_processing.mashup import MashupPlan, Song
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


def _wav(path, seconds=2.0, hz=220.0, level=0.3):
    t = np.arange(int(RATE * seconds)) / RATE
    sf.write(str(path), level * np.sin(2 * np.pi * hz * t), RATE)
    return str(path)


def test_the_key_moves_the_shortest_way():
    assert mashup.key_shift(Song(120, "C"), Song(120, "D")) == 2
    assert mashup.key_shift(Song(120, "C"), Song(120, "A#")) == -2
    assert mashup.key_shift(Song(120, "A", "Minor"), Song(120, "C")) == 0


def test_half_and_double_time_count_as_close_tempos():
    assert mashup.stretch_rate(120, 124) == pytest.approx(124 / 120)
    assert mashup.stretch_rate(70, 140) == pytest.approx(1.0)
    assert mashup.stretch_rate(160, 80) == pytest.approx(1.0)


def test_the_closest_song_in_tempo_and_key_is_picked():
    vocal = Song(100, "C")
    backings = [Song(130, "F#"), Song(102, "D"), Song(101, "C")]

    index, plan = mashup.best_partner(vocal, backings)

    assert index == 2
    assert plan.semitones == 0
    assert plan.rate == pytest.approx(1.01)


def test_no_partner_is_picked_when_every_tempo_is_too_far():
    index, plan = mashup.best_partner(Song(100), [Song(150), Song(66)])

    assert index is None and plan is None


def test_the_mix_holds_both_songs_without_clipping():
    vocal = np.full((RATE, 1), 0.6, dtype=np.float32)
    music = np.full((2 * RATE, 2), 0.6, dtype=np.float32)

    out = mashup.mix_mashup(vocal, music, RATE, MashupPlan(1.0, 0, 0.0))

    assert out.shape == (2 * RATE, 2)
    assert np.max(np.abs(out)) <= mashup.PEAK_LIMIT + 1e-6
    assert out[0, 0] > out[-1, 0] > 0


def test_a_stretched_vocal_gets_shorter(tmp_path):
    vocal = np.random.default_rng(0).normal(0, 0.1, (RATE, 1))

    fitted = mashup.fitted_vocal(vocal, RATE, MashupPlan(1.25, 0, 0.0))

    assert len(fitted) == pytest.approx(RATE / 1.25, rel=0.02)


def _mashup(timeline, songs, parts, monkeypatch, tmp_path):
    made = {kind: _wav(tmp_path / f"{kind}.wav") for kind in parts}
    monkeypatch.setattr(
        clip_stems,
        "separate_clip_file",
        lambda *a, **k: list(made.items()),
    )
    monkeypatch.setattr(mashup, "song_of", lambda path: songs[path])
    said = []
    timeline.clip_edit_status.connect(said.append)
    clip = timeline.model.clips[0]
    item = timeline.piano_roll._clip_items[clip.id]
    spot = timeline.piano_roll.mapFromScene(item.sceneBoundingRect().center())
    menu = ContextMenuManager().create_piano_roll_menu(
        None, timeline.clip_menu_actions(spot)
    )
    next(a for a in menu.actions() if a.text() == "Make a Mashup").trigger()
    timeline.wait_for_clip_edits()
    QApplication.processEvents()
    return said


def _timeline(qapp):
    timeline = ArrangerTimeline()
    timeline.resize(1100, 600)
    timeline.show()
    qapp.processEvents()
    timeline.btn_snap.setChecked(False)
    timeline.model.tempo = 120.0
    return timeline


def test_a_mashup_sings_the_vocal_over_the_best_matching_song(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    singer = _wav(tmp_path / "singer.wav")
    far = _wav(tmp_path / "far.wav", hz=330.0)
    near = _wav(tmp_path / "near.wav", hz=440.0)
    vocal = timeline.add_audio_clip(singer, 0.0)
    timeline.add_audio_clip(far, 4.0)
    partner = timeline.add_audio_clip(near, 8.0)
    songs = {singer: Song(120, "C"), far: Song(150, "F#"), near: Song(121, "C")}

    said = _mashup(timeline, songs, ("vocals", "music"), monkeypatch, tmp_path)

    made = timeline.model.clips[-1]
    assert "mashup" in made.name and partner.name in made.name
    assert made.start == partner.start and not made.muted
    assert vocal.muted and partner.muted
    assert "is ready" in said[-1]

    timeline.undo()
    assert len(timeline.model.clips) == 3
    assert not any(c.muted for c in timeline.model.clips)


def test_a_lone_clip_asks_for_a_second_song(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    path = _wav(tmp_path / "singer.wav")
    timeline.add_audio_clip(path, 0.0)

    said = _mashup(
        timeline, {path: Song(120)}, ("vocals",), monkeypatch, tmp_path
    )

    assert len(timeline.model.clips) == 1
    assert "second song" in said[-1]


def test_songs_too_far_in_tempo_are_left_alone(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    singer = _wav(tmp_path / "singer.wav")
    other = _wav(tmp_path / "other.wav", hz=330.0)
    timeline.add_audio_clip(singer, 0.0)
    timeline.add_audio_clip(other, 4.0)

    said = _mashup(
        timeline,
        {singer: Song(100), other: Song(150)},
        ("vocals", "music"),
        monkeypatch,
        tmp_path,
    )

    assert len(timeline.model.clips) == 2
    assert not any(c.muted for c in timeline.model.clips)
    assert "close enough in tempo" in said[-1]
