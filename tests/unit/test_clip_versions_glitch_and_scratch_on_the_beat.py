import os
import sys

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import clip_polish, clip_versions
from korshmer.audio_processing.clip_polish import ClipAudio, ClipFixCancelled
from korshmer.ui.managers.context_menu import ContextMenuManager
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

RATE = 44100
BEAT = 0.5
BAR = 4 * BEAT


def beats_at(seconds):
    return seconds / BEAT


def _loop(path, bars=8, rate=RATE):
    time = np.arange(int(rate * BAR * bars)) / rate
    audio = 0.2 * np.sin(2 * np.pi * 220 * time)
    hit = 0.6 * np.hanning(3000) * np.sin(np.arange(3000) * 0.15)
    for beat in range(4 * bars):
        first = int(beat * BEAT * rate)
        audio[first : first + 3000] += hit
    audio = audio.astype(np.float32)
    sf.write(str(path), audio, rate, subtype="FLOAT")
    return str(path), audio


def _version(path, style, seed=3, folder=None, **clip):
    return clip_versions.make_version(
        ClipAudio(path, **clip), style, beats_at, 4, seed, folder=folder
    )


def _changed(before, after):
    return np.where(np.abs(after - before) > 1e-4)[0]


@pytest.mark.parametrize("style", clip_versions.STYLES)
def test_a_version_changes_only_the_spots_it_plans_and_keeps_the_original(
    tmp_path, style
):
    path, before = _loop(tmp_path / "loop.wav")

    result = _version(path, style, folder=tmp_path / "out")

    after, rate = sf.read(result["path"])
    assert rate == RATE and after.shape == before.shape
    assert result["path"] != path and result["made"] == [result["path"]]
    assert np.array_equal(sf.read(path, dtype="float32")[0], before)
    planned = np.zeros(before.shape[0], dtype=bool)
    for _kind, first, last in result["events"]:
        planned[first:last] = True
    changed = _changed(before, after)
    assert changed.size and planned[changed].all()
    assert np.abs(after).max() <= np.abs(before).max() + 1e-4


def test_glitches_fall_on_the_beat_and_fill_the_ends_of_phrases(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    events = _version(path, "glitch", folder=tmp_path)["events"]

    sixteenth = BEAT / 4 * RATE
    for _kind, first, _last in events:
        assert first / sixteenth == pytest.approx(
            round(first / sixteenth), abs=0.01
        )
    ends = {round(last / RATE, 3) for _kind, _first, last in events}
    assert {4.0, 8.0, 12.0, 16.0} <= ends
    phrase_ends = [e for e in events if round(e[2] / RATE, 3) in (8.0, 16.0)]
    assert all(
        kind in ("roll", "tape_stop", "reverse")
        for kind, first, last in phrase_ends
        if last - first == int(BEAT * RATE)
    )


def test_scratches_are_cut_in_on_the_last_beats_of_each_phrase(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    events = _version(path, "scratch", folder=tmp_path)["events"]

    spans = [(round(a / RATE, 3), round(b / RATE, 3)) for _f, a, b in events]
    assert (7.0, 7.5) in spans and (7.5, 8.0) in spans
    assert (15.0, 15.5) in spans and (15.5, 16.0) in spans
    assert (3.5, 4.0) in spans and (11.5, 12.0) in spans
    assert (
        dict(zip(spans, (f for f, _a, _b in events), strict=True))[(3.5, 4.0)]
        == "chirp"
    )


def test_a_scratch_moves_the_record_forward_and_back_again():
    length = 22050
    cycle = length // 2
    flat = np.ones((RATE, 1), dtype=np.float32)
    ramp = (np.arange(RATE, dtype=np.float32) / RATE)[:, None]

    gain = clip_versions.scratch_piece(flat, 1000, length, RATE, "baby")[:, 0]
    heard = clip_versions.scratch_piece(ramp, 1000, length, RATE, "baby")[:, 0]

    loud = gain > 0.2
    where = np.where(loud, heard / np.where(loud, gain, 1.0), np.nan)
    forward = where[: cycle // 2][loud[: cycle // 2]]
    back = where[cycle // 2 : cycle][loud[cycle // 2 : cycle]]
    assert np.all(np.diff(forward) >= -1e-6)
    assert np.all(np.diff(back) <= 1e-6)
    assert back[-1] < forward[-1]


def test_the_chirp_closes_the_fader_on_the_way_back():
    flat = np.ones((RATE, 1), dtype=np.float32)

    gain = clip_versions.scratch_piece(flat, 0, 22050, RATE, "chirp")[:, 0]

    cycle = 22050 // 2
    assert gain[int(0.25 * cycle)] > 0.5
    assert gain[int(0.75 * cycle)] == pytest.approx(0.0, abs=1e-6)


def test_the_same_take_repeats_and_another_take_differs(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    first = _version(path, "glitch", seed=11, folder=tmp_path / "a")
    again = _version(path, "glitch", seed=11, folder=tmp_path / "b")
    others = [
        _version(path, "glitch", seed=seed, folder=tmp_path / f"s{seed}")
        for seed in range(1, 6)
    ]

    assert first["events"] == again["events"]
    assert np.array_equal(sf.read(first["path"])[0], sf.read(again["path"])[0])
    assert any(other["events"] != first["events"] for other in others)


def test_takes_get_their_own_seed():
    seeds = {
        clip_versions.version_seed("song.wav", "glitch", take)
        for take in range(1, 6)
    }

    assert len(seeds) == 5


def test_only_the_kept_part_of_a_cut_clip_is_changed(tmp_path):
    path, before = _loop(tmp_path / "loop.wav")

    result = _version(
        path, "glitch", folder=tmp_path, start=10.0, offset=3.0, duration=8.0
    )

    changed = _changed(before, sf.read(result["path"])[0])
    assert changed.min() >= 3.0 * RATE and changed.max() < 11.0 * RATE


def test_a_tempo_map_that_takes_one_time_at_a_time_still_works(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    result = clip_versions.make_version(
        ClipAudio(path),
        "glitch",
        lambda s: float(s) / BEAT,
        4,
        3,
        folder=tmp_path,
    )

    assert (
        result["events"] == _version(path, "glitch", folder=tmp_path)["events"]
    )


def test_a_clip_shorter_than_a_bar_is_left_as_it_was(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav", bars=8)

    result = _version(path, "scratch", folder=tmp_path, duration=1.5)

    assert result["path"] == path
    assert result["summary"] == clip_versions.SHORT_SUMMARY
    assert os.listdir(tmp_path) == ["loop.wav"]


def test_a_silent_clip_is_left_as_it_was(tmp_path):
    path = str(tmp_path / "quiet.wav")
    sf.write(path, np.zeros(RATE * 8, dtype=np.float32), RATE)

    result = _version(path, "glitch", folder=tmp_path)

    assert result["path"] == path
    assert result["summary"] == clip_versions.SILENT_SUMMARY


def test_a_cancelled_version_writes_nothing(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")
    folder = tmp_path / "out"

    with pytest.raises(ClipFixCancelled):
        clip_versions.make_version(
            ClipAudio(path),
            "scratch",
            beats_at,
            4,
            3,
            cancelled=lambda: True,
            folder=folder,
        )

    assert not folder.exists() or not os.listdir(folder)


def test_a_version_of_a_version_does_not_pile_up_names(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")
    first = _version(path, "glitch", folder=tmp_path)

    second = _version(first["path"], "scratch", folder=tmp_path)

    name = os.path.basename(second["path"])
    assert name.startswith("loop_scratch3_") and "glitch" not in name


def test_an_unknown_style_is_refused(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    with pytest.raises(ValueError):
        _version(path, "chopped")


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def edits_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    return tmp_path / "data"


def _timeline(qapp):
    timeline = ArrangerTimeline()
    timeline.resize(1100, 600)
    timeline.show()
    qapp.processEvents()
    timeline.btn_snap.setChecked(False)
    timeline.btn_even_bpm.setChecked(False)
    timeline.model.tempo = 120.0
    return timeline


def _menu(timeline, clip):
    item = timeline.piano_roll._clip_items[clip.id]
    spot = timeline.piano_roll.mapFromScene(item.sceneBoundingRect().center())
    actions = timeline.clip_menu_actions(spot)
    return ContextMenuManager().create_piano_roll_menu(None, actions)


def _choose(timeline, clip, label):
    said = []
    timeline.clip_edit_status.connect(said.append)
    menu = _menu(timeline, clip)
    next(a for a in menu.actions() if a.text() == label).trigger()
    timeline.wait_for_clip_edits()
    QApplication.processEvents()
    return said


def test_right_clicking_a_clip_offers_glitch_and_scratch_versions(
    qapp, tmp_path
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_loop(tmp_path / "loop.wav")[0], 0.0)

    menu = _menu(timeline, clip)
    labels = [action.text() for action in menu.actions()]

    assert "Make a Glitch Version" in labels
    assert "Make a Scratch Version" in labels
    assert labels.index("Make a Glitch Version") > labels.index(
        "Fix Clip Automatically"
    )


def test_a_glitch_version_replaces_the_clip_in_one_undo_step(
    qapp, tmp_path, edits_folder
):
    timeline = _timeline(qapp)
    original, _before = _loop(tmp_path / "loop.wav")
    clip = timeline.add_audio_clip(original, 0.0)

    said = _choose(timeline, clip, "Make a Glitch Version")

    made = timeline.model.clip_by_id(clip.id)
    assert made.path != original and os.path.isfile(made.path)
    assert made.start == 0.0
    assert "glitches were added on the beat" in said[-1]

    timeline.undo()
    assert timeline.model.clip_by_id(clip.id).path == original


def test_running_a_version_again_gives_another_take(
    qapp, tmp_path, edits_folder
):
    timeline = _timeline(qapp)
    original, _before = _loop(tmp_path / "loop.wav")
    clip = timeline.add_audio_clip(original, 0.0)

    _choose(timeline, clip, "Make a Scratch Version")
    first = timeline.model.clip_by_id(clip.id).path
    timeline.undo()
    said = _choose(timeline, clip, "Make a Scratch Version")
    second = timeline.model.clip_by_id(clip.id).path

    assert first != original and second != original and first != second
    assert "scratches were cut in on the beat" in said[-1]


def test_a_clip_too_short_for_a_version_is_left_alone_with_a_reason(
    qapp, tmp_path, edits_folder
):
    timeline = _timeline(qapp)
    short = str(tmp_path / "short.wav")
    sf.write(short, 0.3 * np.ones(int(RATE * 1.2), dtype=np.float32), RATE)
    clip = timeline.add_audio_clip(short, 0.0)

    said = _choose(timeline, clip, "Make a Glitch Version")

    assert timeline.model.clip_by_id(clip.id).path == short
    assert "nothing changed" in said[-1] and "shorter than one bar" in said[-1]
