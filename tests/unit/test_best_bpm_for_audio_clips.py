import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import best_tempo, clip_polish
from korshmer.ui.widgets.arranger.timeline import (
    CLIP_BEST_TEMPO_LABEL,
    ArrangerTimeline,
)

RATE = 44100
SEMITONE = 2.0 ** (1.0 / 12.0)


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def fixed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    return tmp_path / "data"


def _click_loop(path, bpm, seconds=16):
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


def test_one_tempo_is_its_own_balance_with_semitone_steps_either_side():
    choices = best_tempo.tempo_choices([(100.0, 30.0)])

    assert choices.balanced == pytest.approx(100.0)
    assert choices.faster == pytest.approx(100.0 * SEMITONE, abs=0.5)
    assert choices.slower == pytest.approx(100.0 / SEMITONE, abs=0.5)
    assert choices.fastest == pytest.approx(100.0 * SEMITONE**2, abs=0.5)
    assert choices.slowest == pytest.approx(100.0 / SEMITONE**2, abs=0.5)
    assert not choices.natural


def test_the_balance_stretches_every_clip_by_the_same_share():
    choices = best_tempo.tempo_choices([(80.0, 10.0), (125.0, 10.0)])

    assert choices.balanced == pytest.approx(100.0, abs=0.01)
    assert 100.0 / 80.0 == pytest.approx(125.0 / 100.0)


def test_longer_clips_pull_the_balance_towards_their_tempo():
    choices = best_tempo.tempo_choices([(90.0, 90.0), (110.0, 10.0)])

    assert 90.0 < choices.balanced < 95.0


def test_half_time_and_double_time_count_as_the_same_beat():
    choices = best_tempo.tempo_choices([(70.0, 10.0), (140.0, 10.0)])

    assert choices.balanced in (pytest.approx(70.0), pytest.approx(140.0))
    assert best_tempo.same_pulse(70.0, 140.0) == pytest.approx(140.0)
    assert best_tempo.same_pulse(250.0, 128.0) == pytest.approx(125.0)


def test_no_usable_tempo_gives_no_choice():
    assert best_tempo.tempo_choices([]) is None
    assert best_tempo.tempo_choices([(None, 5.0), (0.0, 5.0)]) is None


def test_right_clicking_a_clip_offers_the_best_bpm(qapp, tmp_path):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_click_loop(tmp_path / "a.wav", 90.0))
    item = timeline.piano_roll._clip_items[clip.id]
    spot = timeline.piano_roll.mapFromScene(item.sceneBoundingRect().center())

    labels = [label for label, _run in timeline.clip_menu_actions(spot)]

    assert CLIP_BEST_TEMPO_LABEL in labels


@pytest.mark.parametrize(
    "pick, share",
    [
        (lambda c: c.balanced, 1.0),
        (lambda c: c.faster, SEMITONE),
        (lambda c: c.slower, 1.0 / SEMITONE),
        (lambda c: c.fastest, SEMITONE**2),
        (lambda c: c.slowest, 1.0 / SEMITONE**2),
    ],
)
def test_the_chosen_tempo_runs_the_editor_and_stretches_the_clips(
    qapp, tmp_path, fixed_files, pick, share
):
    timeline = _timeline(qapp, 120.0)
    first = timeline.add_audio_clip(_click_loop(tmp_path / "a.wav", 80.0))
    second = timeline.add_audio_clip(
        _click_loop(tmp_path / "b.wav", 125.0), 20.0
    )
    offered = []

    def choose(choices):
        offered.append(choices)
        return pick(choices)

    timeline.find_best_tempo(first.id, choose=choose)
    _settle(timeline)

    balanced = offered[0].balanced
    assert balanced == pytest.approx(100.0, abs=1.0)
    bpm = float(timeline.model.tempo)
    assert bpm == pytest.approx(balanced * share, abs=0.5)
    first = timeline.model.clip_by_id(first.id)
    second = timeline.model.clip_by_id(second.id)
    found_first = first.tempo_base[1]
    found_second = second.tempo_base[1]
    assert found_first == pytest.approx(80.0, abs=0.5)
    assert found_second == pytest.approx(125.0, abs=0.5)
    assert first.duration == pytest.approx(16.0 * found_first / bpm, rel=0.01)
    assert second.duration == pytest.approx(16.0 * found_second / bpm, rel=0.01)


def test_cancelling_the_choice_keeps_the_editor_tempo(
    qapp, tmp_path, fixed_files
):
    timeline = _timeline(qapp, 120.0)
    clip = timeline.add_audio_clip(_click_loop(tmp_path / "a.wav", 80.0))

    timeline.find_best_tempo(clip.id, choose=lambda _choices: None)
    _settle(timeline)

    assert float(timeline.model.tempo) == pytest.approx(120.0)
    assert timeline.model.clip_by_id(clip.id).duration == pytest.approx(16.0)


def test_a_double_time_clip_is_not_stretched_to_half_its_length(
    qapp, tmp_path, fixed_files
):
    timeline = _timeline(qapp, 120.0)
    slow = timeline.add_audio_clip(_click_loop(tmp_path / "a.wav", 70.0))
    fast = timeline.add_audio_clip(_click_loop(tmp_path / "b.wav", 140.0), 20.0)

    timeline.find_best_tempo(slow.id, choose=lambda c: c.balanced)
    _settle(timeline)

    lengths = [timeline.model.clip_by_id(c.id).duration for c in (slow, fast)]
    assert lengths[0] == pytest.approx(lengths[1], rel=0.02)
    assert 16.0 / best_tempo.MOST_STRETCH - 0.3 <= lengths[0] <= 16.3


def test_clips_without_a_beat_leave_the_editor_as_it_was(
    qapp, tmp_path, fixed_files, monkeypatch
):
    timeline = _timeline(qapp, 120.0)
    monkeypatch.setattr(clip_polish, "clip_file_tempo", lambda _path: None)
    said = []
    timeline.clip_edit_status.connect(said.append)
    clip = timeline.add_audio_clip(_click_loop(tmp_path / "pad.wav", 80.0))

    timeline.find_best_tempo(clip.id, choose=lambda c: c.balanced)
    _settle(timeline)

    assert float(timeline.model.tempo) == pytest.approx(120.0)
    assert any("no steady beat" in text for text in said)


def test_busy_playing_limits_how_fast_a_clip_can_go():
    onsets = np.arange(0.0, 20.0, 0.125)

    slowest, fastest = best_tempo.tempo_range(120.0, onsets, 20.0)

    assert fastest == pytest.approx(150.0)
    assert slowest == pytest.approx(120.0 / best_tempo.MOST_STRETCH)


def test_sparse_playing_limits_how_slow_a_clip_can_go():
    onsets = np.arange(0.0, 20.0, 0.4)

    slowest, fastest = best_tempo.tempo_range(100.0, onsets, 20.0)

    assert slowest == pytest.approx(80.0)
    assert fastest == pytest.approx(100.0 * best_tempo.MOST_STRETCH)


def test_the_beat_stays_between_the_slowest_and_fastest_beat():
    slowest, fastest = best_tempo.tempo_range(70.0, [], 20.0)
    assert slowest == pytest.approx(best_tempo.SLOWEST_BEAT_BPM)
    slowest, fastest = best_tempo.tempo_range(180.0, [], 20.0)
    assert fastest == pytest.approx(best_tempo.FASTEST_BEAT_BPM)


def test_the_balance_is_the_middle_of_the_natural_range():
    choices = best_tempo.tempo_choices([(120.0, 30.0)], [(120.0, 100.0, 150.0)])

    assert choices.balanced == pytest.approx(125.0)
    assert (choices.slowest, choices.fastest) == (100.0, 150.0)
    assert choices.faster == 138.0
    assert choices.slower == 113.0
    assert choices.natural


def test_clips_share_the_range_they_all_allow_on_the_same_beat():
    choices = best_tempo.tempo_choices(
        [(60.0, 5.0), (124.0, 20.0)],
        [(60.0, 55.0, 64.0), (124.0, 116.0, 140.0)],
    )

    assert (choices.slowest, choices.fastest) == (116.0, 128.0)
    assert choices.balanced == pytest.approx(122.0)


def test_clips_without_a_shared_range_fall_back_to_the_least_stretch():
    choices = best_tempo.tempo_choices(
        [(80.0, 10.0), (125.0, 10.0)],
        [(80.0, 76.0, 84.0), (125.0, 120.0, 130.0)],
    )

    assert choices.balanced == pytest.approx(100.0, abs=0.01)
    assert not choices.natural


def test_every_offered_tempo_is_a_whole_number():
    choices = best_tempo.tempo_choices([(123.3, 30.0)], [(123.3, 101.7, 149.2)])

    offered = (
        choices.slowest,
        choices.slower,
        choices.balanced,
        choices.faster,
        choices.fastest,
    )
    assert all(bpm == round(bpm) for bpm in offered)
    assert choices.best in offered


def test_the_best_tempo_bends_the_recording_least():
    choices = best_tempo.tempo_choices([(140.0, 30.0)], [(140.0, 100.0, 150.0)])

    assert choices.balanced == 125.0
    assert choices.best == 138.0


def test_between_equal_bends_the_best_tempo_is_nearest_a_natural_pulse():
    choices = best_tempo.tempo_choices([(80.0, 10.0), (125.0, 10.0)])

    assert choices.best == choices.fastest == 112.0
    assert 80.0 <= choices.best <= 125.0


def test_half_time_counts_as_the_same_beat_for_the_best_tempo():
    assert best_tempo.best_of((70.0, 100.0), [(140.0, 10.0)]) == 70.0


def test_the_best_tempo_is_taken_without_asking(qapp, tmp_path, fixed_files):
    timeline = _timeline(qapp, 120.0)
    clip = timeline.add_audio_clip(_click_loop(tmp_path / "a.wav", 90.0))
    said = []
    timeline.clip_edit_status.connect(said.append)

    timeline.find_best_tempo(clip.id)
    _settle(timeline)

    bpm = float(timeline.model.tempo)
    assert bpm == round(bpm)
    assert any("bends the clips least" in text for text in said)
