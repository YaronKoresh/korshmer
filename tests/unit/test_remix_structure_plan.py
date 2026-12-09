import numpy as np
import pytest

from korshmer.audio_processing import remix_structure as structure

BAR = 2.0
RATE = 8000


def _phrases(*spans):
    return list(spans)


def test_a_short_song_gets_four_bars_before_between_and_after():
    spans = _phrases((0.2, 6.0), (6.6, 12.0), (12.5, 18.0), (19.4, 25.0))

    plan = structure.plan_structure(spans, BAR)

    assert plan.bars == structure.SHORT_BARS
    assert plan.intro_s == pytest.approx(4 * BAR)
    assert 18.0 < plan.cut_at < 19.4
    assert plan.break_s >= 4 * BAR
    assert plan.break_s / BAR == pytest.approx(round(plan.break_s / BAR))
    assert plan.end_s >= 25.0 + plan.intro_s + plan.break_s + 4 * BAR - 1e-9


def test_the_quiet_parts_fill_whole_blocks_for_the_composer():
    spans = _phrases((0.7, 9.0), (9.5, 14.1), (14.9, 23.3), (24.4, 30.0))

    plan = structure.plan_structure(spans, BAR)

    block = structure.BLOCK_BARS * BAR
    first_sung = spans[0][0] + plan.intro_s
    assert first_sung >= block
    gap_from = 23.3 + plan.intro_s
    gap_to = 24.4 + plan.intro_s + plan.break_s
    quiet_block = np.ceil(gap_from / block) * block
    assert quiet_block + plan.bars * BAR <= gap_to + 1e-9
    assert plan.end_s / block == pytest.approx(round(plan.end_s / block))


def test_a_long_song_gets_eight_bars():
    spans = [(start, start + 3.0) for start in np.arange(0.0, 80.0, 3.8)]

    plan = structure.plan_structure(spans, BAR)

    assert plan.bars == structure.LONG_BARS
    assert plan.intro_s == pytest.approx(8 * BAR)


def test_a_song_without_a_pause_still_gets_an_intro_and_outro():
    plan = structure.plan_structure([(0.0, 20.0)], BAR)

    assert plan.cut_at is None and plan.break_s == 0.0
    assert plan.intro_s > 0 and plan.end_s > 20.0 + plan.intro_s
    assert "break" not in structure.plan_summary(plan)


def test_an_instrumental_start_already_long_enough_is_kept():
    plan = structure.plan_structure([(9.0, 20.0)], BAR)

    assert plan.intro_s == 0.0


def test_parts_after_the_cut_move_by_the_break_too():
    plan = structure.StructurePlan(8.0, 10.0, 6.0, 40.0)

    assert plan.moved(4.0) == 12.0
    assert plan.moved(10.0) == 24.0


def test_nothing_sung_has_no_plan():
    assert structure.plan_structure([], BAR) is None
    assert structure.plan_summary(None) == ""


def test_the_voice_is_found_between_its_pauses():
    t = np.arange(RATE * 3) / RATE
    voice = 0.4 * np.sin(2 * np.pi * 220 * t)
    voice[RATE : RATE * 2] = 0.0

    spans = structure.voiced_spans(voice, RATE)

    assert len(spans) == 2
    assert spans[0][1] == pytest.approx(1.0, abs=0.05)
    assert spans[1][0] == pytest.approx(2.0, abs=0.05)


def test_spans_are_placed_where_the_clip_plays():
    spans = [(0.5, 1.5), (3.0, 4.0), (9.0, 10.0)]

    placed = structure.placed_spans(spans, 10.0, 1.0, 4.0)

    assert placed == [(10.0, 10.5), (12.0, 13.0)]
