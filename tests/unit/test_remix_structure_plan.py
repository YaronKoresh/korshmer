import numpy as np
import pytest

from korshmer.audio_processing import remix_structure as structure

BAR = 2.0
RATE = 8000


def _phrases(*spans):
    return list(spans)


def _shifts_are_whole_bars(plan):
    return all(
        piece.shift / BAR == pytest.approx(round(piece.shift / BAR))
        for piece in plan.pieces
    )


def _profile(patterns, frames=40, hop_s=0.1):
    chroma = np.zeros((12, frames * len(patterns)))
    level = np.full(frames * len(patterns), -10.0)
    for index, pattern in enumerate(patterns):
        for frame in range(frames):
            note = pattern[frame * len(pattern) // frames]
            chroma[note, index * frames + frame] = 1.0
        level[index * frames] = -60.0
    return structure.VoiceProfile(0.0, hop_s, level, chroma)


CHORUS = (0, 4, 7, 4)


def test_a_short_song_gets_an_intro_a_break_and_an_outro():
    spans = _phrases((0.2, 6.0), (6.6, 12.0), (12.5, 18.0), (19.4, 25.0))

    plan = structure.plan_structure(spans, BAR)

    assert plan.bars == structure.SHORT_BARS
    first = plan.pieces[0]
    assert first.src_from + first.shift >= 4 * BAR - structure.LEAD_S
    assert plan.break_after is not None
    shifts = [piece.shift for piece in plan.pieces]
    assert shifts == sorted(shifts) and shifts[-1] - shifts[0] == 4 * BAR
    assert _shifts_are_whole_bars(plan)
    assert plan.end_s >= plan.pieces[-1].dest_to + 4 * BAR - 1e-9


def test_the_sections_keep_every_sung_moment_in_order():
    spans = _phrases((0.7, 9.0), (9.5, 14.1), (14.9, 23.3), (24.4, 30.0))

    plan = structure.plan_structure(spans, BAR)

    pieces = plan.pieces
    assert pieces[0].src_from <= 0.7 and pieces[-1].src_to >= 30.0
    for before, after in zip(pieces, pieces[1:], strict=False):
        assert before.src_to == pytest.approx(after.src_from)
        assert after.src_from + after.shift >= before.dest_to - 1e-9
    block = structure.BLOCK_BARS * BAR
    assert plan.end_s / block == pytest.approx(round(plan.end_s / block))


def test_sections_are_cut_in_the_pauses_near_each_block():
    spans = _phrases((0.0, 7.6), (8.4, 15.7), (16.3, 24.0))

    sections = structure.song_sections(spans, 8.0)

    assert [round(end, 1) for _start, end in sections[:-1]] == [8.0, 16.0]


def test_the_section_that_comes_back_is_the_hook():
    profile = _profile([(2, 5), CHORUS, (9, 11), CHORUS, (1, 3), CHORUS])
    sections = [(4.0 * i, 4.0 * i + 4.0) for i in range(6)]

    assert structure.hook_of(sections, profile) == (1, 3, 5)


def test_without_a_repeat_the_loudest_section_is_the_hook():
    profile = _profile([(2, 5), (9, 11), (1, 3)])
    profile.level_db[40:80] = -3.0
    sections = [(4.0 * i, 4.0 * i + 4.0) for i in range(3)]

    assert structure.hook_of(sections, profile) == (1,)


def test_the_hook_is_teased_breaks_the_song_and_comes_back_at_the_end():
    patterns = [(2, 5), CHORUS, (9, 11), CHORUS, (1, 3), CHORUS]
    profile = _profile(patterns, frames=80)
    spans = [(8.0 * i + 0.2, 8.0 * i + 7.8) for i in range(6)]

    plan = structure.plan_structure(spans, BAR, profile=profile)

    teaser, *body, again = plan.pieces
    assert plan.teaser and plan.repeat and plan.break_after == 1
    assert teaser.src_from >= 8.0 - structure.LEAD_S
    assert teaser.dest_to <= body[0].src_from + body[0].shift - BAR + 1e-9
    assert body[2].shift - body[1].shift == plan.bars * BAR
    assert again.src_from == body[5].src_from
    assert again.src_from + again.shift >= body[-1].dest_to - 1e-9
    assert _shifts_are_whole_bars(plan)
    assert "hook" in structure.plan_summary(plan)


def test_the_same_singing_is_alike_and_other_singing_is_not():
    profile = _profile([CHORUS, (2, 9), CHORUS])

    same = structure.likeness(profile, (0.0, 4.0), (8.0, 12.0))
    other = structure.likeness(profile, (0.0, 4.0), (4.0, 8.0))

    assert same > structure.LIKE_MIN > other


def test_a_long_song_gets_eight_bars():
    spans = [(start, start + 3.0) for start in np.arange(0.0, 80.0, 3.8)]

    plan = structure.plan_structure(spans, BAR)

    assert plan.bars == structure.LONG_BARS
    assert plan.pieces[0].shift == pytest.approx(8 * BAR)


def test_a_song_without_a_pause_still_gets_an_intro_and_outro():
    plan = structure.plan_structure([(0.0, 20.0)], BAR)

    assert plan.break_after is None
    assert plan.pieces[0].shift > 0 and plan.end_s > plan.pieces[-1].dest_to
    assert "break" not in structure.plan_summary(plan)


def test_an_instrumental_start_already_long_enough_is_kept():
    plan = structure.plan_structure([(9.0, 20.0)], BAR)

    assert plan.pieces[0].shift == 0.0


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


def test_the_teaser_ends_where_the_singer_pauses():
    section = (8.0, 16.0)
    spans = [(8.2, 13.9), (14.3, 15.8)]

    start, end = structure._teaser(spans, section, BAR)

    assert start == pytest.approx(8.2 - structure.LEAD_S)
    assert end == pytest.approx(13.9 + structure.TAIL_S)


def test_a_phrase_too_long_to_tease_gets_no_teaser():
    section = (0.0, 20.0)
    spans = [(0.2, 19.8)]

    assert structure._teaser(spans, section, BAR) is None
