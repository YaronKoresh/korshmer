import pytest

from korshmer.midi_generation import note_fit

C_MAJOR = note_fit.scale_classes("C", "Major")


def test_notes_move_by_the_smallest_step_that_lands_in_the_key():
    d_flat_tune = [(61, 1.0), (63, 1.0), (65, 1.0), (66, 1.0), (68, 1.0)]

    shift, pitches = note_fit.fitted_pitches(d_flat_tune, "C", "Major")

    assert shift == -1
    assert pitches == [60, 62, 64, 65, 67]


def test_notes_already_in_the_key_stay_where_they_are():
    tune = [(60, 1.0), (64, 0.5), (67, 0.5), (71, 0.25)]

    assert note_fit.fitted_pitches(tune, "C", "Major") == (
        0,
        [60, 64, 67, 71],
    )


def test_a_stray_note_goes_to_the_nearest_note_of_the_key():
    tune = [(60, 2.0), (64, 2.0), (67, 2.0), (66, 0.1)]

    _shift, pitches = note_fit.fitted_pitches(tune, "C", "Major")

    assert pitches == [60, 64, 67, 65]
    assert all(pitch % 12 in C_MAJOR for pitch in pitches)


def test_an_unknown_key_is_read_as_c_major():
    assert note_fit.scale_classes("?", "?") == C_MAJOR


def test_a_short_pattern_repeats_until_the_audio_ends():
    assert note_fit.loop_offsets(4.5, 5.9, 12.0, 2.0) == [2.0, 4.0, 6.0]


def test_the_bars_follow_the_grid_of_the_editor():
    assert note_fit.loop_offsets(0.6, 2.2, 8.5, 2.0, 0.5) == [
        pytest.approx(2.0),
        pytest.approx(4.0),
        pytest.approx(6.0),
    ]


def test_a_long_part_is_not_repeated():
    assert note_fit.loop_offsets(0.0, 7.0, 12.0, 2.0) == []
    assert note_fit.loop_offsets(0.0, 20.0, 12.0, 2.0) == []
