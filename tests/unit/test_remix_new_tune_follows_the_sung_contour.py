from korshmer.audio_processing import new_tune
from korshmer.audio_processing.new_tune import SungNote

C_MAJOR = (0, 2, 4, 5, 7, 9, 11)
LINES = (
    (57, 59, 60, 62, 64, 62, 60, 59, 57, 60),
    (60, 64, 62, 67, 65, 64, 62, 60),
    (64, 64, 62, 60, 62, 64, 64, 64),
)


def _phrase(pitches, length=20, gap=2):
    out, frame = [], 0
    for pitch in pitches:
        out.append(SungNote(frame, frame + length, pitch))
        frame += length + gap
    return out


def _steps(line, seed):
    tune = new_tune.new_pitches(_phrase(line), C_MAJOR, 0, seed, 40)
    return list(zip(line, line[1:], tune, tune[1:], strict=False))


def test_new_notes_move_the_way_the_singer_moved():
    pairs = [
        step
        for line in LINES
        for seed in range(8)
        for step in _steps(line, seed)
    ]
    against = [
        (b1, b2, a1, a2)
        for b1, b2, a1, a2 in pairs
        if (b2 - b1) * (a2 - a1) < 0
    ]
    assert len(against) <= 0.1 * len(pairs)


def test_new_notes_do_not_leap_wider_than_a_fourth_unless_sung():
    for line in LINES:
        for seed in range(8):
            for b1, b2, a1, a2 in _steps(line, seed):
                assert abs(a2 - a1) <= max(new_tune.MAX_LEAP, abs(b2 - b1))


def test_unsingable_steps_count_turns_and_wide_leaps():
    assert new_tune.unsingable_steps((60, 62, 64), (60, 62, 64)) == 0
    assert new_tune.unsingable_steps((60, 62), (62, 60)) == 1
    assert new_tune.unsingable_steps((60, 62), (60, 69)) == 1
