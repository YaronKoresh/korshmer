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


def test_new_notes_stay_within_reach_of_the_sung_notes():
    for line in LINES:
        for seed in range(8):
            for b1, b2, a1, a2 in _steps(line, seed):
                assert abs(a1 - b1) <= new_tune.RANGE_MAX
                assert abs(a2 - b2) <= new_tune.RANGE_MAX
