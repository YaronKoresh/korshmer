from korshmer.audio_processing import new_tune
from korshmer.audio_processing.new_tune import SungNote

C_MAJOR = (0, 2, 4, 5, 7, 9, 11)
LINE = (60, 62, 64, 65, 67, 65, 64, 62)
FLAT = (64,) * 8


def _notes(pitches, start=0, length=20, gap=2):
    out, frame = [], start
    for pitch in pitches:
        out.append(SungNote(frame, frame + length, pitch))
        frame += length + gap
    return out


def _song(*lines, rest=100):
    notes, start = [], 0
    for line in lines:
        part = _notes(line, start=start)
        notes += part
        start = part[-1].last + rest
    return notes


def test_a_flat_sung_line_becomes_a_moving_melody():
    notes = _notes(FLAT)

    tune = new_tune.new_pitches(notes, C_MAJOR, 0, seed=2, gap_frames=40)

    assert len(set(tune)) >= 2
    assert all(abs(p - 64) <= new_tune.RANGE_MAX for p in tune)
    assert all(p % 12 in C_MAJOR for p in tune)


def test_each_style_sings_its_own_tune():
    notes = _song(LINE, LINE[::-1])

    tunes = {
        tuple(new_tune.new_pitches(notes, C_MAJOR, 0, 1, 40, style))
        for style in ("Pop", "Trap", "Reggaeton", "House")
    }

    assert len(tunes) > 1
