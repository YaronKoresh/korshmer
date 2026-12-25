import pytest

from korshmer.midi_processing import AdvancedQuantizer
from korshmer.midi_processing.quantization import Note


def _quantized(start, end):
    [note] = AdvancedQuantizer(bpm=120.0).quantize_notes(
        [Note(start, end, 60, 90)], 0.25
    )
    return note


@pytest.mark.parametrize("start", [0.0, 0.01, 0.12, 0.26])
def test_a_short_note_keeps_its_length(start):
    note = _quantized(start, start + 0.05)

    assert note.start_time * 8 == pytest.approx(round(note.start_time * 8))
    assert note.end_time - note.start_time == pytest.approx(0.05)


def test_a_long_note_still_ends_on_the_grid():
    note = _quantized(0.02, 0.27)

    assert (note.start_time, note.end_time) == pytest.approx((0.0, 0.25))
