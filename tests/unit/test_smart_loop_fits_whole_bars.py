import pretty_midi
import pytest

from korshmer.midi_algorithms import apply_smart_loop


def _part(tempo, beats, length=0.5):
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    piano = pretty_midi.Instrument(0)
    beat = 60.0 / tempo
    for number in range(beats):
        start = number * beat
        piano.notes.append(
            pretty_midi.Note(90, 60, start, start + length * beat)
        )
    piano.pitch_bends.append(pretty_midi.PitchBend(500, 8 * beat))
    midi.instruments.append(piano)
    return midi


def _starts(midi, tempo):
    beat = 60.0 / tempo
    return [note.start / beat for note in midi.instruments[0].notes]


@pytest.mark.parametrize("length", [0.1, 0.5, 1.0])
def test_a_part_of_the_chosen_length_stays_on_the_beat(length):
    fitted = apply_smart_loop(_part(90, 16, length), 4, 90)

    assert _starts(fitted, 90) == pytest.approx(range(16))


def test_a_longer_part_fits_the_chosen_bars_on_the_beat():
    fitted = apply_smart_loop(_part(90, 32), 4, 90)

    assert _starts(fitted, 90) == pytest.approx([n / 2 for n in range(32)])


def test_a_part_of_another_tempo_fits_the_chosen_bars():
    fitted = apply_smart_loop(_part(100, 16), 4, 90)

    assert _starts(fitted, 90) == pytest.approx(range(16))


def test_bends_move_with_their_notes():
    fitted = apply_smart_loop(_part(90, 32), 4, 90)

    [bend] = fitted.instruments[0].pitch_bends
    assert bend.time == pytest.approx(fitted.instruments[0].notes[8].start)


def test_a_part_that_ends_early_is_still_stretched_to_the_end():
    fitted = apply_smart_loop(_part(90, 10, 1.0), 4, 90)

    assert fitted.get_end_time() == pytest.approx(16 * 60 / 90)
