import pretty_midi

from korshmer.midi import extract_rhythm


def _rhythm(*notes):
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0)
    piano.notes = [pretty_midi.Note(*note) for note in notes]
    midi.instruments.append(piano)
    return [
        (note.velocity, note.pitch, note.start, note.end)
        for note in extract_rhythm(midi).instruments[0].notes
    ]


def test_a_chord_becomes_one_hit():
    hits = _rhythm(
        (70, 60, 0.0, 0.9),
        (95, 64, 0.01, 1.0),
        (80, 67, 0.02, 0.8),
        (70, 60, 1.0, 1.9),
    )

    assert hits == [(95, 60, 0.0, 1.0), (70, 60, 1.0, 1.9)]


def test_a_held_note_makes_room_for_the_next_hit():
    hits = _rhythm((80, 48, 0.0, 2.0), (90, 72, 0.5, 1.0))

    assert hits == [(80, 60, 0.0, 0.5), (90, 60, 0.5, 1.0)]
