import pretty_midi

from korshmer import track_processor
from korshmer.key_finding import key_for_choice

A_SHARP_MINOR = [70, 72, 73, 75, 77, 78, 80]


def _notes(pitches, repeats=4):
    notes = []
    time = 0.0
    for _ in range(repeats):
        for pitch in pitches:
            notes.append(pretty_midi.Note(90, pitch, time, time + 0.4))
            time += 0.5
    notes.append(pretty_midi.Note(90, 46, 0.0, time))
    notes.append(pretty_midi.Note(90, 70, time, time + 2.0))
    return notes


def _midi(notes, drum=False):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0, is_drum=drum)
    inst.notes = list(notes)
    midi.instruments.append(inst)
    return midi


def test_a_chosen_scale_takes_its_root_from_the_notes():
    assert key_for_choice(_notes(A_SHARP_MINOR), scale="Minor") == (10, "Minor")


def test_a_chosen_root_keeps_its_root():
    root, _mode = key_for_choice(_notes(A_SHARP_MINOR), root=1)
    assert root == 1


def test_song_key_follows_the_notes_not_the_audio_guess():
    tmp = [("x.mid", _midi(_notes(A_SHARP_MINOR)), False, "x.wav")]

    found = track_processor._key_of_notes(tmp, "Auto", "Minor", 3, "Major")

    assert found == (10, "Minor")


def test_song_key_keeps_the_audio_guess_with_too_few_notes():
    tmp = [("x.mid", _midi(_notes([70], repeats=1)), False, "x.wav")]

    found = track_processor._key_of_notes(
        tmp, "Auto", "Auto (Detect)", 3, "Major"
    )

    assert found == (3, "Major")


def test_drum_parts_do_not_vote_on_the_key():
    tmp = [("d.mid", _midi(_notes(range(36, 60)), drum=True), True, "d.wav")]

    found = track_processor._key_of_notes(
        tmp, "Auto", "Auto (Detect)", 3, "Major"
    )

    assert found == (3, "Major")
