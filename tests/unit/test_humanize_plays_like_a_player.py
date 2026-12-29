from korshmer.ui.viewmodels.editor_vm import EditorModel


def _chords(seed):
    model = EditorModel()
    track = model.add_track("Keys")
    beat = 60.0 / model.tempo
    for bar in range(8):
        for pitch in (60, 64, 67):
            model.add_note(track.id, pitch, bar * beat, 0.4, velocity=90)
        model.add_note(track.id, 72, bar * beat + beat / 2, 0.2, velocity=90)
    model.humanize_notes([n.id for n in model.notes], 0.02, 12, seed=seed)
    return model, beat


def test_each_chord_moves_as_one():
    for seed in range(5):
        model, beat = _chords(seed)
        starts = {}
        for note in model.notes:
            if note.pitch in (60, 64, 67):
                starts.setdefault(round(note.start / beat), set()).add(
                    round(note.start, 9)
                )
        assert all(len(group) == 1 for group in starts.values())


def test_note_lengths_stay_the_same():
    model, _beat = _chords(3)
    assert sorted({round(n.duration, 9) for n in model.notes}) == [0.2, 0.4]


def test_notes_on_the_beat_stay_louder_than_notes_between():
    for seed in range(5):
        model, _beat = _chords(seed)
        on_beat = [n.velocity for n in model.notes if n.pitch == 60]
        between = [n.velocity for n in model.notes if n.pitch == 72]
        assert min(on_beat) >= max(between)
