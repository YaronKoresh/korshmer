from korshmer.audio_processing.new_tune import SungNote, fitting_pitches
from korshmer.midi_generation.remix_harmony import RemixHarmony, rooted

C_MAJOR = {0, 2, 4, 5, 7, 9, 11}
HOP_S = 0.01


def _line(pitches, frames=60):
    return [
        SungNote(i * frames, i * frames + frames - 5, p)
        for i, p in enumerate(pitches)
    ]


def _chords(seconds):
    return (0, 4, 7) if seconds < 2.0 else (7, 11, 2)


def test_autotune_moves_each_note_to_the_nearest_scale_note():
    notes = _line([60, 61, 63, 66, 68])

    out = fitting_pitches(notes, C_MAJOR, _chords, 1, HOP_S, wander=False)

    assert out == [60, 60, 64, 67, 67]


def test_a_new_tune_stays_in_the_scale_and_near_the_singer():
    sung = [60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 61, 63, 66]
    notes = _line(sung)

    for seed in range(20):
        out = fitting_pitches(notes, C_MAJOR, _chords, seed, HOP_S)

        assert all(p % 12 in C_MAJOR for p in out)
        assert all(abs(p - s) <= 2 for p, s in zip(out, sung, strict=True))


def test_a_tie_goes_to_the_tone_of_the_chord():
    notes = _line([61, 61, 61, 61])

    out = fitting_pitches(notes, C_MAJOR, _chords, 1, HOP_S, wander=False)

    assert out == [60, 60, 60, 62]


def test_long_notes_land_on_a_tone_of_the_chord_under_them():
    notes = _line([60, 64, 67, 72, 71, 67, 62, 59], frames=80)

    out = fitting_pitches(notes, C_MAJOR, _chords, 7, HOP_S)

    for note, pitch in zip(notes, out, strict=True):
        assert pitch % 12 in _chords(note.first * HOP_S)


def test_a_new_tune_keeps_the_rise_and_fall_of_the_sung_line():
    sung = [57, 60, 64, 67, 64, 60, 57, 60, 64, 67]
    notes = _line(sung, frames=40)

    for seed in range(10):
        out = fitting_pitches(notes, C_MAJOR, _chords, seed, HOP_S)
        for i in range(1, len(sung)):
            if sung[i] > sung[i - 1]:
                assert out[i] > out[i - 1]
            elif sung[i] < sung[i - 1]:
                assert out[i] < out[i - 1]


def test_the_backing_chords_are_found_bar_by_bar():
    harmony = RemixHarmony(
        "A", "Minor", 120.0, 0.5, (rooted({9, 0, 4}), rooted({7, 11, 2}))
    )

    assert harmony.key == "A Minor"
    assert harmony.pitches == frozenset({9, 11, 0, 2, 4, 5, 7})
    assert harmony.chord_at(0.4) is None
    assert harmony.chord_at(1.0) == (9, 0, 4)
    assert harmony.chord_at(2.6) == (7, 11, 2)
    assert harmony.chord_at(4.6) is None


def test_the_remix_keeps_the_backing_the_new_tune_was_fitted_to():
    from korshmer.mixins.actions.editor import EditorActionsMixin

    harmony = RemixHarmony("C", "Major", 120.0, 0.0, ((0, 4, 7),), object())

    assert EditorActionsMixin._harmony_fits(harmony, None, 120.0)
    assert not EditorActionsMixin._harmony_fits(harmony, object(), 120.0)
    assert not EditorActionsMixin._harmony_fits(harmony, None, 100.0)
    assert not EditorActionsMixin._harmony_fits(None, None, 120.0)


def _split_in_half(monkeypatch, seen):
    import numpy as np

    from korshmer.audio_processing import mdx_vocals

    monkeypatch.setattr(
        mdx_vocals, "ensure_mdx_model", lambda **_kw: "karaoke.onnx"
    )

    def split(vocal, rate, model, **_kw):
        seen.append((vocal.shape[0], rate, model))
        half = np.asarray(vocal, dtype=np.float32) * 0.5
        return half, half

    monkeypatch.setattr(mdx_vocals, "split_lead", split)


def test_only_the_lead_voice_is_retuned_and_the_backing_voices_return(
    monkeypatch,
):
    import numpy as np

    from korshmer.audio_processing import new_tune

    seen = []
    _split_in_half(monkeypatch, seen)
    for shape, rate in (((44100, 2), 44100), ((22050, 1), 22050)):
        data = np.random.default_rng(0).normal(0, 0.1, shape).astype("f4")

        lead, behind = new_tune.lead_and_backing(data, rate)

        assert lead.shape == behind.shape == data.shape
        assert np.allclose(lead + behind, data, atol=1e-5)
    assert [(channels, rate) for channels, rate, _m in seen] == [
        (2, 44100),
        (2, 44100),
    ]


def test_without_the_voice_model_the_whole_vocal_is_retuned(monkeypatch):
    import numpy as np

    from korshmer.audio_processing import mdx_vocals, new_tune

    monkeypatch.setattr(mdx_vocals, "ensure_mdx_model", lambda **_kw: None)
    data = np.ones((100, 2), dtype=np.float32)

    lead, behind = new_tune.lead_and_backing(data, 44100)

    assert behind is None and np.array_equal(lead, data)


def _sung_bars(pitches, bpm=120.0):
    import pretty_midi

    from korshmer.midi_generation.sung_lead import SUNG_LEAD_NAME

    bar = 240.0 / bpm
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    lead = pretty_midi.Instrument(program=52, name=SUNG_LEAD_NAME)
    for index, line in enumerate(pitches):
        step = bar / len(line)
        for k, pitch in enumerate(line):
            start = index * bar + k * step
            lead.notes.append(pretty_midi.Note(90, pitch, start, start + step))
    pm.instruments.append(lead)
    return pm


def test_new_chords_hold_most_of_what_is_sung_over_them():
    import random

    from korshmer.midi_generation.remix_harmony import _triad, fresh_progression

    major = [0, 2, 4, 5, 7, 9, 11]
    lines = [
        [60, 64, 67, 64],
        [62, 65, 69, 65],
        [64, 67, 71, 67],
        [60, 64, 67, 72],
    ]
    pm = _sung_bars(lines)
    seen = set()
    for seed in range(12):
        degrees = fresh_progression(
            pm, 120.0, 0, major, 0.0, random.Random(seed)
        )
        seen.add(degrees)
        for line, degree in zip(lines, degrees, strict=False):
            triad = _triad(0, major, degree)
            held = sum(p % 12 in triad for p in line)
            assert held >= len(line) / 2
            assert (triad[2] - triad[0]) % 12 == 7
    assert len(seen) > 1


def test_the_backing_plays_the_new_chords():
    from korshmer.midi_generation import ComposeOptions, compose

    pm = _sung_bars([[60, 64, 67, 64]] * 8)
    options = ComposeOptions(
        root="C",
        scale="Major",
        bpm=120.0,
        roles=("chords",),
        mode="Layer over editor",
        grid_offset=0.0,
        progression=(5, 5, 3, 3),
        seed=1,
    )

    composition = compose(options, existing=pm)

    assert composition.bar_chords[0] == {9, 0, 4}
    assert composition.bar_chords[2] == {5, 9, 0}
    assert composition.bar_chords[7] == {5, 9, 0}
