from korshmer.midi_generation.remix_harmony import RemixHarmony


def test_the_remix_keeps_the_backing_the_vocal_was_tuned_to():
    from korshmer.mixins.actions.editor import EditorActionsMixin

    harmony = RemixHarmony("C", "Major", 120.0, object())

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

    from korshmer.audio_processing import remix_vocal

    seen = []
    _split_in_half(monkeypatch, seen)
    for shape, rate in (((44100, 2), 44100), ((22050, 1), 22050)):
        data = np.random.default_rng(0).normal(0, 0.1, shape).astype("f4")

        lead, behind = remix_vocal.lead_and_backing(data, rate)

        assert lead.shape == behind.shape == data.shape
        assert np.allclose(lead + behind, data, atol=1e-5)
    assert [(channels, rate) for channels, rate, _m in seen] == [
        (2, 44100),
        (2, 44100),
    ]


def test_without_the_voice_model_the_whole_vocal_is_retuned(monkeypatch):
    import numpy as np

    from korshmer.audio_processing import mdx_vocals, remix_vocal

    monkeypatch.setattr(mdx_vocals, "ensure_mdx_model", lambda **_kw: None)
    data = np.ones((100, 2), dtype=np.float32)

    lead, behind = remix_vocal.lead_and_backing(data, 44100)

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


def test_the_key_of_the_new_chords_is_kept():
    harmony = RemixHarmony("A", "Minor", 120.0)

    assert harmony.key == "A Minor"
    assert harmony.pitches == frozenset({9, 11, 0, 2, 4, 5, 7})
