import pretty_midi

from korshmer.midi_generation import composer, genres
from korshmer.midi_generation.composer import ComposeOptions, compose
from korshmer.midi_generation.sung_lead import SUNG_LEAD_NAME, SUNG_PROGRAM

BPM = 120.0
BEAT = 60.0 / BPM


def _sung_vocal():
    song = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    voice = pretty_midi.Instrument(SUNG_PROGRAM, name=SUNG_LEAD_NAME)
    for step in range(128):
        at = step * BEAT
        pitch = (60, 62, 64, 67)[step % 4]
        voice.notes.append(pretty_midi.Note(90, pitch, at, at + BEAT * 0.9))
    song.instruments.append(voice)
    return song


def _layer(style, seed):
    options = ComposeOptions(
        "C",
        "Major",
        bpm=BPM,
        style=style,
        seed=seed,
        mode="Layer over editor",
        roles=("drums", "bass", "chords", "pad"),
    )
    return compose(options, existing=_sung_vocal())


def test_a_chosen_style_is_not_matched_to_the_vocal(monkeypatch):
    def refuse(*_args):
        raise AssertionError("a chosen style must keep its own sounds")

    monkeypatch.setattr(composer, "match_palette", refuse)
    made = _layer("Rock", seed=1)
    assert genres.primary(made.style) == "Rock"


def test_auto_style_still_matches_the_song(monkeypatch):
    calls = []
    real = composer.match_palette

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(composer, "match_palette", spy)
    _layer(composer.AUTO_STYLE, seed=1)
    assert calls
