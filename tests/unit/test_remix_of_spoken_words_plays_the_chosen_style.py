import random
from dataclasses import replace

import pretty_midi
import pytest

from korshmer.audio_processing.remix_structure import RemixChoice
from korshmer.midi_generation import genres, remix_harmony
from korshmer.midi_generation.composer import ROLE_LABELS
from korshmer.midi_generation.sung_lead import SUNG_LEAD_NAME

BPM = 120.0
BAR = 240.0 / BPM


def _vocal(notes):
    pm = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    lead = pretty_midi.Instrument(program=52, name=SUNG_LEAD_NAME)
    lead.notes = [
        pretty_midi.Note(90, pitch, start, end) for start, end, pitch in notes
    ]
    pm.instruments.append(lead)
    return pm


def _spoken(first_bar=0, bars=16, seed=0):
    rng = random.Random(seed)
    at, end, notes = first_bar * BAR + 0.1, (first_bar + bars) * BAR - 0.1, []
    while at < end - 0.25:
        length = rng.uniform(0.1, 0.25)
        notes.append((at, at + length, rng.randint(43, 46)))
        at += length + rng.choice((0.0, 0.05, 0.4))
    return _vocal(notes)


def _sung(bars=16):
    line = (60, 64, 67, 72, 71, 67, 64, 62)
    return _vocal(
        [
            (index * BAR / 2, (index + 1) * BAR / 2, line[index % len(line)])
            for index in range(bars * 2)
        ]
    )


def _backing(pm, style="Rock", seed=0):
    options = remix_harmony.remix_options(
        RemixChoice(style=style), None, "C", "Major", BPM, 1, None
    )
    options = replace(options, seed=seed)
    return remix_harmony.compose_backing(options, pm)


def test_short_flat_notes_are_heard_as_speech_and_a_tune_is_not():
    assert remix_harmony.is_spoken(_spoken())
    assert not remix_harmony.is_spoken(_sung())
    assert not remix_harmony.is_spoken(None)
    assert not remix_harmony.is_spoken(pretty_midi.PrettyMIDI())


def test_fast_singing_over_a_wide_range_is_not_speech():
    notes = [
        (index * 0.2, index * 0.2 + 0.2, 60 + (index * 5) % 13)
        for index in range(80)
    ]

    assert not remix_harmony.is_spoken(_vocal(notes))


@pytest.mark.parametrize("seed", range(3))
def test_spoken_words_get_a_song_that_builds_and_releases(seed):
    composition = _backing(_spoken(seed=seed), seed=seed)

    names = [section.name for section in composition.sections]
    energy = [section.energy for section in composition.sections]
    assert len(set(names)) > 1
    assert energy.index(max(energy)) not in (0, len(energy) - 1)
    assert len({tuple(chord) for chord in composition.bar_chords if chord}) > 1


def _melody(composition):
    return [
        inst
        for inst in composition.instruments
        if inst.name == ROLE_LABELS["melody"] and inst.notes
    ]


def test_spoken_words_get_the_lead_instrument_of_the_chosen_style():
    for seed in range(3):
        composition = _backing(_spoken(seed=seed), "Rock", seed)

        assert composition.style.startswith("Rock")
        wanted = genres.profile_for(composition.style).programs["melody"]
        assert _melody(composition)
        assert all(inst.program in wanted for inst in _melody(composition))
        assert any(track.is_drum for track in composition.tracks)


def test_the_backing_starts_and_ends_with_the_spoken_words():
    composition = _backing(_spoken(first_bar=4, bars=12))

    notes = [note for track in composition.tracks for note in track.notes]
    assert composition.start_bar == 4
    assert min(note.start for note in notes) >= 4 * BAR - 1e-6
    assert max(note.end for note in notes) <= 16 * BAR + 0.5
    assert composition.bar_chords[:4] == [None] * 4


def test_a_sung_tune_still_gets_a_backing_that_follows_it():
    composition = _backing(_sung())

    assert not _melody(composition)
    assert composition.start_bar == 0
    assert composition.total_bars == 16


def test_new_chords_for_spoken_words_come_with_the_same_backing():
    harmony = remix_harmony.plan_harmony(
        _spoken(), RemixChoice(style="EDM", new_tune=True), BPM, 1, None, 3
    )

    assert harmony is not None
    assert len({s.name for s in harmony.composition.sections}) > 1
