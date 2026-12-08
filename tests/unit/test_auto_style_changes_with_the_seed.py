import random

import pretty_midi
import pytest

from korshmer.midi_generation import ComposeOptions, compose, composer, genres
from korshmer.midi_generation.composer import (
    AUTO_BLEND_KEEP,
    AUTO_STYLE,
    draw_lead_style,
    resolve_style,
    song_style,
    style_fit,
)
from korshmer.midi_generation.engine import SONG_STYLES


@pytest.mark.parametrize(
    "bpm, scale, least",
    [(110.0, "Minor", 3), (96.0, "Major", 2), (128.0, "Major", 2)],
)
def test_auto_style_leads_differ_between_seeds(bpm, scale, least):
    leads = {
        genres.primary(
            resolve_style(AUTO_STYLE, bpm, scale, rng=random.Random(seed))
        )
        for seed in range(40)
    }
    assert len(leads) >= least


@pytest.mark.parametrize("scale", ["Minor", "Major", "Pentatonic Major"])
def test_drawn_leads_borrow_outside_the_scale_only_when_usual(scale):
    for bpm in (70.0, 95.0, 110.0, 118.0, 128.0):
        usual = genres.primary(resolve_style(AUTO_STYLE, bpm, scale))
        for seed in range(30):
            lead = draw_lead_style(random.Random(seed), bpm, scale)
            if lead in composer.AUTO_BORROWING_STYLES:
                assert lead == usual


@pytest.mark.parametrize("bpm", [70.0, 95.0, 118.0, 128.0, 145.0])
@pytest.mark.parametrize("scale", ["Minor", "Major"])
def test_drawn_leads_still_fit_the_tempo_and_scale(bpm, scale):
    best = max(style_fit(s, bpm, scale) for s in SONG_STYLES)
    for seed in range(30):
        lead = draw_lead_style(random.Random(seed), bpm, scale)
        assert style_fit(lead, bpm, scale) >= AUTO_BLEND_KEEP * best


def test_the_usual_style_stays_the_most_common_lead():
    usual = genres.primary(resolve_style(AUTO_STYLE, 110.0, "Minor"))
    counts = {}
    for seed in range(300):
        lead = draw_lead_style(random.Random(seed), 110.0, "Minor")
        counts[lead] = counts.get(lead, 0) + 1
    assert max(counts, key=counts.get) == usual


def test_a_chosen_style_ignores_the_seed():
    assert resolve_style("Jazz", 110.0, "Minor", rng=random.Random(3)) == (
        "Jazz"
    )


def test_layering_keeps_the_style_of_the_song():
    song = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(30)
    inst.notes = [
        pretty_midi.Note(90, 52, i * 0.5, i * 0.5 + 0.4) for i in range(16)
    ]
    song.instruments.append(inst)
    expected = song_style(song, 120.0, "Minor")
    for seed in range(10):
        blend = resolve_style(
            AUTO_STYLE, 120.0, "Minor", song, rng=random.Random(seed)
        )
        assert genres.primary(blend) == expected


def _style(seed):
    options = ComposeOptions(
        root="C", scale="Minor", bpm=110.0, bars=8, seed=seed
    )
    return compose(options).style


def test_new_songs_get_different_styles_from_different_seeds():
    styles = {genres.primary(_style(seed)) for seed in range(1, 13)}
    assert len(styles) >= 3


def test_the_same_seed_gives_the_same_style():
    assert _style(21) == _style(21)


def test_auto_style_blends_still_hold_known_styles():
    for seed in range(1, 9):
        parts = [genres.primary(part) for part in genres.parts(_style(seed))]
        assert set(parts) <= set(composer.AUTO_STYLE_CENTRES)
        assert len(set(parts)) == len(parts)
