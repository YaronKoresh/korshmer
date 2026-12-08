import random
import statistics
from collections import Counter

import pytest

from korshmer.midi_generation import (
    ComposeOptions,
    compose,
    genre_feel,
    genres,
    hooks,
    moods,
)
from korshmer.midi_generation.engine import SONG_STYLES

BPM = 120.0
BAR = 240.0 / BPM
FLAVOURS = sorted(
    {flavor for pool in genres.FLAVORS.values() for flavor in pool}
    - set(SONG_STYLES)
)
MOOD_SEEDS = (11, 12, 13, 14)


def _song(style, seed, mood="Auto", scale="Minor", bars=32):
    return compose(
        ComposeOptions(
            root="A" if scale == "Minor" else "C",
            scale=scale,
            bpm=BPM,
            bars=bars,
            style=style,
            mood=mood,
            seed=seed,
        )
    )


def _melody(song):
    return [
        note
        for inst in song.instruments
        if inst.name.startswith("Melody")
        for note in inst.notes
    ]


@pytest.mark.parametrize("style", SONG_STYLES)
def test_every_style_comes_in_at_least_four_flavours(style):
    flavours = set(genres.FLAVORS[style]) - {style}
    assert len(flavours) >= 4
    for flavor in flavours:
        assert genres.primary(flavor) == style
        assert flavor in genre_feel.FEELS and flavor in genres.GENRES


@pytest.mark.parametrize("style", SONG_STYLES)
def test_the_seed_picks_every_flavour_of_a_style(style):
    found = {
        genres.flavored(style, random.Random(f"flavor:{seed}"))
        for seed in range(80)
    }
    assert found == set(genres.FLAVORS[style])


@pytest.mark.parametrize("flavor", FLAVOURS)
def test_a_flavour_has_its_own_drums_chords_and_sounds(flavor):
    own, base = (
        genre_feel.FEELS[flavor],
        genre_feel.FEELS[genres.primary(flavor)],
    )
    assert own.grooves != base.grooves
    assert set(own.progressions) != set(base.progressions)
    sounds = genres.GENRES[flavor].programs
    usual = genres.GENRES[genres.primary(flavor)].programs
    assert any(sounds[role] != usual[role] for role in sounds)
    for pool in (own.progressions, own.minor_progressions):
        assert len({frozenset(loop) for loop in pool}) >= 3


@pytest.mark.parametrize("flavor", FLAVOURS)
def test_the_mood_still_steers_every_flavour(flavor, monkeypatch):
    monkeypatch.setitem(genres.FLAVORS, genres.primary(flavor), (flavor,))
    rows = {}
    for mood in moods.MOOD_FEELS:
        songs = [
            _song(
                genres.primary(flavor), seed, mood, ("Minor", "Major")[seed % 2]
            )
            for seed in MOOD_SEEDS
        ]
        assert {song.style for song in songs} == {flavor}
        notes = [_melody(song) for song in songs]
        rows[mood] = (
            statistics.mean(len(n) for n in notes),
            statistics.mean(
                statistics.mean(x.end - x.start for x in n) for n in notes
            ),
        )
    busiest = max(rows, key=lambda mood: rows[mood][0])
    shortest = min(rows, key=lambda mood: rows[mood][1])
    assert busiest == shortest == "Energetic"


def _echoes(hook):
    rhythm = [(onset, length) for onset, length, _ in hook.notes]
    half = len(rhythm) // 2
    return len(rhythm) % 2 == 0 and all(
        late[0] == early[0] + hooks.HEAD_END
        for early, late in zip(rhythm[:half], rhythm[half:], strict=True)
    )


def test_some_hooks_echo_their_first_half_but_most_do_not():
    made = [
        hooks.make_hook(random.Random(seed), style, mood)
        for style in genre_feel.FEELS
        for mood in moods.MOOD_FEELS
        for seed in range(6)
    ]
    share = sum(_echoes(hook) for hook in made) / len(made)
    assert 0.2 <= share <= 0.5


def test_a_phonk_drop_answers_its_hook_instead_of_looping_one_bar():
    shares = []
    for seed in range(1, 9):
        song = _song("Phonk", seed, bars=64)
        drops = {
            bar
            for section in song.sections
            if section.name == "Drop"
            for bar in range(
                section.start_bar, section.start_bar + section.bars
            )
        }
        bars = Counter()
        for bar in drops:
            hits = tuple(
                sorted(
                    (round(n.start - bar * BAR, 3), n.pitch)
                    for n in _melody(song)
                    if int(n.start / BAR + 1e-6) == bar
                )
            )
            if hits:
                bars[hits] += 1
        shares.append(bars.most_common(1)[0][1] / sum(bars.values()))
    assert statistics.mean(shares) <= 0.45
    assert min(shares) >= 0.2
