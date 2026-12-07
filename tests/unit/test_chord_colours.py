import random

import pytest

from korshmer.midi_generation import engine, genre_feel
from korshmer.midi_generation.composer import ComposeOptions, compose
from korshmer.midi_generation.engine import SONG_STYLES, HarmonicContext

STRUM_WINDOW = 0.08
PLAIN_TRIADS = ({0, 4, 7}, {0, 3, 7}, {0, 3, 6})


def _plain(pcs):
    return len(pcs) == 3 and any(
        {(p - root) % 12 for p in pcs} in PLAIN_TRIADS for root in pcs
    )


def _ctx(scale="Major", progression=(0, 3, 4, 5)):
    return HarmonicContext(
        root=0, scale=scale, bpm=120.0, progression=list(progression)
    )


def _chords(inst):
    groups = {}
    for note in inst.notes:
        groups.setdefault(round(note.start, 3), []).append(note.pitch)
    return [sorted(pitches) for _, pitches in sorted(groups.items())]


@pytest.mark.parametrize("style", SONG_STYLES)
def test_every_style_has_a_colour_palette(style):
    colours = genre_feel.feel_for(style).colours
    assert colours
    assert set(colours) <= set(engine.COLOUR_STEPS)


def test_colour_steps_keep_the_named_colour_when_it_fits():
    ctx = _ctx()
    assert engine.colour_steps(ctx, 0, "add9") == (0, 2, 4, 8)
    assert engine.colour_steps(ctx, 0, "sus4") == (0, 3, 4)
    assert engine.colour_steps(ctx, 1, "ninth") == (0, 2, 6, 8)


def test_colours_that_would_clash_fall_back_to_plain_chords():
    ctx = _ctx()
    assert engine.colour_steps(ctx, 3, "sus4") == engine.TRIAD_STEPS
    assert engine.colour_steps(ctx, 2, "add9") == engine.TRIAD_STEPS
    assert engine.colour_steps(ctx, 2, "add9", True) == engine.SEVENTH_STEPS


def test_scales_without_seven_notes_keep_plain_chords():
    ctx = _ctx(scale="Pentatonic Major")
    assert engine.colour_steps(ctx, 0, "ninth") == engine.TRIAD_STEPS


def test_a_seventh_is_added_to_colours_without_one():
    assert engine.colour_steps(_ctx(), 0, "add9", True) == (0, 2, 6, 8)


@pytest.mark.parametrize("colour", sorted(engine.COLOUR_STEPS))
def test_coloured_chords_stay_in_the_key(colour):
    ctx = _ctx()
    allowed = {(ctx.root + i) % 12 for i in ctx.intervals}
    for degree in range(7):
        steps = engine.colour_steps(ctx, degree, colour)
        pitches = [ctx.degree_pitch(degree + s) for s in steps]
        assert {p % 12 for p in pitches} <= allowed


def test_big_chords_leave_out_the_fifth():
    for colour in ("ninth", "thirteenth"):
        steps = engine.colour_steps(_ctx(), 1, colour)
        assert len(steps) <= engine.MAX_CHORD_TONES
        assert 4 not in steps


def test_the_same_key_gives_each_chord_the_same_colour():
    colours = ("triad", "add9", "seventh", "sus2")
    first = [engine.colour_for("song", d, colours) for d in range(7)]
    again = [engine.colour_for("song", d, colours) for d in range(7)]
    assert first == again


def test_chords_carry_colour_when_asked():
    inst = engine.generate_chords(
        _ctx(), "Lo-Fi", seed=1, bars=8, hits=[0.0], colour_key="song"
    )
    sizes = {len(chord) for chord in _chords(inst)}
    assert max(sizes) >= 4


def test_plain_chords_are_unchanged_without_a_colour_key():
    ctx = _ctx()
    inst = engine.generate_chords(ctx, "Pop", seed=1, bars=4, hits=[0.0])
    assert {len(c) for c in _chords(inst)} == {3}


def test_coloured_chords_move_smoothly():
    ctx = _ctx(progression=(0, 5, 3, 4))
    inst = engine.generate_chords(
        ctx, "Pop", seed=2, bars=8, hits=[0.0], colour_key="smooth"
    )
    chords = _chords(inst)
    for before, after in zip(chords, chords[1:], strict=False):
        assert abs(after[-1] - before[-1]) <= 5


def test_downbeat_chords_are_accented():
    inst = engine.generate_chords(
        _ctx(), "Pop", seed=3, bars=8, hits=[0.0, 0.375], colour_key="a"
    )
    down = [n.velocity for n in inst.notes if round(n.start / 2.0 % 1, 3) == 0]
    off = [n.velocity for n in inst.notes if round(n.start / 2.0 % 1, 3) > 0]
    assert sum(down) / len(down) > sum(off) / len(off) + 5


def test_pads_take_the_same_colours():
    ctx = _ctx()
    pad = engine.generate_pad(
        ctx, bars=4, colours=("seventh",), colour_key="pad"
    )
    assert {len(c) for c in _chords(pad)} == {4}
    plain = engine.generate_pad(ctx, bars=4)
    assert {len(c) for c in _chords(plain)} == {3}


@pytest.mark.parametrize("style", ["Pop", "Jazz", "Lo-Fi", "EDM", "Hip-Hop"])
def test_songs_use_richer_chords_than_triads(style):
    rich = 0
    total = 0
    for seed in range(1, 5):
        song = compose(
            ComposeOptions(
                root="C",
                scale="Major",
                bpm=100,
                bars=16,
                seed=seed,
                style=style,
            )
        )
        for track in song.tracks:
            if track.is_drum:
                continue
            groups = []
            for note in sorted(track.notes, key=lambda n: n.start):
                if not groups or note.start - groups[-1][0] > STRUM_WINDOW:
                    groups.append((note.start, set()))
                groups[-1][1].add(note.pitch % 12)
            for _, pcs in groups:
                if len(pcs) >= 3:
                    total += 1
                    rich += not _plain(pcs)
    assert total
    assert rich >= 0.25 * total


def test_colour_choice_is_seeded():
    rng = random.Random(1)
    keys = [f"{rng.random()}" for _ in range(3)]
    colours = genre_feel.feel_for("Lo-Fi").colours
    picks = {
        tuple(engine.colour_for(k, d, colours) for d in range(7)) for k in keys
    }
    assert len(picks) >= 2
