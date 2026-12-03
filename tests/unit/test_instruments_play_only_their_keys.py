import struct

import pretty_midi
import pytest

from korshmer.midi_generation.composer import ComposeOptions, compose
from korshmer.midi_generation.engine import build_song
from korshmer.utils.soundfont_ranges import (
    FULL_KEYS,
    STRETCH,
    fit_instrument,
    fit_pitch,
    playable_keys,
    playable_range,
    soundfont_keys,
)

GUITAR_CHIMES = 31
JAZZ_GUITAR = 26


def _chunk(name, data):
    return name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) & 1)


def _gens(*items):
    return b"".join(struct.pack("<HBB", *item) for item in items)


def _sample(root):
    name = b"s".ljust(20, b"\0")
    return name + struct.pack("<IIIIIBbHH", 0, 0, 0, 0, 44100, root, 0, 0, 1)


def _soundfont(path):
    name = b"x".ljust(20, b"\0")
    phdr = name + struct.pack("<HHHIII", 5, 0, 0, 0, 0, 0)
    phdr += name + struct.pack("<HHHIII", 0, 128, 1, 0, 0, 0)
    phdr += name + struct.pack("<HHHIII", 0, 0, 2, 0, 0, 0)
    pbag = b"".join(struct.pack("<HH", n, 0) for n in (0, 1, 2))
    pgen = _gens((41, 0, 0), (41, 1, 0), (0, 0, 0))
    inst = name + struct.pack("<H", 0) + name + struct.pack("<H", 4)
    inst += name + struct.pack("<H", 6)
    ibag = b"".join(struct.pack("<HH", n, 0) for n in (0, 2, 4, 6, 8, 10, 12))
    igen = _gens(
        (43, 0, 43),
        (53, 0, 0),
        (43, 44, 55),
        (53, 1, 0),
        (43, 56, 67),
        (53, 2, 0),
        (43, 68, 127),
        (53, 3, 0),
        (43, 36, 36),
        (53, 0, 0),
        (43, 38, 38),
        (53, 0, 0),
        (0, 0, 0),
    )
    shdr = _sample(40) + _sample(50) + _sample(60) + _sample(70) + _sample(0)
    hydra = b"pdta" + b"".join(
        _chunk(tag, data)
        for tag, data in (
            (b"phdr", phdr),
            (b"pbag", pbag),
            (b"pgen", pgen),
            (b"inst", inst),
            (b"ibag", ibag),
            (b"igen", igen),
            (b"shdr", shdr),
        )
    )
    body = b"sfbk" + _chunk(b"LIST", hydra)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


@pytest.fixture
def font(tmp_path):
    return _soundfont(tmp_path / "keys.sf2")


def test_keys_far_from_every_recorded_note_are_not_playable(font):
    keys = playable_keys(5, path=font)
    assert min(keys) == 40 - STRETCH
    assert max(keys) == 70 + STRETCH
    assert playable_range(5, path=font) == (40 - STRETCH, 70 + STRETCH)


def test_a_drum_kit_plays_only_the_keys_it_has_sounds_for(font):
    keys = playable_keys(0, is_drum=True, path=font)
    assert keys == frozenset({36, 38})
    assert 37 not in keys


def test_an_unknown_instrument_keeps_every_key(font, tmp_path):
    assert playable_keys(9, path=font) == FULL_KEYS
    assert playable_keys(5, path=tmp_path / "missing.sf2") == FULL_KEYS


def test_a_note_moves_by_octaves_to_the_nearest_playable_key():
    keys = frozenset(range(40, 72))
    assert fit_pitch(60, keys) == 60
    assert fit_pitch(84, keys) == 60
    assert fit_pitch(28, keys) == 40
    assert fit_pitch(50, frozenset({36, 38})) == 38


def test_drum_notes_are_left_where_they_are(font):
    drums = pretty_midi.Instrument(program=0, is_drum=True)
    drums.notes.append(pretty_midi.Note(100, 37, 0.0, 0.5))
    assert fit_instrument(drums, path=font) == 0
    assert drums.notes[0].pitch == 37


@pytest.mark.parametrize("program", [GUITAR_CHIMES, JAZZ_GUITAR])
def test_guitar_notes_out_of_reach_are_brought_back(program):
    keys = playable_keys(program)
    if keys == FULL_KEYS:
        pytest.skip("The bundled soundfont is missing.")
    guitar = pretty_midi.Instrument(program=program)
    for index, pitch in enumerate(range(0, 128, 5)):
        guitar.notes.append(pretty_midi.Note(90, pitch, index, index + 0.5))
    fit_instrument(guitar)
    assert all(note.pitch in keys for note in guitar.notes)
    assert all(
        note.pitch % 12 == pitch % 12
        for note, pitch in zip(guitar.notes, range(0, 128, 5), strict=True)
    )


def _assert_playable(instruments):
    for inst in instruments:
        if inst.is_drum:
            continue
        keys = playable_keys(inst.program)
        outside = [n.pitch for n in inst.notes if n.pitch not in keys]
        assert outside == [], (inst.name, inst.program, outside)


def test_generated_songs_only_use_keys_their_instruments_can_play():
    if not soundfont_keys():
        pytest.skip("The bundled soundfont is missing.")
    for seed in range(3):
        options = ComposeOptions(
            root="E", scale="Minor", bpm=110.0, minutes=1.0, seed=seed
        )
        _assert_playable(compose(options).instruments)
    _assert_playable(build_song("E", "Minor", seed=4).instruments)


def test_a_line_too_high_for_guitar_chimes_moves_to_a_guitar_that_plays_it():
    if playable_keys(GUITAR_CHIMES) == FULL_KEYS:
        pytest.skip("The bundled soundfont is missing.")
    line = pretty_midi.Instrument(program=GUITAR_CHIMES)
    pitches = [64, 72, 79, 84, 89]
    for index, pitch in enumerate(pitches):
        line.notes.append(pretty_midi.Note(90, pitch, index, index + 0.5))
    guitars = range(24, 32)
    assert fit_instrument(line, choices=guitars, taken={25}) == 0
    assert line.program not in (GUITAR_CHIMES, 25)
    assert 24 <= line.program < 32
    assert [n.pitch for n in line.notes] == pitches
    assert all(n.pitch in playable_keys(line.program) for n in line.notes)


def test_without_other_choices_the_line_is_folded_into_reach():
    if playable_keys(GUITAR_CHIMES) == FULL_KEYS:
        pytest.skip("The bundled soundfont is missing.")
    line = pretty_midi.Instrument(program=GUITAR_CHIMES)
    line.notes.append(pretty_midi.Note(90, 89, 0.0, 0.5))
    assert fit_instrument(line, choices=(GUITAR_CHIMES,)) == 1
    assert line.program == GUITAR_CHIMES
    assert line.notes[0].pitch == 65
