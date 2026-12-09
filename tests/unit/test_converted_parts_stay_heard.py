from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from korshmer import audio_processors as ap, track_processor
from korshmer.midi import heard_balance as hb
from korshmer.midi.section_dynamics import apply_section_dynamics

RATE = 22050


def _part(program, velocities, start=0.0, step=0.25, pitch=60, length=0.2):
    inst = pretty_midi.Instrument(program)
    for number, velocity in enumerate(velocities):
        at = start + number * step
        inst.notes.append(pretty_midi.Note(velocity, pitch, at, at + length))
    return inst


def _velocities(inst):
    return [note.velocity for note in inst.notes]


def _by_velocity(instruments):
    out = []
    for inst in instruments:
        if not inst.notes:
            out.append(None)
            continue
        level = np.mean([note.velocity for note in inst.notes]) / 127.0
        out.append(np.full(RATE * 4, 0.1 * level**2, np.float32))
    return out


def test_a_part_buried_in_the_render_is_lifted_to_its_place_in_the_song():
    shifts = hb.level_shifts(
        rendered_db=[-20.0, -29.0],
        stem_db=[-20.0, -21.0],
        ranges=[(-3.0, 3.0), (-3.0, 6.0)],
    )

    assert shifts[1] - shifts[0] == pytest.approx(8.0)
    assert shifts[1] <= 6.0 and shifts[0] >= -3.0


def test_no_part_is_left_far_below_the_loudest_one():
    shifts = hb.level_shifts(
        rendered_db=[-20.0, -36.0],
        stem_db=[-20.0, -30.0],
        ranges=[(-10.0, 0.0), (0.0, 10.0)],
    )

    assert -36.0 + shifts[1] - (-20.0 + shifts[0]) == pytest.approx(
        -hb.MOST_BELOW_DB
    )


def test_a_stem_that_is_only_bleed_is_not_raised():
    shifts = hb.level_shifts(
        rendered_db=[-20.0, -22.0, -60.0],
        stem_db=[-20.0, -21.0, -47.0],
        ranges=[(-3.0, 3.0), (-3.0, 3.0), (-3.0, 30.0)],
    )

    assert shifts[2] == 0.0
    assert abs(shifts[0]) <= 3.0 and abs(shifts[1]) <= 3.0


def test_when_velocity_cannot_reach_loud_parts_keep_their_dynamics():
    shifts = hb.level_shifts(
        rendered_db=[-20.0, -35.0],
        stem_db=[-20.0, -20.0],
        ranges=[(-2.0, 0.0), (0.0, 4.0)],
    )

    assert shifts[0] >= -2.0


def test_shifting_keeps_the_dynamics_and_stays_heard():
    inst = _part(25, [70, 90, 110, 126])

    hb.shift_velocities(inst, 4.0)

    played = _velocities(inst)
    assert played == sorted(played)
    assert min(played) >= hb.HEARD_VELOCITY and max(played) <= 127
    assert played[1] > 90


def test_parts_of_one_stem_move_together_and_the_quiet_stem_comes_up():
    bass = _part(33, [100] * 16)
    clean = _part(27, [40] * 16)
    crunch = _part(29, [44] * 4)
    parts = [
        (bass, "bass.wav", -20.0),
        (clean, "guitar.wav", -20.0),
        (crunch, "guitar.wav", -20.0),
    ]

    def level(instruments):
        audio = hb._together(_by_velocity(instruments))
        return hb.rendered_level(audio, RATE)

    assert level([bass]) - level([clean, crunch]) > 5.0

    moved = hb.balance_heard_levels(parts, _by_velocity, RATE)

    assert moved > 0
    assert abs(level([bass]) - level([clean, crunch])) < 1.5
    rise = np.mean(_velocities(clean)) / 40
    assert np.mean(_velocities(crunch)) / 44 == pytest.approx(rise, rel=0.08)


def test_without_stem_levels_nothing_changes():
    guitar = _part(25, [70] * 8)
    piano = _part(0, [110] * 8)

    moved = hb.balance_heard_levels(
        [(guitar, "guitar.wav", None), (piano, "piano.wav", -20.0)],
        _by_velocity,
        RATE,
    )

    assert moved == 0 and _velocities(guitar) == [70] * 8


def test_levels_are_heard_in_the_fullest_part_of_a_long_song():
    melody = _part(0, [90] * 400, step=0.5)
    bass = _part(33, [90] * 60, start=120.0, step=0.5)

    start = hb.fullest_window([melody, bass])
    clip = hb.excerpt(bass, start)

    assert start <= 120.0 < start + hb.LISTEN_S
    assert clip.notes and clip.notes[0].start >= 0.0
    assert max(note.end for note in clip.notes) <= hb.LISTEN_S


def test_quiet_sections_do_not_push_converted_notes_out_of_hearing():
    times = np.arange(RATE * 12) / RATE
    loud = np.where(times < 6.0, 0.5, 0.002).astype(np.float32)
    audio = loud * np.sin(2 * np.pi * 220 * times).astype(np.float32)
    midi = pretty_midi.PrettyMIDI()
    midi.instruments.append(
        _part(25, [track_processor.NOTE_LOW_VELOCITY] * 40, step=0.3)
    )

    apply_section_dynamics(
        midi,
        audio,
        RATE,
        floor_velocity=track_processor.AUDIBLE_VELOCITY,
    )

    assert min(_velocities(midi.instruments[0])) >= hb.HEARD_VELOCITY


def _real_synth():
    fluid_dir = Path(ap.__file__).resolve().parents[2] / "fluidsynth"
    sf3 = fluid_dir / "soundfont.sf3"
    if not sf3.exists():
        pytest.skip("soundfont missing")
    try:
        from korshmer.core.fluidsynth import FluidSynth

        with FluidSynth(lib_dir=str(fluid_dir), samplerate=22050):
            pass
    except Exception:
        pytest.skip("FluidSynth library unavailable")
    return str(fluid_dir), str(sf3)


def test_a_converted_guitar_sounds_as_loud_as_it_was_in_the_song():
    fluid_dir, sf3 = _real_synth()
    guitar = _part(25, [72, 80, 76, 84] * 16, pitch=55)
    strings = _part(
        48, [100, 110, 104, 112] * 4, pitch=67, step=1.0, length=0.95
    )

    def render(instruments):
        return ap.render_each_instrument(instruments, fluid_dir, sf3, 120.0)

    def gap():
        guitar_db, strings_db = (
            hb.rendered_level(audio, ap.RENDER_SAMPLE_RATE)
            for audio in render([guitar, strings])
        )
        return strings_db - guitar_db

    assert gap() > 6.0

    hb.balance_heard_levels(
        [(guitar, "guitar.wav", -18.0), (strings, "other.wav", -18.0)],
        render,
        ap.RENDER_SAMPLE_RATE,
    )

    assert abs(gap()) < 2.0
    played = _velocities(guitar)
    assert min(played) >= hb.HEARD_VELOCITY and len(set(played)) == 4
