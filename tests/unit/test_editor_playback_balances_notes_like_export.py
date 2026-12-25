from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from korshmer import audio_processors
from korshmer.audio_processors import (
    CC_VOLUME,
    EXPRESSION_EVENT,
    RENDER_TARGET_RMS_DB,
)
from korshmer.live_render import (
    LIVE_GAIN_DB,
    MAX_LEVEL_CHANGE_DB,
    LiveRender,
    LiveSynth,
    _probes,
    control_power,
    notes_gain_db,
    played_notes,
    prepared_with_power,
)

RATE = audio_processors.RENDER_SAMPLE_RATE
BPM = 120.0
FLUID_DIR = Path(audio_processors.__file__).resolve().parents[2] / "fluidsynth"
SF3 = FLUID_DIR / "soundfont.sf3"


def _song(velocity, program=0, seconds=8.0):
    midi = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    part = pretty_midi.Instrument(program)
    start = 0.0
    step = 0
    while start < seconds:
        pitch = 48 + (step * 5) % 12
        part.notes.append(pretty_midi.Note(velocity, pitch, start, start + 0.4))
        start += 0.5
        step += 1
    midi.instruments.append(part)
    return midi


def _level_db(audio):
    return 10 * np.log10(np.mean(np.square(audio, dtype=np.float64)))


@pytest.fixture(scope="module")
def synth():
    if not SF3.exists():
        pytest.skip("soundfont missing")
    live = LiveSynth()
    try:
        live.preload(FLUID_DIR, SF3).result()
    except Exception:
        pytest.skip("FluidSynth library unavailable")
    yield live
    live.release()


def _played(synth, midi):
    audio = LiveRender(midi, BPM).run(synth, FLUID_DIR, SF3)
    return audio[: int(8.0 * RATE)]


def test_soft_and_loud_notes_play_at_the_level_of_an_export(synth):
    for velocity in (45, 80, 127):
        level = _level_db(_played(synth, _song(velocity)))

        assert level == pytest.approx(RENDER_TARGET_RMS_DB, abs=2.5)


@pytest.mark.parametrize("program", [0, 33, 48])
def test_the_room_does_not_turn_the_playback_down(synth, program):
    for velocity in (45, 80, 127):
        level = _level_db(_played(synth, _song(velocity, program)))

        assert level == pytest.approx(RENDER_TARGET_RMS_DB, abs=1.5)


def test_a_soft_melody_is_not_left_far_below_a_vocal(synth):
    soft = _level_db(_played(synth, _song(50)))
    loud = _level_db(_played(synth, _song(120)))

    assert abs(soft - loud) < 2.5


def test_the_level_of_every_sound_is_measured_only_once(synth):
    _played(synth, _song(70, program=33))
    measured = sum(len(known) for known in _probes.values())

    _played(synth, _song(90, program=33))

    assert sum(len(known) for known in _probes.values()) == measured


def test_the_estimate_follows_the_notes_that_are_played(synth):
    midi = _song(80, program=48)
    with synth.using(FLUID_DIR, SF3) as (fs, sfid, kits):
        events, energy = prepared_with_power(
            (fs, sfid, kits), midi.instruments, BPM, ("estimate", RATE)
        )
        audio = audio_processors._played_events(fs, events, RATE)
    heard = np.sum(np.mean(np.square(audio, dtype=np.float64), axis=1))

    assert 10 * np.log10(energy / heard) == pytest.approx(0.0, abs=2.0)


def test_a_note_is_as_loud_as_the_expression_it_is_held_at():
    events = [
        (0.0, "noteon", 0, 60, 100, 1),
        (1.0, EXPRESSION_EVENT, 0, 64, 0, -1),
        (2.0, "noteoff", 0, 60, 0, 1),
    ]

    [(channel, pitch, velocity, length, share)] = played_notes(events)

    assert (channel, pitch, velocity, length) == (0, 60, 100, 2.0)
    assert share == pytest.approx((1.0 + control_power(64)) / 2)


def test_channel_controls_turn_the_level_down_as_the_synth_does():
    assert control_power(127) == pytest.approx(1.0)
    assert control_power(64) == pytest.approx((64 / 127) ** 4)
    assert control_power(100, 100) == pytest.approx(1.0)
    assert CC_VOLUME == 7


def test_the_level_change_stays_in_a_safe_range():
    frames = RATE
    assert notes_gain_db(0.0, frames) == LIVE_GAIN_DB
    assert notes_gain_db(1e-30, frames) == LIVE_GAIN_DB + MAX_LEVEL_CHANGE_DB
    assert notes_gain_db(1e9, frames) == LIVE_GAIN_DB - MAX_LEVEL_CHANGE_DB
    level = 10 ** ((RENDER_TARGET_RMS_DB - 10.0) / 10.0) * frames
    assert notes_gain_db(level, frames) == pytest.approx(10.0)
