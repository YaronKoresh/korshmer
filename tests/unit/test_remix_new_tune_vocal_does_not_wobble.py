import librosa
import numpy as np
import pytest

from korshmer.audio_processing import new_tune

RATE = 22050
C_MAJOR = ("C major", (0, 2, 4, 5, 7, 9, 11))
LINE = (57, 59, 60, 62, 64, 62, 60, 59, 57, 60)
HOP = 256


def _legato(pitches, note_s=0.4, vibrato=0.3, rate=5.5):
    t = np.arange(int(note_s * RATE)) / RATE
    curve = np.concatenate(
        [p + vibrato * np.sin(2 * np.pi * rate * t) for p in pitches]
    )
    curve = np.convolve(curve, np.ones(441) / 441, mode="same")
    phase = 2 * np.pi * np.cumsum(440 * 2 ** ((curve - 69) / 12)) / RATE
    return sum(0.3 / k * np.sin(k * phase) for k in range(1, 6))


def _sung_pitch(audio):
    f0, _voiced, _p = librosa.pyin(
        audio,
        fmin=100,
        fmax=900,
        sr=RATE,
        frame_length=2048,
        hop_length=HOP,
    )
    return librosa.hz_to_midi(f0)


def test_a_legato_line_moves_to_its_new_notes_without_swoops():
    audio = _legato(LINE)

    sung, tune = new_tune.sing_new_tune(audio, RATE, seed=1, key=C_MAJOR)

    heard = _sung_pitch(sung)
    wanted = np.full(len(heard), np.nan)
    edge = int(0.1 * RATE / HOP)
    for start, end, pitch in tune.notes:
        first, last = int(start * RATE / HOP), int(end * RATE / HOP)
        wanted[first + edge : last - edge] = pitch
    both = np.isfinite(heard) & np.isfinite(wanted)
    off = np.abs(heard - wanted)[both]
    assert np.percentile(off, 95) < 0.5


def test_a_pitch_glitch_cannot_swing_the_shift_far():
    notes = [new_tune.SungNote(0, 20, 60)]
    centre = np.full(20, 60.0)
    centre[8:11] = 72.0

    shift = new_tune.tune_shift(20, notes, [62], step=1.0, centre=centre)

    assert np.all(np.abs(shift - 2.0) <= new_tune.HELD_REACH + 1e-9)


def test_a_note_change_ramps_instead_of_jumping():
    notes = [new_tune.SungNote(0, 20, 60), new_tune.SungNote(20, 40, 60)]

    shift = new_tune.tune_shift(40, notes, [60, 62], step=0.5)

    assert shift[0] == 0.0 and shift[-1] == 2.0
    assert np.max(np.abs(np.diff(shift))) <= 0.5 + 1e-9


def test_a_sung_note_keeps_its_own_vibrato():
    centre = 60.0 + 0.3 * np.sin(np.arange(60) / 3.0)
    notes = [new_tune.SungNote(0, 60, 60)]

    shift = new_tune.tune_shift(60, notes, [62], step=1.0, centre=centre)

    assert np.ptp(centre + shift) == pytest.approx(np.ptp(centre))


def test_the_shift_changes_only_while_the_singer_moves():
    centre = np.concatenate(
        [np.full(20, 60.0), np.linspace(60.0, 62.0, 12)[1:], np.full(20, 62.0)]
    )
    notes = [new_tune.SungNote(0, 25, 60), new_tune.SungNote(25, 51, 62)]

    shift = new_tune.tune_shift(
        len(centre), notes, [62, 63], step=1.0, centre=centre
    )

    assert np.allclose(shift[:19], 2.0) and np.allclose(shift[32:], 1.0)
    sung = centre + shift
    assert np.all(np.diff(sung[18:33]) >= -1e-9)


def test_a_held_note_keeps_one_shift_through_tracking_dropouts():
    pitch = np.full(120, 80.0)
    runs = [(0, 20), (32, 55), (65, 90), (100, 120)]
    for start, stop in zip((20, 55, 90), (32, 65, 100), strict=True):
        pitch[start:stop] = np.nan
    (held,), joined = new_tune.through_dropouts([pitch], runs, 15)
    notes = new_tune.sung_notes(held, joined, 5)

    shift = new_tune.tune_shift(len(held), notes, [78] * len(notes), 0.5, held)

    assert joined == [(0, 120)]
    assert len(notes) == 1
    assert np.allclose(shift, -2.0)


def test_a_real_pause_is_not_bridged():
    pitch = np.full(100, 60.0)
    pitch[40:80] = np.nan
    (held,), joined = new_tune.through_dropouts(
        [pitch], [(0, 40), (80, 100)], 15
    )

    assert joined == [(0, 40), (80, 100)]
    assert np.isnan(held[40:80]).all()


def test_a_steady_faint_note_counts_as_sung():
    hz = np.full(60, 349.23)
    probability = np.full(60, 0.1)

    assert new_tune.sung_frames(hz, probability, HOP / RATE).all()


def test_a_faint_wandering_pitch_is_not_sung():
    rng = np.random.default_rng(3)
    hz = 440 * 2 ** (rng.uniform(-12, 12, 60) / 12)
    probability = np.full(60, 0.1)

    assert not new_tune.sung_frames(hz, probability, HOP / RATE).any()
