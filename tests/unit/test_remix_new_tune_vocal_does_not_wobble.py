import librosa
import numpy as np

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
    for start, end, pitch in tune.notes:
        wanted[int(start * RATE / HOP) : int(end * RATE / HOP)] = pitch
    both = np.isfinite(heard) & np.isfinite(wanted)
    off = np.abs(heard - wanted)[both]
    assert np.percentile(off, 95) < 0.65


def test_a_pitch_glitch_cannot_swing_the_shift_far():
    notes = [new_tune.SungNote(0, 20, 60)]
    centre = np.full(20, 60.0)
    centre[8:11] = 72.0

    shift = new_tune.tune_shift(20, notes, [62], glide=1, centre=centre)

    assert np.all(np.abs(shift - 2.0) <= new_tune.HELD_REACH + 1e-9)
