import numpy as np
import pytest

from korshmer.audio_processing import new_tune
from korshmer.audio_processing.new_tune import SungNote

C_MAJOR = (0, 2, 4, 5, 7, 9, 11)
LINE = (60, 62, 64, 65, 67, 65, 64, 62, 60)
RATE = 22050


def _notes(pitches, start=0, length=20, gap=2):
    out, frame = [], start
    for pitch in pitches:
        out.append(SungNote(frame, frame + length, pitch))
        frame += length + gap
    return out


def test_a_new_tune_stays_in_key_and_near_the_singer():
    notes = _notes(LINE)

    tune = new_tune.new_pitches(notes, C_MAJOR, 0, seed=3, gap_frames=40)

    assert all(pitch % 12 in C_MAJOR for pitch in tune)
    assert all(
        abs(a - b) <= new_tune.MAX_SHIFT
        for a, b in zip(tune, LINE, strict=True)
    )
    assert new_tune.changed_share(LINE, tune) >= new_tune.CHANGED_SHARE
    assert tune[-1] % 12 in new_tune.stable_classes(C_MAJOR, 0)


def test_a_repeated_line_gets_the_same_new_line():
    first = _notes(LINE)
    second = _notes(LINE, start=first[-1].last + 100)

    tune = new_tune.new_pitches(
        first + second, C_MAJOR, 0, seed=5, gap_frames=40
    )

    assert tune[: len(LINE)] == tune[len(LINE) :]


def test_each_seed_sings_its_own_tune():
    notes = _notes(LINE)

    tunes = {
        tuple(new_tune.new_pitches(notes, C_MAJOR, 0, seed, 40))
        for seed in range(6)
    }

    assert len(tunes) > 1


def test_notes_glide_to_their_new_pitch_and_rests_stay_put():
    notes = _notes((60, 64), length=30, gap=10)

    shift = new_tune.tune_shift(80, notes, [62, 62], glide=4)

    assert shift[10] == pytest.approx(2.0)
    assert shift[50] == pytest.approx(-2.0)
    assert np.all(shift[30:40] == 0.0) and np.all(shift[70:] == 0.0)


def _sung(pitches, note_s=0.35, rest_s=0.05):
    pieces = []
    for pitch in pitches:
        hz = 440.0 * 2 ** ((pitch - 69) / 12)
        t = np.arange(int(note_s * RATE)) / RATE
        tone = sum(
            0.3 / k * np.sin(2 * np.pi * k * hz * t) for k in range(1, 5)
        )
        fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.02)
        pieces += [tone * fade, np.zeros(int(rest_s * RATE))]
    return np.concatenate(pieces)


def _heard(audio):
    import librosa

    f0, voiced, _p = librosa.pyin(
        audio, fmin=100, fmax=800, sr=RATE, frame_length=2048
    )
    return np.nanmedian(librosa.hz_to_midi(f0[voiced]))


def test_a_sung_line_is_sung_again_to_the_new_tune():
    line = (57, 59, 60, 62, 64, 62, 60, 59, 57, 60)
    audio = _sung(line)

    sung, tune = new_tune.sing_new_tune(audio, RATE, seed=1)

    assert tune is not None and sung.shape == audio.shape
    assert tune.changed >= new_tune.CHANGED_SHARE
    assert tune.largest <= new_tune.MAX_SHIFT
    step = int(0.4 * RATE)
    landed = []
    for start, end, pitch in tune.notes:
        if end - start < 0.2:
            continue
        middle = int(0.5 * (start + end) * RATE)
        piece = sung[max(middle - step // 4, 0) : middle + step // 4]
        landed.append(abs(_heard(piece) - pitch))
    assert landed and np.median(landed) < 0.5


def test_silence_has_no_tune_and_is_left_as_it_was():
    quiet = np.zeros(RATE * 2)

    sung, tune = new_tune.sing_new_tune(quiet, RATE)

    assert tune is None and sung is not None and not np.any(sung)


def test_a_key_name_gives_its_tonic():
    assert new_tune.tonic_of("C# Major") == 1
    assert new_tune.tonic_of("A Minor") == 9
    assert new_tune.tonic_of(None) == 0
