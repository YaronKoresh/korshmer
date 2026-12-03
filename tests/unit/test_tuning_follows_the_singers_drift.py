import numpy as np
import pytest

from korshmer.audio_processing import vocal_tuning

FRAMES_PER_NOTE = 60
MEANT = [60, 62, 64, 65, 67, 65, 64, 62, 60, 62]
SHARP = [0.32, 0.54, 0.36, 0.53, 0.33, 0.55, 0.35, 0.52, 0.34, 0.54]


def _sung(meant, off):
    smooth = np.concatenate(
        [
            np.full(FRAMES_PER_NOTE, m + o)
            for m, o in zip(meant, off, strict=True)
        ]
    )
    runs = [
        (i * FRAMES_PER_NOTE, (i + 1) * FRAMES_PER_NOTE)
        for i in range(len(meant))
    ]
    return smooth, runs


def _landed(smooth, shift):
    middle = np.arange(len(MEANT)) * FRAMES_PER_NOTE + FRAMES_PER_NOTE // 2
    return smooth[middle] + shift[middle]


def test_a_singer_drifting_sharp_keeps_every_note_they_meant():
    smooth, runs = _sung(MEANT, SHARP)
    shift, _centre = vocal_tuning.corrections(
        smooth, runs, vocal_tuning.CHROMATIC
    )
    assert _landed(smooth, shift) == pytest.approx(MEANT, abs=0.05)


def test_a_singer_drifting_flat_keeps_every_note_they_meant():
    flat = [-o for o in SHARP]
    smooth, runs = _sung(MEANT, flat)
    shift, _centre = vocal_tuning.corrections(
        smooth, runs, vocal_tuning.CHROMATIC
    )
    assert _landed(smooth, shift) == pytest.approx(MEANT, abs=0.05)


def test_an_in_tune_singer_has_no_drift():
    smooth, runs = _sung(MEANT, [0.0] * len(MEANT))
    centre = vocal_tuning._centre(smooth, runs)
    assert np.allclose(vocal_tuning.drift(centre, runs), 0.0)
