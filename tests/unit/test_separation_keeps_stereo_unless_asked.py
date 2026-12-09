import inspect

import numpy as np
import soundfile as sf

from korshmer import track_processor

SR = 22050


def _stereo(tmp_path, left, right):
    path = tmp_path / "song.wav"
    sf.write(
        path,
        np.stack([left, right], axis=1).astype("float32"),
        SR,
        subtype="FLOAT",
    )
    return str(path)


def test_conversion_separates_in_stereo_by_default():
    default = (
        inspect.signature(track_processor.process_track)
        .parameters["mono_separation"]
        .default
    )

    assert default is False


def test_a_requested_mono_fold_sums_both_channels(tmp_path):
    t = np.arange(SR) / SR
    left = 0.6 * np.sin(2 * np.pi * 220 * t)
    right = 0.2 * np.sin(2 * np.pi * 330 * t)
    path = _stereo(tmp_path, left, right)

    mono = track_processor._mono_for_separation(path, str(tmp_path))

    audio, rate = sf.read(mono)
    assert rate == SR
    assert audio.shape == (SR, 2)
    assert np.allclose(audio[:, 0], audio[:, 1])
    assert np.allclose(audio[:, 0], (left + right) / 2, atol=1e-5)


def test_mono_songs_are_used_as_they_are(tmp_path):
    path = tmp_path / "mono.wav"
    sf.write(path, np.zeros(SR, dtype="float32"), SR)

    assert track_processor._mono_for_separation(
        str(path), str(tmp_path)
    ) == str(path)


def test_an_unreadable_song_is_separated_as_it_is(tmp_path):
    path = str(tmp_path / "missing.wav")

    assert track_processor._mono_for_separation(path, str(tmp_path)) == path
