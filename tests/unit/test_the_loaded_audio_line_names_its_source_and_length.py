import logging

import numpy as np

from korshmer.core.audio_engine import AudioEngine

RATE = 22050


def _engine(monkeypatch):
    monkeypatch.setattr(
        "korshmer.core.audio_engine.sd.query_devices",
        lambda kind=None: {"default_samplerate": float(RATE)},
    )
    return AudioEngine()


def test_a_song_from_memory_is_logged_without_a_missing_path(
    monkeypatch, caplog
):
    engine = _engine(monkeypatch)
    with caplog.at_level(logging.INFO):
        engine.load_audio(np.zeros((2 * RATE, 2), np.float32), RATE)
    assert (
        f"Loaded audio: a song held in memory ({RATE} Hz, 2.0 s)" in caplog.text
    )
    assert "None" not in caplog.text


def test_a_song_from_a_file_is_logged_with_its_path_and_seconds(
    monkeypatch, caplog
):
    engine = _engine(monkeypatch)
    with caplog.at_level(logging.INFO):
        engine.load_audio(
            np.zeros((3 * RATE, 2), np.float32), RATE, path="song.wav"
        )
    assert f"Loaded audio: song.wav ({RATE} Hz, 3.0 s)" in caplog.text
