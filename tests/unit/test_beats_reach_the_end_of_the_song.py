import librosa
import numpy as np
import pytest

from korshmer.audio_processing import groove
from korshmer.processing import beats

RATE = 11025
HOP = 128
STEP = 43


def _pulse(count=40, silent_after=None):
    strength = np.full(count * STEP, 0.05)
    strength[STEP // 2 :: STEP] = 5.0
    strength[STEP // 2 + 1 :: STEP] = 2.0
    if silent_after is not None:
        strength[silent_after * STEP :] = 0.0
    return strength


def test_the_last_beats_stay_when_the_library_drops_the_ends(monkeypatch):
    real = librosa.beat.beat_track

    def dropping(trim=True, **how):
        tempo, frames = real(trim=False, **how)
        return tempo, frames[2:-2] if trim else frames

    monkeypatch.setattr(librosa.beat, "beat_track", dropping)

    _tempo, frames = beats.track(_pulse(), RATE, HOP)

    assert len(frames) == 40
    assert frames[-1] == pytest.approx(39 * STEP + STEP // 2, abs=1)


def test_no_beats_are_found_in_the_silence_after_a_song():
    _tempo, frames = beats.track(_pulse(silent_after=20), RATE, HOP)

    assert 18 <= len(frames) <= 20
    assert frames[-1] < 20 * STEP


def test_a_song_without_any_hit_has_no_beats():
    _tempo, frames = beats.track(np.zeros(2000), RATE, HOP)

    assert len(frames) == 0


def test_every_kick_up_to_the_last_one_is_found_for_the_master():
    rate = 44100
    time = np.arange(rate // 5) / rate
    kick = np.sin(2 * np.pi * 60 * time) * np.exp(-time * 25)
    song = np.zeros(24 * rate)
    for at in np.arange(0.25, 23.5, 0.5):
        first = int(at * rate)
        song[first : first + len(kick)] += kick

    found, hits = groove.find_beats(song, rate)

    assert found[-1] == pytest.approx(23.25, abs=0.06)
    assert hits[-1]
