import numpy as np
import pytest

from korshmer.audio_processing import mashup

RATE = mashup.SAMPLE_RATE


def _hits(places, seconds, hz, level, fall):
    out = np.zeros(int(seconds * RATE), dtype=np.float32)
    t = np.arange(RATE // 5) / RATE
    hit = level * np.sin(2 * np.pi * hz * t) * np.exp(-t * fall)
    for place in places:
        at = int(place * RATE)
        size = min(len(hit), len(out) - at)
        out[at : at + size] += hit[:size].astype(np.float32)
    return out


def _song(bpm, seconds=64.0):
    beat = 60.0 / bpm
    beats = np.arange(0.3, seconds - 0.5, beat)
    middle = (beats > seconds * 0.4) & (beats < seconds * 0.65)
    kicks = _hits(beats[~middle], seconds, 60.0, 0.8, 25.0)
    off = _hits(beats + beat / 2, seconds, 5000.0, 0.15, 60.0)
    loud = _hits(beats[middle] + beat / 2, seconds, 900.0, 0.6, 40.0)
    kicks += sum(
        _hits(beats[~middle], seconds, hz, 0.12, 90.0)
        for hz in (300.0, 900.0, 2500.0, 6000.0)
    )
    noise = np.random.default_rng(1).normal(size=len(kicks)) * 1e-3
    mono = kicks + off + loud + noise.astype(np.float32)
    return np.repeat(mono[:, None], 2, axis=1), beats


@pytest.mark.parametrize("bpm", [92.0, 121.0, 128.0])
def test_a_break_on_the_off_beat_does_not_move_the_grid(bpm):
    audio, beats = _song(bpm)

    found = mashup.find_beats(audio, 120.0)

    far = np.abs(found[:, None] - beats[None, :]).min(axis=1)
    inside = found < beats[-1]
    assert np.max(far[inside]) < 0.03
    assert 60.0 / np.median(np.diff(found)) == pytest.approx(bpm, abs=0.1)


def test_a_song_that_speeds_up_keeps_its_own_beats():
    gaps = np.linspace(0.6, 0.45, 110)
    beats = 0.3 + np.cumsum(gaps)
    mono = _hits(beats, beats[-1] + 1.0, 60.0, 0.8, 25.0)
    audio = np.repeat(mono[:, None], 2, axis=1)

    found = mashup.find_beats(audio, 110.0)

    assert np.ptp(np.diff(found)) > 0.08
