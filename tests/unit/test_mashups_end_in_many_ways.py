import numpy as np
import pytest

from korshmer.audio_processing import (
    mashup,
    mashup_endings as endings,
    mashup_tension as tension,
)
from korshmer.audio_processing.mashup import Part

RATE = mashup.SAMPLE_RATE
BEAT = RATE // 2
BAR = 4 * BEAT
BARS = 8


def _played(bars=BARS):
    time = np.arange(bars * BAR) / RATE
    chord = sum(np.sin(2 * np.pi * hz * time) for hz in (220.0, 277.2, 330.0))
    wave = 0.08 * chord + 0.1 * np.sin(2 * np.pi * 55.0 * time)
    drum = np.random.default_rng(3).normal(size=RATE // 20) * 0.3
    drum *= np.linspace(1.0, 0.0, len(drum))
    for beat in range(bars * 4):
        wave[beat * BEAT : beat * BEAT + len(drum)] += drum
    return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)


def _loud(audio, first, last):
    return mashup._power_db(audio[int(first * BAR) : int(last * BAR)])


def _ended(kind):
    return endings.finished(_played(), kind, BARS, BAR, float(BEAT), 3)


def _parts(bars=8, vocal=None):
    return [
        Part("chorus", 8, 0, 0, 1, 0),
        Part("outro", bars, 0, 8, vocal, 8 if vocal is not None else None),
    ]


@pytest.mark.parametrize("kind", endings.KINDS)
def test_every_ending_is_silent_at_its_last_moment_and_keeps_the_length(kind):
    played = _played()

    out = endings.finished(played, kind, BARS, BAR, float(BEAT), 3)

    assert out.shape == played.shape and np.isfinite(out).all()
    assert np.abs(out[-20:]).max() < 1e-3
    assert _loud(out, 7.75, 8) < _loud(played, 7.75, 8) - 12.0


@pytest.mark.parametrize("kind", [k for k in endings.KINDS if k != "fade"])
def test_a_song_keeps_its_strength_until_the_ending_starts(kind):
    out = _ended(kind)

    assert _loud(out, 0, 2) == pytest.approx(_loud(_played(), 0, 2), abs=0.1)
    if kind != "strip":
        assert _loud(out, 2, 5) == pytest.approx(
            _loud(_played(), 2, 5), abs=0.1
        )


@pytest.mark.parametrize("kind", ["hit", "stutter", "scratch", "strip"])
def test_a_last_hit_lands_on_the_first_beat_and_rings(kind):
    out = _ended(kind)

    landed = _loud(out, 6, 6.25)
    assert landed > _loud(out, 5.75, 6) - 3.0
    assert landed > _loud(out, 6.5, 6.75) + 3.0 > _loud(out, 7, 7.25) + 3.0


def test_an_echo_grows_weaker_with_every_beat():
    out = _ended("echo")

    levels = [_loud(out, 6 + n / 4, 6.25 + n / 4) for n in range(6)]
    assert all(np.diff(levels) < -2.0)


def test_a_record_that_stops_sinks_in_pitch():
    out = _ended("stop")

    def pitch(first):
        piece = out[int(first * BAR) :][: BAR // 8, 0]
        power = np.abs(np.fft.rfft(piece * np.hanning(len(piece)), RATE))
        return int(np.argmax(power[90:400])) + 90

    assert pitch(5.5) in range(217, 334)
    assert pitch(6.4) < 0.8 * pitch(5.5)


def test_layers_leave_before_the_last_hit():
    out = _ended("strip")

    assert _loud(out, 5.5, 6) < _loud(_played(), 5.5, 6) - 4.0


def test_the_last_chord_is_the_one_the_song_rests_on():
    time = np.arange(BEAT) / RATE

    def chord(hz):
        wave = sum(np.sin(2 * np.pi * h * time) for h in hz)
        return np.repeat(0.1 * wave[:, None], 2, axis=1).astype(np.float32)

    home, away = chord((220.0, 261.6, 330.0)), chord((233.1, 311.1, 370.0))
    tail = np.concatenate([home, away, home, home])

    assert np.array_equal(endings.last_chord(tail, BEAT, BEAT), home)


def test_different_mashups_end_in_different_ways():
    found = {endings.kind_for(_parts(), [f"a{n}", f"b{n}"]) for n in range(200)}

    assert found == set(endings.KINDS)
    again = {endings.kind_for(_parts(), ["a", "b"]) for _ in range(3)}
    assert len(again) == 1


def test_an_ending_never_cuts_a_singer_or_a_short_last_part():
    assert endings.kind_for(_parts(4), ["a", "b"]) == "fade"
    for n in range(20):
        assert endings.kind_for(_parts(8, 1), [f"a{n}", "b"]) == "fade"


def test_only_a_fade_lets_the_energy_sink_before_the_end():
    course = tension.plan_of(_parts())

    strong = endings.kept_strong(course, "hit")

    assert strong.energy[-8:].min() >= endings.KEPT_ENERGY
    assert endings.kept_strong(course, "fade") is course
    assert np.array_equal(strong.energy[:8], course.energy[:8])


def test_silence_stays_silent_at_the_end():
    silent = np.zeros((BARS * BAR, 2), dtype=np.float32)

    for kind in endings.KINDS:
        out = endings.finished(silent, kind, BARS, BAR, float(BEAT))
        assert not np.any(out)
