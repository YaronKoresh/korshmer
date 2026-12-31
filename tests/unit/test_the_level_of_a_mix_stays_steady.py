import numpy as np
import pytest

from korshmer.audio_processing import (
    mashup,
    mashup_builds,
    mashup_flow,
    mashup_layers,
    mashup_tension as tension,
    mashup_voice,
)

RATE = mashup.SAMPLE_RATE


def _noise(seconds, level=0.1, seed=3):
    rng = np.random.default_rng(seed)
    size = (int(seconds * RATE), 2)
    return (level * rng.normal(size=size)).astype(np.float32)


def _db(audio, first, last):
    return mashup._power_db(audio[int(first * RATE) : int(last * RATE)])


@pytest.mark.parametrize("rate", [RATE, 48000])
def test_a_loud_and_a_weak_stretch_of_a_remix_come_closer(rate):
    mix = _noise(80)
    mix[20 * RATE : 32 * RATE] *= 0.55
    mix[50 * RATE : 62 * RATE] *= 1.8

    out = mashup_voice.steadied(mix, rate)

    def swing(audio):
        return _db(audio, 52, 58) - _db(audio, 24, 29)

    assert swing(mix) > 10.0
    assert swing(out) < 5.5
    assert _db(out, 24, 29) < _db(out, 5, 15) < _db(out, 52, 58)


def test_a_steady_mix_is_left_as_it_is():
    mix = _noise(30)

    out = mashup_voice.steadied(mix)

    assert np.allclose(out, mix, atol=1e-4)


def test_silence_and_a_fade_to_nothing_are_not_lifted():
    silent = np.zeros((10 * RATE, 2), dtype=np.float32)
    fading = _noise(40)
    fading[36 * RATE :] *= 0.01

    assert not np.any(mashup_voice.steadied(silent))
    out = mashup_voice.steadied(fading)
    assert _db(out, 39, 40) < _db(out, 10, 20) - 30.0


def test_a_calm_part_is_calmer_but_never_weak():
    parts = [
        mashup.Part("verse", 8, 0, 0, 1, 0, stage="calm"),
        mashup.Part("verse", 8, 0, 8, 1, 8, stage="rise"),
        mashup.Part("chorus", 8, 0, 16, 2, 0, stage="peak"),
        mashup.Part("release", 4, 0, 24),
    ]
    bar = 2 * RATE
    level = tension.level_of(tension.plan_of(parts), 28 * bar, bar)

    assert level.max() - level.min() < 6.5
    assert level.min() < -2.0


def test_the_moment_before_a_drop_rings_and_is_not_empty():
    last = _noise(0.5)

    breath = mashup_flow.held_breath(last, RATE // 2)

    assert len(breath) == RATE // 2
    level = mashup._power_db(breath) - mashup._power_db(last)
    assert -14.0 < level < -3.0
    assert np.abs(breath[-5:]).max() < 1e-2
    assert not len(mashup_flow.held_breath(last, 0))


def test_chords_of_the_next_song_join_only_where_both_songs_agree():
    time = np.arange(2 * RATE) / RATE

    def chord(*hz):
        wave = sum(np.sin(2 * np.pi * h * time) for h in hz) * 0.1
        return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)

    home, away = chord(220.0, 277.2, 330.0), chord(233.1, 311.1, 370.0)
    beat = RATE / 2

    assert mashup_layers.agreement(home, home, beat).min() > 0.95
    assert mashup_layers.agreement(home, away, beat).max() < 0.05


@pytest.mark.parametrize("beat", [RATE // 2, RATE // 2 + 1])
def test_a_stutter_never_repeats_an_empty_slice(beat):
    bed = _noise(8, 0.1)
    for number in range(16):
        bed[number * beat : number * beat + beat // 2] *= 0.05
    bed = bed[: 16 * beat]

    out, _added = mashup_builds.shaped(
        "stutter", bed, bed, 4 * beat, float(beat), 0.1, 1
    )

    levels = [_db(out, n / 2, n / 2 + 0.5) for n in range(15)]
    assert min(levels) > _db(bed, 0, 8) - 3.0


@pytest.mark.parametrize("kind", ["stutter", "pull"])
def test_a_build_never_drops_out_before_its_last_breath(kind):
    beat = RATE / 2
    bed = _noise(16, 0.05)
    hit = _noise(0.1, 0.3, 5)
    for number in range(32):
        at = int(number * beat)
        bed[at : at + len(hit)] += hit

    out, _added = mashup_builds.shaped(
        kind, bed, bed, int(4 * beat), beat, 0.1, 1
    )

    usual = _db(bed, 0, 8)
    levels = [_db(out, 8 + n / 2, 8.5 + n / 2) for n in range(16)]
    assert min(levels) > usual - 4.0
