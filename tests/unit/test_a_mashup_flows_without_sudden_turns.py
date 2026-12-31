import numpy as np
import pytest

from korshmer.audio_processing import (
    dynamic_eq,
    mashup,
    mashup_flow as flow,
    mashup_tension as tension,
)
from korshmer.audio_processing.mashup import Part

RATE = mashup.SAMPLE_RATE
BEAT = RATE // 2
BAR = 4 * BEAT


def _sung(kind, bars, at, singer=1):
    return Part(kind, bars, 0, at, singer, at)


def _song():
    return [
        Part("intro", 8, 0, 0),
        _sung("verse", 8, 8),
        _sung("chorus", 8, 16, 2),
        Part("break", 4, 0, 24),
        _sung("verse", 8, 28),
        _sung("chorus", 8, 36, 2),
        Part("outro", 8, 0, 44),
    ]


def _noise(bars, level=0.1, seed=3):
    rng = np.random.default_rng(seed)
    return (level * rng.normal(size=(bars * BAR, 2))).astype(np.float32)


def _bar_db(audio, bar):
    return mashup._power_db(audio[bar * BAR : (bar + 1) * BAR])


def _tilt(audio):
    powers = dynamic_eq.band_levels(audio, RATE).mean(axis=0)
    return 10 * np.log10(powers[6:8].sum() / powers[1:3].sum())


def test_no_part_of_a_mashup_is_left_with_only_its_bass():
    plan = tension.plan_of(_song())
    music = _noise(52)

    out = tension.shaped(music, plan, BAR)

    usual = _tilt(music)
    for first, count in plan.spans[1:-1]:
        for bar in range(first, first + count - 2):
            tilt = _tilt(out[bar * BAR : (bar + 1) * BAR])
            assert tilt == pytest.approx(usual, abs=4.0)


def test_the_opening_of_a_mashup_grows_from_both_ends_of_the_sound():
    plan = tension.plan_of(_song())
    music = _noise(52)

    out = tension.shaped(music, plan, BAR)

    def lost(band, bar):
        here = slice(bar * BAR, (bar + 1) * BAR)
        before, after = (
            dynamic_eq.band_levels(audio[here], RATE).mean(axis=0)[band]
            for audio in (music, out)
        )
        return 10 * np.log10(before / after)

    assert lost(0, 1) > lost(4, 1) + 5.0
    assert lost(-1, 1) > lost(4, 1) + 5.0


def test_energy_never_falls_at_once_after_a_peak():
    parts = [_sung("verse", 8, 0), _sung("chorus", 8, 8)]
    parts += [_sung("verse", 8, 16), _sung("chorus", 8, 24)]

    plan = tension.plan_of(parts)

    assert plan.falls == (16,)
    assert np.diff(plan.energy).min() >= -tension.MOST_FALL - 1e-9
    assert plan.energy[16] > 0.8 > plan.energy[19]


def test_a_mashup_holds_the_planned_level_and_keeps_its_peaks():
    plan = tension.plan_of(_song())
    planned = tension.level_of(plan, 52 * BAR, BAR)
    places = np.arange(len(planned)) * dynamic_eq.HOP
    curve = np.interp(np.arange(52 * BAR), places, planned)
    mix = _noise(52) * (10 ** (curve / 20))[:, None].astype(np.float32)
    uneven = mix.copy()
    uneven[11 * BAR : 14 * BAR] *= 0.6
    uneven[38 * BAR : 41 * BAR] *= 1.6

    out = uneven * flow.ride(uneven, plan, BAR)[:, None]

    for bar in (12, 39):
        off = _bar_db(out, bar) - _bar_db(mix, bar)
        assert abs(off - (_bar_db(out, 21) - _bar_db(mix, 21))) < 1.7
    assert _bar_db(out, 20) > _bar_db(out, 9) + 3.0


def test_a_silent_mix_is_left_silent():
    silent = np.zeros((52 * BAR, 2), dtype=np.float32)

    gains = flow.ride(silent, tension.plan_of(_song()), BAR)

    assert np.isfinite(gains).all() and not np.any(silent * gains[:, None])


def _drummed(first, last, bars):
    rng = np.random.default_rng(5)
    out = np.zeros((bars * BAR, 2), dtype=np.float32)
    hit = rng.normal(size=(RATE // 20, 2)) * 0.4
    hit *= np.exp(-np.arange(len(hit)) / (RATE / 100))[:, None]
    for beat in range(first * 4, last * 4):
        out[beat * BEAT : beat * BEAT + len(hit)] += hit.astype(np.float32)
    return out


def test_drums_that_stop_after_a_peak_leave_slowly():
    parts = [_sung("verse", 8, 0), _sung("chorus", 8, 8)]
    parts += [_sung("verse", 8, 16), _sung("chorus", 8, 24)]
    plan = tension.plan_of(parts)
    time = np.arange(32 * BAR) / RATE
    held = np.repeat(0.05 * np.sin(2 * np.pi * 220 * time)[:, None], 2, axis=1)
    held = held.astype(np.float32)
    stopping = held + _drummed(0, 16, 32)

    out = flow.carried(stopping, plan, BAR)

    added = [
        mashup._rms(
            out[b * BAR : (b + 1) * BAR] - held[b * BAR : (b + 1) * BAR]
        )
        for b in range(16, 20)
    ]
    assert added[0] > 0.3 * mashup._rms(_drummed(0, 1, 1))
    assert added == sorted(added, reverse=True) and added[3] < added[0] / 4
    assert np.array_equal(out[: 16 * BAR], stopping[: 16 * BAR])
    assert np.array_equal(out[20 * BAR :], stopping[20 * BAR :])


def test_drums_that_go_on_after_a_peak_are_left_alone():
    plan = tension.Plan(
        np.ones(16), (), np.zeros(16, dtype=bool), ((0, 8), (8, 8)), (), (8,)
    )
    music = _drummed(0, 16, 16)

    assert np.array_equal(flow.carried(music, plan, BAR), music)


def _voices(first_end, second_start, bars):
    time = np.arange(bars * BAR) / RATE
    voice = 0.2 * np.sin(2 * np.pi * 440 * time)
    voice[int(first_end * BAR) : int(second_start * BAR)] = 0.0
    return np.repeat(voice[:, None], 2, axis=1).astype(np.float32)


def test_a_voice_rings_out_and_the_next_voice_grows_in():
    parts = [_sung("verse", 8, 0), _sung("chorus", 8, 8, 2)]
    vocal = _voices(7.75, 8.25, 16)

    out = flow.voice_turns(vocal, parts, BAR, BEAT)

    level = mashup._rms(vocal[:BAR])
    ring = mashup._rms(out[int(7.76 * BAR) : int(8.0 * BAR)])
    rise = [
        mashup._rms(out[int(a * BAR) : int((a + 0.1) * BAR)])
        for a in (7.3, 8.14)
    ]
    assert level > ring > 0.1 * level
    assert level > rise[1] > 0.1 * level
    assert not np.any(out[: 7 * BAR])
    assert not np.any(out[11 * BAR :])


def test_a_voice_that_goes_on_gets_no_turn():
    parts = [_sung("verse", 8, 0), _sung("chorus", 8, 8)]

    assert flow.turns_of(parts) == [(0, False, True)]
    assert not np.any(
        flow.voice_turns(np.zeros((16 * BAR, 2)), parts, BAR, BEAT)
    )


def test_every_new_voice_is_announced_by_the_music():
    parts = [
        Part("intro", 8, 0, 0),
        _sung("chorus", 8, 8, 1),
        _sung("chorus", 8, 16, 2),
        _sung("chorus", 8, 24, 3),
    ]
    plan = tension.plan_of(parts)
    music = np.full((32 * BAR, 2), 0.1, dtype=np.float32)

    added = np.abs(tension.soft_turns(music, plan, BAR))

    landings = {first + bars for first, bars in plan.builds}
    assert landings | set(plan.turns) == {8, 16, 24}
    for at in plan.turns:
        early = added[(at - 2) * BAR : (at - 1) * BAR].mean()
        late = added[(at - 1) * BAR : at * BAR].mean()
        if at in plan.eased:
            assert early > 1.5 * late > 0.0
        else:
            assert late > 1.5 * early > 0.0


def test_nothing_grows_before_a_calm_verse():
    calm = Part("verse", 8, 1, 8, 1, 8, stage="calm")
    rise = Part("verse", 8, 1, 16, 1, 16, stage="rise")
    peak = Part("chorus", 8, 1, 24, 1, 24, stage="peak")
    parts = [Part("intro", 8, 0, 0), calm, rise, peak]

    plan = tension.plan_of(parts)

    assert plan.eased == (8,)
    assert [first + bars for first, bars in plan.builds] == [24]


def test_the_music_fills_the_place_of_a_resting_voice():
    vocal = _voices(3, 5, 8)
    music = np.full((8 * BAR, 2), 0.1, dtype=np.float32)

    out = flow.filled(music, vocal)

    assert mashup._rms(out[int(3.5 * BAR) : int(4.5 * BAR)]) > 0.14
    for first, last in ((0, 3), (5, 8)):
        assert np.allclose(out[first * BAR : last * BAR], 0.1, atol=1e-4)
    assert np.array_equal(flow.filled(music, 0 * vocal), music)
