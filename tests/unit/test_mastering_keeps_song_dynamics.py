import numpy as np
import pytest

from korshmer.audio_processing import smart_mastering as sm
from korshmer.audio_processing.smart_mastering import (
    SmartMastering,
    SmartMasteringConfig,
)

RATE = 44100


def _music(seconds, level, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    tones = sum(
        np.sin(2 * np.pi * hz * t + rng.uniform(0, 6)) / k
        for k, hz in enumerate((110.0, 220.0, 330.0, 440.0, 660.0, 880.0), 1)
    )
    hits = np.zeros_like(t)
    for start in np.arange(0.0, seconds, 0.5):
        first = int(start * RATE)
        burst = rng.normal(size=int(0.05 * RATE)) * np.exp(
            -np.arange(int(0.05 * RATE)) / (0.01 * RATE)
        )
        hits[first : first + len(burst)] += burst[: len(hits) - first]
    mono = level * (0.3 * tones + 0.6 * hits)
    return np.stack([mono, 0.9 * mono])


def _song(verse=0.08, chorus=0.4, seconds=12.0):
    return np.concatenate(
        [_music(seconds, verse, 1), _music(seconds, chorus, 2)], axis=1
    )


def _section_gap(master, y):
    half = y.shape[-1] // 2
    edge = int(2 * RATE)
    verse = master._measure_lufs(y[:, edge : half - edge])
    chorus = master._measure_lufs(y[:, half + edge : -edge])
    return chorus - verse


def _master(**settings):
    return SmartMastering(SmartMasteringConfig(sample_rate=RATE, **settings))


def test_loudness_range_spans_quiet_and_loud_parts():
    contour = np.array([-30.0] * 10 + [-20.0] * 10)
    assert SmartMastering._loudness_range(contour) == pytest.approx(10.0)


def test_loudness_range_of_silence_is_unknown():
    assert SmartMastering._loudness_range(np.full(10, -120.0)) is None


def test_contour_follows_a_step_in_level():
    master = _master()
    y = _song()
    contour = master._loudness_contour(y)
    hop = int(RATE * sm.CONTOUR_HOP_S)
    half = y.shape[-1] // 2 // hop
    gap = np.median(contour[half + 6 :]) - np.median(contour[: half - 6])
    assert gap == pytest.approx(20 * np.log10(5.0), abs=1.0)


def test_flattened_sections_get_their_difference_back():
    master = _master()
    y = _song()
    wanted = master._loudness_contour(y)
    flat = _song(verse=0.2, chorus=0.4)
    kept = master._keep_contour(flat, wanted)

    assert _section_gap(master, flat) < 7.0
    assert _section_gap(master, kept) == pytest.approx(
        min(_section_gap(master, y), _section_gap(master, flat) + 6.0), abs=1.5
    )
    assert master._measure_lufs(kept) == pytest.approx(
        master._measure_lufs(flat), abs=0.1
    )


def test_contour_is_left_alone_when_turned_off_or_unknown():
    y = _song()
    master = _master(keep_dynamics=0.0)
    assert master._keep_contour(y, master._loudness_contour(y)) is y
    assert _master()._keep_contour(y, None) is y
    assert _master()._keep_contour(y, np.zeros(3)) is y


def test_goal_backs_off_when_limiting_would_flatten_the_song():
    master = _master()
    y = master._apply_lufs(_song(verse=0.15, chorus=0.4), -18.0)
    master._source_range = master._loudness_range(master._loudness_contour(y))
    master._goal_lufs = -3.0

    goal = master._goal_for_range(y)

    assert -3.0 - sm.MAX_GOAL_DROP_LU <= goal < -3.5


def test_goal_stays_when_dynamics_are_not_kept():
    master = _master(keep_dynamics=0.0)
    y = master._apply_lufs(_song(), -18.0)
    master._source_range = 12.0
    master._goal_lufs = -6.0
    assert master._goal_for_range(y) == -6.0


def _flatten_sections(audio, sr, *args, **kwargs):
    half = audio.shape[-1] // 2
    out = np.array(audio, copy=True)
    verse = np.sqrt(np.mean(out[:, :half] ** 2))
    chorus = np.sqrt(np.mean(out[:, half:] ** 2))
    out[:, :half] *= chorus / verse
    return out


@pytest.fixture(scope="module")
def mastered():
    patch = pytest.MonkeyPatch()
    patch.setattr(sm, "heal", _flatten_sections)
    try:
        y = _song()
        kept, _ = _master().process(y.copy(), RATE)
        flat, _ = _master(keep_dynamics=0.0).process(y.copy(), RATE)
    finally:
        patch.undo()
    return y, kept, flat


def test_mastering_gives_back_the_chorus_lift_a_stage_took(mastered):
    y, kept, flat = mastered
    meter = _master()
    assert _section_gap(meter, flat) < 3.0
    wanted = min(_section_gap(meter, y), sm.MAX_RIDE_DB)
    assert _section_gap(meter, kept) >= wanted - 1.0


def test_kept_dynamics_still_respect_the_peak_ceiling(mastered):
    _, kept, _ = mastered
    assert 20 * np.log10(np.abs(kept).max()) <= sm.EXPORT_TRUE_PEAK_CEILING_DB
