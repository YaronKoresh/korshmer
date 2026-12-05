import numpy as np
import pyloudnorm as pyln
import pytest
from scipy.signal import (
    butter,
    firwin,
    lfilter,
    resample_poly,
    sosfilt,
    sosfiltfilt,
    welch,
)

from korshmer.audio_processing import smart_mastering
from korshmer.audio_processing.smart_mastering import (
    LimiterParams,
    SmartMastering,
    SmartMasteringConfig,
)

RATE = 44100
TARGET_LUFS = SmartMasteringConfig().target_lufs
CHECKED_HZ = (60.0, 120.0, 300.0, 3000.0, 12000.0)


def _pink(count, seed):
    white = np.random.default_rng(seed).normal(0, 1, count)
    return lfilter(
        [0.049922035, -0.095993537, 0.050612699, -0.004408786],
        [1, -2.494956002, 2.017265875, -0.522189400],
        white,
    )


def _song(seconds=10, mud_db=0.0):
    time = np.arange(int(seconds * RATE)) / RATE
    phase = np.mod(time, 0.5)
    sweep = 50 + 60 * np.exp(-phase * 30)
    kick = np.sin(2 * np.pi * np.cumsum(sweep) / RATE) * np.exp(-phase * 9)
    bass = 0.08 * np.sin(2 * np.pi * 55.0 * time) * (np.mod(time, 1.0) < 0.3)
    pad = 0.2 * _pink(time.shape[0], 1)
    if mud_db:
        mud = sosfiltfilt(
            butter(2, [220, 420], "band", fs=RATE, output="sos"), pad
        )
        pad = pad + (10 ** (mud_db / 20) - 1) * mud
    hats = sosfilt(
        butter(4, 6000, "high", fs=RATE, output="sos"), _pink(time.shape[0], 2)
    ) * (0.3 * np.exp(-np.mod(time, 0.125) * 40))
    mix = 0.25 * kick + bass + pad + hats
    side = 0.02 * _pink(time.shape[0], 3)
    return np.stack([mix + side, mix - side]) * 0.4


def _above_target_db(mastering, audio):
    level, freqs = mastering._heard_spectrum(audio, 1 / 3)
    wanted = mastering._build_target_spectrum(freqs) + mastering._tone_curve(
        freqs
    )
    above = level - wanted
    middle = above[(freqs >= 500) & (freqs <= 2000)].mean()
    return {
        hz: above[np.argmin(np.abs(freqs - hz))] - middle for hz in CHECKED_HZ
    }


@pytest.fixture(scope="module")
def mastered():
    mastering = SmartMastering()
    out, _ = mastering.process(_song(), sr=RATE)
    return mastering, out


def test_the_master_lands_on_the_tone_it_aims_for(mastered):
    mastering, out = mastered
    for hz, above in _above_target_db(mastering, out).items():
        assert abs(above) < mastering.tone_room_db, hz


def test_the_master_reaches_its_loudness_after_the_peak_guard(mastered):
    _mastering, out = mastered
    loudness = pyln.Meter(RATE).integrated_loudness(out.T)
    assert loudness == pytest.approx(TARGET_LUFS, abs=0.25)


def test_the_tone_aims_for_rich_bass_clean_mids_and_sparkling_highs():
    mastering = SmartMastering()
    freqs = np.array([80.0, 120.0, 300.0, 1000.0, 3000.0, 16000.0])
    tone = dict(zip(freqs, mastering._tone_curve(freqs), strict=True))
    assert tone[80.0] > tone[1000.0] + 2.0
    assert tone[120.0] > tone[1000.0]
    assert tone[300.0] < tone[1000.0]
    assert tone[3000.0] > tone[1000.0] + 2.0
    assert tone[16000.0] > tone[1000.0] + 3.5


def test_muddy_low_mids_are_cleaned_up(mastered):
    clean_mastering, clean = mastered
    mastering = SmartMastering()
    out, _ = mastering.process(_song(mud_db=8.0), sr=RATE)
    left = _above_target_db(mastering, out)[300.0]
    assert left < _above_target_db(clean_mastering, clean)[300.0] + 3.0


def _side_to_mid_db(audio, low, high):
    sos = butter(2, [low, high], "band", fs=RATE, output="sos")
    side = sosfiltfilt(sos, (audio[0] - audio[1]) / 2)
    mid = sosfiltfilt(sos, (audio[0] + audio[1]) / 2)
    return 10 * np.log10(np.mean(side**2) / np.mean(mid**2))


def test_the_middle_stays_focused_while_the_highs_get_wider():
    mastering = SmartMastering()
    noise = np.random.default_rng(4).normal(0, 0.1, (2, 3 * RATE))
    mix = np.stack([noise[0] + 0.3 * noise[1], noise[0] - 0.3 * noise[1]])
    out = mastering._stereo_widen(mix)
    for low, high in ((300, 1200), (1200, 2400)):
        assert _side_to_mid_db(out, low, high) == pytest.approx(
            _side_to_mid_db(mix, low, high), abs=0.3
        )
    assert (
        _side_to_mid_db(out, 8000, 16000)
        > _side_to_mid_db(mix, 8000, 16000) + 1.0
    )


def _true_peak_db(audio):
    return 20 * np.log10(np.abs(resample_poly(audio, 4, 1, axis=-1)).max())


def test_clipped_transients_do_not_overshoot_after_the_limiter():
    mastering = SmartMastering()
    p = mastering.limiter_defaults
    loud = _song() * 4.0
    out = mastering._limit_oversampled(
        mastering._limiter_prepare(loud, p), 6.0, p.ceil_db, p
    )[..., : loud.shape[-1]]
    assert _true_peak_db(out) < p.ceil_db - p.margin_db + 0.3


def test_the_fast_true_peak_meter_matches_a_reference_meter():
    audio = _song(3) * 3.0
    kernel = smart_mastering._build_oversampling_kernel(RATE, 4, 12.0)
    fast = smart_mastering._strict_true_peaks(audio, 4, kernel)
    meter = firwin(81, 0.25, window=("kaiser", 5.0))
    reference = np.maximum(
        smart_mastering._true_peaks(audio, 4, kernel),
        smart_mastering._true_peaks(audio, 4, meter),
    )
    assert np.max(np.abs(fast - reference)) < 1e-5


def test_fast_oversampling_matches_the_reference_resampler():
    audio = _song(3)
    kernel = smart_mastering._build_oversampling_kernel(RATE, 4, 12.0)
    raised = smart_mastering._raised_rate(audio, 4, kernel)
    reference = resample_poly(audio, 4, 1, axis=-1, window=kernel)
    assert np.max(np.abs(raised - reference)) < 1e-6
    lowered = smart_mastering._lowered_rate(raised, 4, kernel)
    back = resample_poly(raised, 1, 4, axis=-1, window=kernel)
    assert np.max(np.abs(lowered - back)) < 1e-6


def test_a_song_with_full_treble_skips_the_treble_harmonics_work():
    bands = []
    noise = np.random.default_rng(5).normal(0, 0.1, (2, 3 * RATE))
    progress = smart_mastering.MasteringProgress(
        lambda _p, name: bands.append(name)
    )
    out = smart_mastering.apply_exciter(noise, RATE, progress=progress)
    assert not any("band " in name for name in bands)
    assert np.array_equal(out, noise)


def test_the_tone_matching_pass_can_be_turned_off():
    song = _song(4)
    matched, _ = SmartMastering().process(song, sr=RATE)
    plain, _ = SmartMastering(SmartMasteringConfig(final_match_db=0.0)).process(
        song, sr=RATE
    )
    assert not np.allclose(matched, plain)


def _octaves_db(audio):
    mono = audio.mean(axis=0)
    freqs, power = welch(mono, RATE, nperseg=8192)
    edges = 62.5 * 2.0 ** np.arange(9)
    level = np.array(
        [
            10 * np.log10(power[(freqs >= low) & (freqs < high)].sum())
            for low, high in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    return level - level[3]


def _finished_song():
    first, _ = SmartMastering().process(_song(6), sr=RATE)
    return first


def test_a_song_that_already_sounds_right_keeps_its_tone():
    finished = _finished_song()
    again, _ = SmartMastering().process(finished, sr=RATE)
    change = _octaves_db(again) - _octaves_db(finished)
    assert np.max(np.abs(change)) < 3.5


def test_a_loud_song_is_never_made_quieter():
    finished = _finished_song()
    louder = finished * 10 ** (1.5 / 20)
    meter = pyln.Meter(RATE)
    before = meter.integrated_loudness(louder.T)
    again, _ = SmartMastering().process(louder, sr=RATE)
    assert before > TARGET_LUFS + 1.0
    assert meter.integrated_loudness(again.T) > before - 0.3


def test_keeping_the_source_loudness_can_be_turned_off():
    louder = _finished_song() * 10 ** (1.5 / 20)
    again, _ = SmartMastering(
        SmartMasteringConfig(keep_source_loudness=False)
    ).process(louder, sr=RATE)
    loudness = pyln.Meter(RATE).integrated_loudness(again.T)
    assert loudness == pytest.approx(TARGET_LUFS, abs=0.25)


def test_the_loudness_kept_from_the_source_has_a_safe_limit():
    mastering = SmartMastering()
    assert mastering._loudness_goal(-3.0) == mastering.loudest_lufs
    assert mastering._loudness_goal(-20.0) == mastering.target_lufs


def test_the_aimed_treble_falls_off_like_finished_music():
    mastering = SmartMastering()
    freqs = np.array([1000.0, 2000.0, 8000.0])
    target = mastering._build_target_spectrum(freqs)
    assert target[2] < target[1] - 8.0
    assert target[1] < target[0]


def test_the_limiter_keeps_punch_by_working_on_the_whole_band():
    assert LimiterParams().split_hz is None
