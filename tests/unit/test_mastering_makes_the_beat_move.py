import numpy as np
from scipy.signal import butter, lfilter, sosfiltfilt

from korshmer.audio_processing.groove import (
    GrooveSettings,
    apply_groove,
    find_beats,
)
from korshmer.audio_processing.smart_mastering import (
    STAGE_GROOVE,
    SmartMastering,
    SmartMasteringConfig,
)

RATE = 44100
BEAT = 0.5
FIRST_KICK = 0.25
NO_GROOVE = {
    "groove_pump_db": 0.0,
    "groove_kick_db": 0.0,
    "groove_bass_duck_db": 0.0,
}


def _pink(count, seed):
    white = np.random.default_rng(seed).normal(0, 1, count)
    return lfilter(
        [0.049922035, -0.095993537, 0.050612699, -0.004408786],
        [1, -2.494956002, 2.017265875, -0.522189400],
        white,
    )


def _kick_times(seconds):
    return np.arange(FIRST_KICK, seconds - BEAT, BEAT)


def _dance_song(seconds=12):
    time = np.arange(int(seconds * RATE)) / RATE
    kick = np.zeros_like(time)
    for start in _kick_times(seconds):
        since = time - start
        on = (since >= 0) & (since < 0.3)
        sweep = 50 + 70 * np.exp(-since[on] * 35)
        kick[on] = np.sin(2 * np.pi * np.cumsum(sweep) / RATE) * np.exp(
            -since[on] * 12
        )
    pad = 0.15 * _pink(time.shape[0], 1)
    bass = 0.1 * np.sin(2 * np.pi * 55.0 * time)
    mix = 0.5 * kick + pad + bass
    return np.stack([mix, mix]) * 0.5


def _band_db(audio, low, high, start, stop):
    if high is None:
        sos = butter(4, low, "high", fs=RATE, output="sos")
    else:
        sos = butter(4, [low, high], "band", fs=RATE, output="sos")
    band = sosfiltfilt(sos, audio.mean(axis=0))
    part = band[int(start * RATE) : int(stop * RATE)]
    return 10 * np.log10(np.mean(part**2))


def _pump_db(audio, seconds=12):
    dips = [
        _band_db(audio, 400, None, kick - 0.06, kick - 0.01)
        - _band_db(audio, 400, None, kick + 0.06, kick + 0.14)
        for kick in _kick_times(seconds)[2:]
    ]
    return float(np.mean(dips))


def _kick_db(audio, seconds=12):
    return float(
        np.mean(
            [
                _band_db(audio, 40, 140, kick, kick + 0.05)
                for kick in _kick_times(seconds)[2:]
            ]
        )
    )


def test_the_beats_are_found_on_the_kicks():
    song = _dance_song()
    anchors, hits = find_beats(song.mean(axis=0), RATE)
    kicks = _kick_times(12)
    assert abs(np.median(np.diff(anchors)) - BEAT) < 0.02
    assert hits.mean() > 0.8
    misses = [np.min(np.abs(kicks - anchor)) for anchor in anchors[hits]]
    assert np.median(misses) < 0.03


def test_the_music_between_the_kicks_pumps_gently():
    song = _dance_song()
    settings = GrooveSettings()
    out = apply_groove(song, RATE, settings)
    added = _pump_db(out) - _pump_db(song)
    assert 0.5 * settings.pump_db < added < 1.5 * settings.pump_db


def test_the_kick_hits_harder():
    song = _dance_song()
    out = apply_groove(song, RATE)
    assert _kick_db(out) > _kick_db(song) + 1.0


def test_the_bass_steps_back_after_the_kick_and_swells_again():
    song = _dance_song()
    out = apply_groove(song, RATE)
    change = []
    for offset in (0.12, 0.4):
        before = np.mean(
            [
                _band_db(song, 40, 140, kick + offset, kick + offset + 0.03)
                for kick in _kick_times(12)[2:]
            ]
        )
        after = np.mean(
            [
                _band_db(out, 40, 140, kick + offset, kick + offset + 0.03)
                for kick in _kick_times(12)[2:]
            ]
        )
        change.append(after - before)
    assert change[0] < -0.5
    assert change[1] > change[0] + 0.5


def test_music_without_a_beat_is_left_alone():
    pad = 0.2 * np.stack([_pink(8 * RATE, 3), _pink(8 * RATE, 4)])
    assert np.array_equal(apply_groove(pad, RATE), pad)


def test_a_mono_song_stays_mono():
    song = _dance_song()[0]
    out = apply_groove(song, RATE)
    assert out.shape == song.shape


def test_the_master_pumps_and_punches_more_with_the_groove():
    song = _dance_song()
    grooved, _ = SmartMastering().process(song, sr=RATE)
    plain, _ = SmartMastering(SmartMasteringConfig(**NO_GROOVE)).process(
        song, sr=RATE
    )
    assert _pump_db(grooved) > _pump_db(plain) + 0.5
    assert _kick_db(grooved) > _kick_db(plain)


def test_the_groove_can_be_turned_off():
    mastering = SmartMastering(SmartMasteringConfig(**NO_GROOVE))
    assert STAGE_GROOVE not in mastering._enabled_stages()
    assert STAGE_GROOVE in SmartMastering()._enabled_stages()


def test_a_clip_shorter_than_one_beat_has_no_beats():
    clip = np.random.default_rng(3).normal(0, 1, 8192)

    kicks, hits = find_beats(clip, RATE)

    assert kicks.shape[0] == 0
    assert hits.shape[0] == 0
