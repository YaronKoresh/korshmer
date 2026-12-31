import numpy as np
import pytest
import soundfile as sf

from korshmer.audio_processing import (
    groove,
    mashup_voice,
    mix_profiles,
    render_polish,
    smart_mastering,
    smart_mixing,
    voice_room,
)
from korshmer.audio_processing.stem_session import mix_render_with_clips

RATE = 44100
FLAT = 1.5


def _noise(seconds, seed=0, side=0.3):
    rng = np.random.default_rng(seed)
    size = int(seconds * RATE)
    middle = rng.standard_normal(size)
    apart = side * rng.standard_normal(size)
    return np.stack([middle + apart, middle - apart], axis=1).astype(np.float32)


def _shaped(shape_db, seconds=6, seed=0, side=0.3):
    from korshmer.audio_processing import dynamic_eq

    audio = _noise(seconds, seed, side)
    for _turn in range(3):
        far = np.asarray(shape_db) - mix_profiles.shape_of(audio, RATE)
        curve = dynamic_eq.bins_from_bands(far[None], RATE)
        gains = (10 ** (curve / 20)).astype(np.float32)
        audio = dynamic_eq.with_gains(audio, lambda _f, _c, g=gains: g)
    return 0.1 * audio / np.sqrt(np.mean(audio**2))


def _db(audio):
    return 20 * np.log10(np.sqrt(np.mean(np.square(audio))) + 1e-12)


def _speech_db(audio):
    return _db(voice_room.voice_band(audio, RATE))


def _far(audio, kind):
    shape = mix_profiles.shape_of(audio, RATE)
    return np.abs(mix_profiles.wanted(shape, kind) - shape).max()


def test_a_dull_mix_moves_toward_the_tone_of_its_genre():
    dull = _shaped((-9, -4, -5, -7, -11, -17, -21, -24, -28))

    out = mix_profiles.toned(dull, RATE, mix_profiles.MIX)

    assert _far(out, mix_profiles.MIX) < _far(dull, mix_profiles.MIX) - 3.0


def test_a_mix_with_the_tone_of_its_genre_is_left_almost_alone():
    middle = mix_profiles.usual(mix_profiles.MIX)
    near = mix_profiles.wanted(middle, mix_profiles.MIX)

    assert np.abs(mix_profiles.moves(near, mix_profiles.MIX)).max() < FLAT


def test_silence_stays_silent():
    silent = np.zeros((RATE, 2), dtype=np.float32)

    assert not np.any(mix_profiles.toned(silent, RATE, mix_profiles.MUSIC))
    assert not np.any(mix_profiles.widened(silent, RATE))


def test_a_narrow_mix_opens_up_above_the_bass_only():
    from scipy.signal import butter, sosfiltfilt

    narrow = _shaped(mix_profiles.usual(mix_profiles.MUSIC), side=0.1)

    out = mix_profiles.widened(narrow, RATE)

    def side(audio, band):
        sos = butter(4, band, "bandpass", fs=RATE, output="sos")
        return _db(sosfiltfilt(sos, audio[:, 0] - audio[:, 1]))

    assert side(out, (1500, 8000)) > side(narrow, (1500, 8000)) + 3.0
    assert side(out, (45, 100)) == pytest.approx(
        side(narrow, (45, 100)), abs=0.5
    )
    assert np.allclose(out.sum(axis=1), narrow.sum(axis=1), atol=1e-3)


def test_drums_that_bury_the_band_step_back():
    drums = 6.0 * _shaped(mix_profiles.usual(mix_profiles.MUSIC), seed=1)
    bass = _shaped(mix_profiles.usual(mix_profiles.MUSIC), seed=2)
    band = _shaped(mix_profiles.usual(mix_profiles.MUSIC), seed=3)
    buses = [render_polish.DRUMS, render_polish.BASS, render_polish.PADS]

    out = render_polish.levelled_buses(buses, [drums, bass, band], RATE)

    before = _db(drums) - _db(band)
    assert _db(out[0]) - _db(out[2]) < before - 4.0


def test_a_part_without_a_whole_band_keeps_its_own_sound():
    part = _shaped(mix_profiles.usual(mix_profiles.MUSIC))
    buses = [render_polish.PADS]

    assert render_polish.levelled_buses(buses, [part], RATE)[0] is part
    assert not render_polish.is_full_band(buses)


def _clip(path, audio, **more):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return {"path": str(path), "start": 0.0, "kind": "vocals", **more}


@pytest.mark.parametrize("level", [0.05, 1.0])
def test_a_balanced_vocal_sits_over_the_music_at_any_recorded_level(
    tmp_path, level
):
    music = 0.8 * _shaped(mix_profiles.usual(mix_profiles.MUSIC))
    voice = level * _shaped(mix_profiles.usual(mix_profiles.VOICE), seed=5)
    render = tmp_path / "render.wav"
    sf.write(str(render), music, RATE, subtype="FLOAT")
    clip = _clip(tmp_path / "voice.wav", voice, balanced=True)
    unity = mashup_voice.balanced(voice, music)

    path = mix_render_with_clips(str(render), [clip], tmp_path / "mix.wav")

    mix, _rate = sf.read(path, dtype="float32")
    share = np.linalg.lstsq(
        np.stack([unity[:, 0], music[:, 0]], axis=1), mix[:, 0], rcond=None
    )[0]
    low, high = mashup_voice.VOICE_OVER_DB
    over = _speech_db(share[0] * unity) - _speech_db(share[1] * music)
    assert low - 1.0 <= over <= high + voice_room.MIX_VOICE_DB + 1.0


def test_calm_singing_brings_the_music_down_with_it():
    music = _shaped(mix_profiles.usual(mix_profiles.MUSIC), seconds=40)
    voice = _shaped(mix_profiles.usual(mix_profiles.VOICE), 40, seed=4)
    voice[: 20 * RATE] *= 0.4

    out = mashup_voice.with_voice_energy(music, voice)

    calm, loud = slice(2 * RATE, 12 * RATE), slice(28 * RATE, 38 * RATE)
    fall = _db(music[calm]) - _db(out[calm])
    assert 2.0 < fall < 3.5
    assert _db(out[loud]) == pytest.approx(_db(music[loud]), abs=0.7)


def test_the_bass_steps_back_only_where_a_kick_really_hits():
    settings = groove.GrooveSettings(0.0, 0.0, 3.0, bass_on_kicks=True)
    beats = np.array([0.0, 0.5, 1.0])
    hits = np.array([True, False, True])

    _pump, bass, _hit = groove.groove_gains_db(beats, hits, 600, settings)

    second = 200
    assert bass[:second].min() < -2.5
    assert not np.any(bass[second + 5 : 2 * second - 10])


def test_a_mastered_mashup_keeps_calm_parts_calm_and_not_weak():
    song = _shaped(mix_profiles.usual(mix_profiles.MIX), seconds=48)
    for first in (0, 24):
        song[first * RATE : (first + 12) * RATE] *= 0.55
    config = smart_mastering.SmartMasteringConfig(
        **smart_mastering.FINISHED_RECORDS
    )

    out, _rate = smart_mastering.SmartMastering(config).process(song.T, RATE)

    out = np.asarray(out)
    out = out.T if out.shape[0] == 2 else out
    calm = _db(out[26 * RATE : 34 * RATE])
    loud = _db(out[38 * RATE : 46 * RATE])
    assert 2.5 < loud - calm < 5.0


def test_a_slope_that_was_asked_for_is_kept_as_asked():
    config = smart_mastering.SmartMasteringConfig(slope_db=1.0)

    assert smart_mastering.SmartMastering(config).genre_tone_db == 0.0
    assert smart_mastering.SmartMastering().genre_tone_db > 0.0


def test_every_genre_preset_keeps_the_voice_on_top():
    presets = smart_mixing.GenreMixingPresets()

    for genre, preset in presets.presets.items():
        levels = dict(preset["levels"])
        voice = levels.pop("vocals")
        assert voice > max(levels.values()), genre


def test_a_genre_preset_reaches_its_levels_from_any_recording():
    presets = smart_mixing.GenreMixingPresets()
    stems = [
        (gain * _noise(2, seed).T, RATE)
        for seed, gain in enumerate((0.01, 0.2, 0.05, 0.1))
    ]

    mixed = presets.apply_preset(
        stems, "phonk", smart_mixing.SmartMixingAssistant()
    )

    wanted = list(presets.get_preset("phonk")["levels"].values())
    heard = [_db(audio) for audio in mixed]
    for goal, level in zip(wanted, heard, strict=True):
        assert level - heard[0] == pytest.approx(goal - wanted[0], abs=1.0)


def test_a_short_build_sinks_step_by_step_and_the_peak_lifts():
    from korshmer.audio_processing import mashup_tension

    energy = np.array([0.7, 0.7, 0.7, 0.75, 0.8, 0.85, 1.0, 1.0])
    plan = mashup_tension.Plan(
        energy, ((2, 4),), np.zeros(8, dtype=bool), ((0, 2), (2, 4), (6, 2))
    )
    bar = 2 * RATE

    level = mashup_tension.level_of(plan, 8 * bar, bar)

    at = np.arange(len(level)) * 512 / bar
    by_bar = [level[(at >= n) & (at < n + 1)].mean() for n in range(8)]
    assert min(np.diff(by_bar)[:5]) > -3.0
    assert 1.5 < by_bar[6] - by_bar[5] < 4.0
