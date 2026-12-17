import numpy as np
import pytest
import soundfile as sf

from korshmer.audio_processing import core_analysis, voice_room
from korshmer.audio_processing.stem_session import mix_render_with_clips

RATE = 44100


def _tone(hz, seconds, level):
    t = np.arange(int(RATE * seconds)) / RATE
    wave = level * np.sin(2 * np.pi * hz * t)
    return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)


def _clip(path, audio, kind):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return {"path": str(path), "start": 0.0, "kind": kind}


def _level(audio):
    return 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-12)


def test_music_steps_back_in_the_voice_range_while_the_voice_sounds():
    music = _tone(1000.0, 2.0, 0.3)
    voice = _tone(440.0, 2.0, 0.3)

    out = voice_room.make_room(music, voice, RATE, 3.0, 0.5)

    middle = slice(RATE // 2, 3 * RATE // 2)
    assert _level(out[middle]) == pytest.approx(
        _level(music[middle]) - 3.0, abs=0.6
    )


def test_bass_under_a_voice_is_almost_untouched():
    bass = _tone(60.0, 2.0, 0.3)
    voice = _tone(440.0, 2.0, 0.3)

    out = voice_room.make_room(bass, voice, RATE, 3.0, 0.5)

    assert _level(out) == pytest.approx(_level(bass) - 0.5, abs=0.4)


def test_music_is_left_alone_while_the_voice_rests():
    music = _tone(1000.0, 2.0, 0.3)
    voice = _tone(440.0, 2.0, 0.3)
    voice[RATE:] = 0.0

    out = voice_room.make_room(music, voice, RATE, 3.0, 0.5)

    assert np.allclose(out[-RATE // 2 :], music[-RATE // 2 :], atol=1e-3)
    assert np.array_equal(
        voice_room.make_room(music, np.zeros_like(voice), RATE, 3.0, 0.5),
        music,
    )


def test_the_exported_mix_makes_room_for_a_vocal_clip(tmp_path):
    music = _tone(1000.0, 2.0, 0.2)
    voice = _tone(440.0, 2.0, 0.2)
    clips = [
        _clip(tmp_path / "music.wav", music, "music"),
        _clip(tmp_path / "voice.wav", voice, "vocals"),
    ]

    path = mix_render_with_clips(None, clips, tmp_path / "mix.wav")

    mix, _rate = sf.read(path)
    left_of_music = (
        mix[RATE // 2 : 3 * RATE // 2] - voice[RATE // 2 : 3 * RATE // 2]
    )
    assert _level(left_of_music) == pytest.approx(
        _level(music) - voice_room.MIX_VOICE_DB, abs=0.6
    )


def test_a_mix_without_a_vocal_clip_is_a_plain_sum(tmp_path):
    first = _tone(1000.0, 1.0, 0.2)
    second = _tone(300.0, 1.0, 0.2)
    clips = [
        _clip(tmp_path / "a.wav", first, "music"),
        _clip(tmp_path / "b.wav", second, "audio"),
    ]

    path = mix_render_with_clips(None, clips, tmp_path / "mix.wav")

    mix, _rate = sf.read(path)
    assert np.allclose(mix, first + second, atol=1e-4)


def test_a_vocal_clip_alone_is_exported_as_it_is(tmp_path):
    voice = _tone(440.0, 1.0, 0.2)
    clips = [_clip(tmp_path / "voice.wav", voice, "vocals")]

    path = mix_render_with_clips(None, clips, tmp_path / "mix.wav")

    mix, _rate = sf.read(path)
    assert np.allclose(mix, voice, atol=1e-4)


def _vowel(pitch, seconds=1.0):
    """A buzzing voice with one strong formant near 1000 Hz."""
    t = np.arange(int(RATE * seconds)) / RATE
    out = np.zeros_like(t)
    for number in range(1, 40):
        hz = pitch * number
        out += np.exp(-(((hz - 1000.0) / 250.0) ** 2)) * np.sin(
            2 * np.pi * hz * t
        )
    return (0.2 * out / np.abs(out).max()).astype(np.float32)


def _strongest_hz(audio):
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), 1.0 / RATE)
    smooth = np.convolve(spectrum, np.ones(600) / 600, "same")
    return float(freqs[int(np.argmax(smooth))])


def test_a_shifted_voice_keeps_its_formant_and_changes_its_pitch():
    voice = _vowel(150.0)

    shifted = core_analysis.shifted_keeping_formants(voice, RATE, 5)

    assert shifted.shape == voice.shape
    assert _strongest_hz(shifted) == pytest.approx(
        _strongest_hz(voice), rel=0.12
    )
    import librosa

    pitch = float(np.median(librosa.yin(shifted, fmin=80, fmax=400, sr=RATE)))
    assert pitch == pytest.approx(150.0 * 2 ** (5 / 12), rel=0.04)
