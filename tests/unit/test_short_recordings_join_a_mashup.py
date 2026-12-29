import numpy as np
import pytest
import soundfile as sf

from korshmer.audio_processing import mashup, smart_mastering
from korshmer.audio_processors import process_smart_mastering_file

RATE = mashup.SAMPLE_RATE


def _voice(seconds, level=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    wave = level * np.sin(2 * np.pi * 300 * t) * (np.sin(9 * t) ** 2 + 0.1)
    return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)


def _track(vocal, music=None):
    music = np.zeros_like(vocal) if music is None else music
    audio = np.hstack([vocal, music])
    has_music = bool(np.any(music))
    return mashup.Track("a", mashup.Song(100.0), audio, True, has_music)


@pytest.mark.parametrize(("seconds", "bars"), [(1.5, 8), (7.7, 8), (21.0, 11)])
def test_a_short_recording_is_repeated_on_the_bars_of_the_song(seconds, bars):
    quiet = np.zeros((RATE // 2, 2), dtype=np.float32)
    track = _track(np.concatenate([quiet, _voice(seconds), quiet]))

    placed = mashup.placed_voice(track, 120.0)

    assert len(placed.beats) == 4 * bars + 1
    assert np.allclose(np.diff(placed.beats), 0.5)
    assert placed.placed and placed.bpm == 120.0
    assert np.abs(placed.audio[: RATE // 10, 0]).max() > 0.01
    assert len(placed.audio) == pytest.approx(bars * 2 * RATE, abs=2)


def test_a_recording_with_nothing_in_it_is_not_used():
    assert mashup.placed_voice(_track(_voice(0.4)), 120.0) is None
    silent = _track(np.zeros((RATE * 3, 2), dtype=np.float32))
    silent.has_vocal = False
    assert mashup.placed_voice(silent, 120.0) is None


def test_the_noise_of_a_recording_is_not_taken_for_music():
    noise = np.random.default_rng(1).normal(size=(6 * RATE, 2))
    noise = noise.astype(np.float32)

    alone = mashup.listen(_track(_voice(6.0), 0.002 * noise))
    played = mashup.listen(_track(_voice(6.0), 0.1 * noise))

    assert not alone.has_music
    assert played.has_music


def _files(folder, name, vocal, music=None):
    paths = []
    for kind, audio in (("v", vocal), ("m", music)):
        path = None
        if audio is not None:
            path = str(folder / f"{name}_{kind}.wav")
            sf.write(path, audio, RATE)
        paths.append(path)
    return mashup.Take(name, mashup.Song(100.0), *paths)


def test_recordings_without_any_music_say_so(tmp_path):
    takes = [_files(tmp_path, name, _voice(4.0)) for name in "ab"]

    result = mashup.build_mashup(takes, folder=str(tmp_path))

    assert result.path is None and result.why == "music"


def test_a_voice_that_fits_no_key_sings_over_its_own_music():
    parts = [
        mashup.Part("chorus", 8, 1, 8 * n, 0, 8 * n, tune=0) for n in range(8)
    ]
    tracks = [_track(_voice(1.0)) for _ in range(2)]
    for track in tracks:
        track.has_music = True
        track.played = np.full(64, -20.0)
    tracks[0].notes = np.tile(np.eye(12)[0], (64, 1))
    tracks[1].chords = np.tile(np.eye(12)[6] * 3 - 0.25, (64, 1))

    out = mashup.at_home(parts, tracks)

    home = [n for n, part in enumerate(out) if part.music == part.vocal]
    assert len(home) == 2 and home[1] - home[0] > 1
    assert all(out[n].music_bar == out[n].vocal_bar for n in home)
    assert mashup.clashing_parts(out, tracks) == set(range(8)) - set(home)


def test_a_mashup_is_mastered_gently_also_by_hand(tmp_path, monkeypatch):
    plain, made = (str(tmp_path / f"{name}.wav") for name in ("song", "mix"))
    for path in (plain, made):
        sf.write(path, _voice(2.0), RATE, subtype="FLOAT")
    before = sf.read(made)[0]
    smart_mastering.mark_finished(made)
    asked = []

    real = smart_mastering.SmartMasteringConfig

    def config(**options):
        asked.append(options)
        return real(**options)

    monkeypatch.setattr(smart_mastering, "SmartMasteringConfig", config)
    monkeypatch.setattr(
        smart_mastering.SmartMastering,
        "process",
        lambda self, y, sr, **_how: (y, sr),
    )
    for path in (plain, made):
        process_smart_mastering_file(path)

    assert np.array_equal(sf.read(made)[0], before)
    assert smart_mastering.is_finished(made)
    assert not smart_mastering.is_finished(plain)
    assert not smart_mastering.is_finished(str(tmp_path / "missing.wav"))
    assert asked == [{}, smart_mastering.FINISHED_RECORDS]
