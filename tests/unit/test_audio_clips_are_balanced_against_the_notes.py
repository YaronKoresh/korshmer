import numpy as np
import pytest
import soundfile as sf

from korshmer.audio_processing import stem_session as ss
from korshmer.audio_processing.vocal_cleanup import (
    VOCAL_ABOVE_MIDI_DB,
    active_level_db,
)
from korshmer.audio_processors import RENDER_TARGET_RMS_DB
from korshmer.ui.viewmodels.editor_vm import ClipModel, EditorModel

RATE = 44100


def _take(tmp_path, name, level_db, seconds=2.0):
    time = np.arange(int(seconds * RATE)) / RATE
    tone = np.sin(2 * np.pi * 220 * time) * np.sqrt(2.0)
    audio = (tone * 10 ** (level_db / 20.0)).astype(np.float32)
    path = tmp_path / name
    sf.write(path, audio, RATE)
    return str(path)


def _heard_level(clip):
    ((_start, data),) = ss.clip_layers([clip], RATE)
    return active_level_db(data.mean(axis=1))


def _clip(path, kind, **kw):
    return {"path": path, "kind": kind, "start": 0.0, "gain": 1.0, **kw}


def test_a_quiet_take_is_raised_to_the_level_of_the_notes(tmp_path):
    path = _take(tmp_path, "take.wav", -34.0)
    level = _heard_level(_clip(path, "audio", balanced=True))
    assert level == pytest.approx(RENDER_TARGET_RMS_DB, abs=0.5)


def test_a_loud_vocal_sits_just_above_the_notes(tmp_path):
    path = _take(tmp_path, "vocal.wav", -6.0)
    level = _heard_level(_clip(path, "vocals", balanced=True))
    assert level == pytest.approx(
        RENDER_TARGET_RMS_DB + VOCAL_ABOVE_MIDI_DB, abs=0.5
    )


def test_the_clip_gain_trims_the_balanced_level(tmp_path):
    path = _take(tmp_path, "take.wav", -30.0)
    level = _heard_level(_clip(path, "audio", balanced=True, gain=0.5))
    assert level == pytest.approx(RENDER_TARGET_RMS_DB - 6.02, abs=0.5)


def test_trimming_a_clip_keeps_its_balance(tmp_path):
    path = _take(tmp_path, "take.wav", -30.0, seconds=4.0)
    whole = _clip(path, "audio", balanced=True)
    trimmed = dict(whole, offset=1.0, duration=1.0)
    assert ss.clip_layers([trimmed], RATE)[0][1].max() == pytest.approx(
        ss.clip_layers([whole], RATE)[0][1].max(), rel=1e-4
    )


def test_old_clips_and_separated_stems_keep_their_level(tmp_path):
    path = _take(tmp_path, "drums.wav", -30.0)
    assert _heard_level(_clip(path, "audio")) == pytest.approx(-30.0, abs=0.5)
    stem = _clip(path, "drums", balanced=True)
    assert _heard_level(stem) == pytest.approx(-30.0, abs=0.5)


def test_a_changed_recording_is_measured_again(tmp_path):
    path = _take(tmp_path, "take.wav", -30.0)
    clip = _clip(path, "audio", balanced=True)
    first = ss.clip_layers([clip], RATE)[0][1].max()
    _take(tmp_path, "take.wav", -20.0, seconds=3.0)
    again = ss.clip_layers([clip], RATE)[0][1].max()
    assert again == pytest.approx(first, rel=0.05)


def test_the_balance_is_kept_in_the_song():
    model = EditorModel()
    clip = model.add_clip("/tmp/take.wav", duration=1.0, balanced=True)
    saved = clip.to_dict()
    assert saved["balanced"] is True
    assert ClipModel.from_dict(saved).balanced is True
    assert clip.copy().balanced is True
    del saved["balanced"]
    assert ClipModel.from_dict(saved).balanced is False


def test_a_music_part_is_balanced_like_any_take(tmp_path):
    path = _take(tmp_path, "music.wav", -34.0)
    level = _heard_level(_clip(path, "music", balanced=True))
    assert level == pytest.approx(RENDER_TARGET_RMS_DB, abs=0.5)


def test_a_clip_added_to_the_editor_is_balanced(tmp_path, qapp):
    from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

    editor = ArrangerTimeline()
    try:
        clip = editor.add_audio_clip(_take(tmp_path, "take.wav", -30.0))
        assert clip.balanced is True
        assert clip.gain == 1.0
    finally:
        editor.wait_for_waveforms(20000)
        editor.close()
