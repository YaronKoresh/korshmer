import os
import shutil

import numpy as np
import pytest
import soundfile as sf

from korshmer import track_processor
from korshmer.midi.section_dynamics import (
    SILENT_STEM_BELOW_DB,
    audible_stems,
    stem_loud_levels,
)
from tests.fixtures.drum_loops import SAMPLE_RATE, make_drum_loop

TEMPO = 120.0


def _tone(seconds, level, pitch=220.0):
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    notes = (np.sin(2 * np.pi * time / 1.0) > -0.2).astype(np.float32)
    return (level * notes * np.sin(2 * np.pi * pitch * time)).astype(np.float32)


def _db(level):
    return 20.0 * np.log10(level)


def test_a_stem_far_below_the_loudest_is_silent():
    levels = {"vocals.wav": -15.0, "other.wav": -35.0, "drums.wav": -64.0}

    assert audible_stems(levels) == ["vocals.wav", "other.wav"]
    assert audible_stems(levels, below_db=60.0) == list(levels)


def test_unknown_levels_keep_every_stem_or_count_as_silent():
    assert audible_stems({"a.wav": None, "b.wav": None}) == [
        "a.wav",
        "b.wav",
    ]
    assert audible_stems({"a.wav": -20.0, "b.wav": None}) == ["a.wav"]


def test_stem_levels_are_measured_from_the_files(tmp_path):
    loud = tmp_path / "vocals.wav"
    quiet = tmp_path / "drums.wav"
    sf.write(loud, _tone(6.0, 0.5), SAMPLE_RATE)
    sf.write(quiet, _tone(6.0, 0.0005), SAMPLE_RATE)

    levels = stem_loud_levels({"vocals.wav": loud, "drums.wav": quiet})

    assert levels["vocals.wav"] - levels["drums.wav"] == pytest.approx(
        _db(0.5 / 0.0005), abs=1.0
    )
    assert levels["vocals.wav"] - levels["drums.wav"] > SILENT_STEM_BELOW_DB


def _convert(tmp_path, monkeypatch, stems):
    monkeypatch.setattr(track_processor, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(track_processor, "analyse_tempo", lambda _p: TEMPO)
    monkeypatch.setattr(
        track_processor, "detect_key_and_mode", lambda _p: (0, "Major")
    )
    monkeypatch.setattr(track_processor, "_apply_demucs_patches", lambda: None)
    monkeypatch.setattr(
        track_processor, "_apply_torchaudio_patches", lambda: None
    )
    monkeypatch.setattr(
        track_processor,
        "trim_audio_silence",
        lambda path, job_dir: shutil.copy2(
            path, os.path.join(job_dir, "temp_trimmed.wav")
        ),
    )

    def fake_demucs(_audio, output_dir):
        target = os.path.join(output_dir, "htdemucs_6s", "temp_trimmed")
        os.makedirs(target, exist_ok=True)
        for name, audio in stems.items():
            sf.write(os.path.join(target, f"{name}.wav"), audio, SAMPLE_RATE)

    monkeypatch.setattr(track_processor, "run_demucs", fake_demucs)
    song = tmp_path / "Take.wav"
    sf.write(song, sum(stems.values()), SAMPLE_RATE)
    said = []
    generated = track_processor.process_track(
        str(song),
        "Original",
        "Auto",
        "Auto (Detect)",
        "1/16",
        selected_stems=list(stems),
        export_format="Separate",
        progress_callback=lambda _value, desc: said.append(desc),
    )
    names = [
        os.path.basename(path) for path in generated if path.endswith(".mid")
    ]
    return names, said


def test_drum_bleed_under_a_voice_gives_no_drum_tracks(tmp_path, monkeypatch):
    loop, _ = make_drum_loop(TEMPO, bars=4)
    voice = _tone(loop.shape[0] / SAMPLE_RATE, 0.4)
    stems = {"vocals": voice, "drums": (loop * 0.0005).astype(np.float32)}

    names, said = _convert(tmp_path, monkeypatch, stems)

    assert not [name for name in names if name.startswith("drums")]
    assert "Skipping silent stem: drums.wav" in said


def test_drums_played_with_the_voice_are_still_transcribed(
    tmp_path, monkeypatch
):
    loop, _ = make_drum_loop(TEMPO, bars=4)
    voice = _tone(loop.shape[0] / SAMPLE_RATE, 0.4)
    stems = {"vocals": voice, "drums": (loop * 0.5).astype(np.float32)}

    names, said = _convert(tmp_path, monkeypatch, stems)

    assert [name for name in names if name.startswith("drums")]
    assert not [text for text in said if text.startswith("Skipping silent")]
