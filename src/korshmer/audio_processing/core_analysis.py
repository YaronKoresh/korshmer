import os

import librosa
import numpy as np
import soundfile as sf

from korshmer import gpu_process
from korshmer.processing import spectra

from .basic_effects import trim_audio_silence as trim_file_or_audio
from .tempo_estimation import estimate_tempo
from .validation import (
    validate_audio_not_empty,
    validate_effect_integer,
    validate_effect_number,
    validate_pitch_shift_semitones,
)


def trim_audio_silence(audio_or_path, dir_name_or_sr=None, top_db=24):
    return trim_file_or_audio(audio_or_path, dir_name_or_sr, top_db)


def analyse_tempo(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=None)
        validate_audio_not_empty(y)
        return estimate_tempo(y, sr)
    except Exception as e:
        print(f"Tempo analysis failed: {e}")
        return None


def demucs_job(_audio, arguments, _progress):
    run_demucs(**arguments)


def run_demucs(
    audio_file, output_dir, model_name="htdemucs_6s", *, shifts=1, overlap=0.1
):
    validate_effect_integer(shifts, "Demucs shifts", 0, 16)
    validate_effect_number(overlap, "Demucs overlap", 0.0, 0.99)
    found = gpu_process.attempt(
        "demucs",
        ("torch",),
        (),
        {
            "audio_file": os.path.abspath(audio_file),
            "output_dir": os.path.abspath(output_dir),
            "model_name": model_name,
            "shifts": shifts,
            "overlap": overlap,
        },
    )
    if found is not gpu_process.MISSING:
        return
    import demucs.separate

    from korshmer.processing.device import run_on_best_device

    before = [
        "-n",
        model_name,
    ]
    after = [
        "-o",
        output_dir,
        "--int24",
        "-j",
        "2",
        "--shifts",
        str(shifts),
        "--overlap",
        str(overlap),
        audio_file,
    ]
    try:
        run_on_best_device(
            lambda device: demucs.separate.main([*before, "-d", device, *after])
        )
    except SystemExit as exit_request:
        raise RuntimeError(
            f"Demucs failed: exit code {exit_request.code}"
        ) from exit_request


def shifted_keeping_formants(y, sr, shift):
    from pedalboard import time_stretch

    audio = np.ascontiguousarray(np.atleast_2d(y), dtype=np.float32)
    out = time_stretch(
        audio,
        float(sr),
        stretch_factor=1.0,
        pitch_shift_in_semitones=float(shift),
        high_quality=True,
        preserve_formants=True,
    )
    out = out[:, : audio.shape[1]]
    return out[0] if np.ndim(y) == 1 else out


def pitch_shift_file(input_path, output_path, semitones=0, n_steps=None):
    shift = n_steps if n_steps is not None else semitones
    validate_pitch_shift_semitones(shift)

    y, sr = librosa.load(input_path, sr=None)
    validate_audio_not_empty(y)

    y_shifted = shifted_keeping_formants(y, sr, shift)
    sf.write(output_path, y_shifted, sr)


def estimate_meter(audio_path):
    try:
        y, sr = librosa.load(audio_path, duration=30, sr=None)
        validate_audio_not_empty(y)
        onset_env = spectra.onset_strength(y=y, sr=sr)
        tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)[0]
        pulse = librosa.beat.plp(
            onset_envelope=onset_env,
            sr=sr,
            tempo_min=tempo,
            tempo_max=tempo + 0.001,
        )
        beats_per_bar = 4
        if len(pulse) > 0:
            autocorr = librosa.autocorrelate(onset_env, max_size=10 * sr // 512)
            peaks = librosa.util.peak_pick(
                autocorr,
                pre_max=3,
                post_max=3,
                pre_avg=3,
                post_avg=5,
                delta=0.5,
                wait=10,
            )
            if len(peaks) > 1:
                period = peaks[1] - peaks[0]
                if 0.5 < (period / (60.0 / tempo * sr / 512)) < 3.5:
                    if period % 3 == 0:
                        beats_per_bar = 3
        return beats_per_bar
    except Exception as e:
        print(f"Meter estimation failed: {e}")
        return None
