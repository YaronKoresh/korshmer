import logging

import librosa
import numpy as np

from korshmer.audio_processing import vocal_tuning as tuning

logger = logging.getLogger(__name__)

REMIX_DEADBAND = 0.25


def _check_stop(should_stop):
    return bool(should_stop is not None and should_stop())


def _as_model_input(data, sample_rate, rate):
    stereo = data if data.shape[1] >= 2 else np.repeat(data, 2, axis=1)
    stereo = stereo[:, :2].T
    if sample_rate != rate:
        stereo = librosa.resample(stereo, orig_sr=sample_rate, target_sr=rate)
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _as_clip(part, sample_rate, rate, like):
    if sample_rate != rate:
        part = librosa.resample(part, orig_sr=rate, target_sr=sample_rate)
    part = part.T
    out = np.zeros(like.shape, dtype=np.float32)
    count = min(len(out), len(part))
    if like.shape[1] == 1:
        out[:count, 0] = part[:count].mean(axis=1)
    else:
        out[:count, :2] = part[:count]
    return out


def lead_and_backing(data, sample_rate, should_stop=None):
    """Take the backing voices out of a vocal, so only the lead is retuned."""
    from korshmer.audio_processing import mdx_vocals

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    try:
        model = mdx_vocals.ensure_mdx_model(
            model=mdx_vocals.karaoke_model(), should_stop=should_stop
        )
        if model is None:
            return data, None
        rate = mdx_vocals.KARAOKE_PARAMS.sample_rate
        _lead, behind = mdx_vocals.split_lead(
            _as_model_input(data, sample_rate, rate),
            rate,
            model,
            should_stop=should_stop,
        )
    except InterruptedError:
        raise
    except Exception as e:
        logger.warning(f"Could not take the backing voices out: {e}")
        return data, None
    behind = _as_clip(behind, sample_rate, rate, data)
    return data - behind, behind


def tune_lead_file(path, seed=0, should_stop=None, harmony=None):
    """Tune the lead voice gently into the key of the new chords, keeping
    the melody as sung and the backing voices as they are."""
    from korshmer.audio_processing import clip_polish

    if _check_stop(should_stop):
        return None, None
    data, sample_rate = clip_polish._read(path)
    lead, behind = lead_and_backing(data, sample_rate, should_stop)
    key = (harmony.key, harmony.pitches) if harmony is not None else None
    tuned, reading = tuning.tune_vocal(
        lead,
        sample_rate,
        key,
        should_stop,
        deadband=REMIX_DEADBAND,
    )
    if not reading.changed or _check_stop(should_stop):
        return None, reading
    if behind is not None:
        tuned = tuned + behind
    target = clip_polish.fixed_clip_path(path, f"tuned{seed % 10000}")
    peak = float(np.max(np.abs(tuned))) if tuned.size else 0.0
    if peak > 1.0:
        tuned = tuned / peak
    clip_polish._write(target, tuned.astype(np.float32), sample_rate)
    return target, reading
