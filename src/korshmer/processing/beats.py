import numpy as np

HOP_LENGTH = 512
PEAK_SHARPNESS = 32.0
SMOOTHING = np.hanning(5)
QUIET_SHARE = 0.5


def _beat_score(onset_envelope, frames_per_beat):
    spread = onset_envelope.std(ddof=1)
    reach = np.arange(-frames_per_beat, frames_per_beat + 1)
    window = np.exp(-0.5 * (reach * PEAK_SHARPNESS / frames_per_beat) ** 2)
    score = np.convolve(onset_envelope, window)
    first = len(window) // 2
    return score[first : first + len(onset_envelope)] / max(spread, 1e-30)


def _without_quiet_ends(frames, score):
    edge = len(SMOOTHING) // 2
    smooth = np.convolve(score[frames], SMOOTHING)[edge:]
    limit = QUIET_SHARE * np.sqrt(np.mean(smooth**2))
    heard = np.flatnonzero(score > limit)
    if not heard.size:
        return frames[:0]
    return frames[(frames >= heard[0]) & (frames <= heard[-1])]


def track(onset_envelope, sr, hop_length=HOP_LENGTH, **how):
    import librosa

    tempo, frames = librosa.beat.beat_track(
        onset_envelope=onset_envelope,
        sr=sr,
        hop_length=hop_length,
        trim=False,
        **how,
    )
    frames = np.asarray(frames)
    bpm = float(np.atleast_1d(tempo)[0])
    if not frames.size or bpm <= 0.0:
        return tempo, frames
    frames_per_beat = np.round(sr / hop_length * 60.0 / bpm)
    score = _beat_score(np.asarray(onset_envelope), frames_per_beat)
    return tempo, _without_quiet_ends(frames, score)
