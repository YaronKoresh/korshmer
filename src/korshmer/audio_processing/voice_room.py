import numpy as np

VOICE_BAND_HZ = (300.0, 4000.0)
BAND_ORDER = 2
SMOOTH_S = 0.12
LOUD_PERCENTILE = 95.0
MIX_VOICE_DB = 3.0
MIX_BROAD_DB = 0.5
SHORTEST_S = 0.1


def _mono(audio):
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def voice_band(audio, sample_rate):
    from scipy.signal import butter, sosfiltfilt

    if len(audio) < int(SHORTEST_S * sample_rate):
        return np.zeros_like(audio)
    high = min(VOICE_BAND_HZ[1], 0.45 * sample_rate)
    sos = butter(
        BAND_ORDER,
        (VOICE_BAND_HZ[0], high),
        "bandpass",
        fs=sample_rate,
        output="sos",
    )
    return sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def make_room(music, voice, sample_rate, voice_db, broad_db, loud=None):
    """Turns music down while a voice sounds: mostly where voices live,
    and a little everywhere, so the voice stays clear without the music
    losing its tone."""
    from scipy.ndimage import uniform_filter1d

    size = max(1, int(SMOOTH_S * sample_rate))
    level = uniform_filter1d(np.abs(_mono(voice)), size)
    if not np.any(level > 0):
        return music
    if loud is None:
        loud = float(np.percentile(level[level > 0], LOUD_PERCENTILE))
    presence = np.clip(level / max(loud, 1e-9), 0.0, 1.0)
    gain = 10 ** (-broad_db * presence / 20)
    voice_gain = 10 ** (-voice_db * presence / 20)
    band = voice_band(music, sample_rate)
    out = (music - band) * gain[:, None] + band * voice_gain[:, None]
    return out.astype(np.float32)
