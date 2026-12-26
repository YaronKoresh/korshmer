import numpy as np

from korshmer.audio_processing import mashup
from korshmer.audio_processing.voice_room import voice_band

FRAME = 1024
SOUNDING_DB = 26.0
PHRASE_S = 0.5
GLIDE_S = 0.3
MOST_LIFT_DB = 8.0
VOICE_OVER_MUSIC_DB = 4.0
MOST_CUT_DB = 12.0
REST_SHARE = 0.5


def _frames_db(audio):
    count = len(audio) // FRAME
    mono = np.asarray(mashup._mono(audio)[: count * FRAME], dtype=np.float64)
    return mashup._db(np.mean(mono.reshape(count, FRAME) ** 2, axis=1))


def _frames_in(seconds):
    return max(1, int(seconds * mashup.SAMPLE_RATE / FRAME))


def _sounding(levels):
    heard = levels[levels > mashup.SILENT_DB / 2]
    if not heard.size:
        return np.zeros(len(levels), dtype=bool)
    return levels > float(np.percentile(heard, 95)) - SOUNDING_DB


def _phrase_db(levels, sounding):
    from scipy.ndimage import uniform_filter1d

    size = _frames_in(PHRASE_S)
    power = np.where(sounding, 10 ** (levels / 10), 0.0)
    share = uniform_filter1d(sounding.astype(np.float64), size)
    mean = uniform_filter1d(power, size) / np.maximum(share, 1e-6)
    return mashup._db(np.maximum(mean, 0.0))


def _held(gains, sounding):
    at = np.flatnonzero(sounding)
    return np.interp(np.arange(len(gains)), at, gains[at])


def _applied(audio, gains):
    from scipy.ndimage import uniform_filter1d

    smooth = uniform_filter1d(gains, _frames_in(GLIDE_S), mode="nearest")
    places = (np.arange(len(gains)) + 0.5) * FRAME
    curve = np.interp(np.arange(len(audio)), places, smooth)
    return 10 ** (curve / 20).astype(np.float32)


def steadied(vocal):
    levels = _frames_db(vocal)
    sounding = _sounding(levels)
    if not sounding.any():
        return vocal
    phrase = _phrase_db(levels, sounding)
    usual = float(np.percentile(phrase[sounding], 60))
    lifts = np.clip(usual - phrase, 0.0, MOST_LIFT_DB)
    gains = np.where(sounding, lifts, 0.0)
    return vocal * _applied(vocal, _held(gains, sounding))[:, None]


def under_voice(music, vocal):
    voice = _frames_db(voice_band(vocal, mashup.SAMPLE_RATE))
    sounding = _sounding(voice)
    if not sounding.any():
        return music
    band = voice_band(music, mashup.SAMPLE_RATE)
    around = _phrase_db(_frames_db(band), np.ones(len(voice), dtype=bool))
    over = _phrase_db(voice, sounding) - around
    cuts = np.clip(VOICE_OVER_MUSIC_DB - over, 0.0, MOST_CUT_DB)
    cuts = np.where(sounding, cuts, 0.0)
    rest = _applied(music, -REST_SHARE * cuts)[:, None]
    sung = _applied(music, -cuts)[:, None]
    return ((music - band) * rest + band * sung).astype(np.float32)
