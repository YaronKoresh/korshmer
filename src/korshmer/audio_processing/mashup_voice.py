import numpy as np

from korshmer.audio_processing import mashup
from korshmer.audio_processing.voice_room import voice_band

FRAME = 1024
SOUNDING_DB = 26.0
PHRASE_S = 0.5
GLIDE_S = 0.3
MUSIC_GLIDE_S = 1.5
MUSIC_HOLD_S = 2.0
MOST_LIFT_DB = 12.0
VOICE_PEAK_DB = 9.0
VOICE_RELEASE_MS = 60.0
VOICE_OVER_MUSIC_DB = 4.0
MOST_CUT_DB = 7.0
REST_SHARE = 0.2
EVEN_S = 3.0
EVEN_GLIDE_S = 2.0
EVEN_SHARE = 0.7
MOST_EVEN_DB = 4.0
EVEN_FLOOR_DB = 20.0
PEAK_BLOCK_S = 0.05
LIMITED_DB = 2.0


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


def _phrase_db(levels, sounding, seconds=PHRASE_S):
    from scipy.ndimage import uniform_filter1d

    size = _frames_in(seconds)
    power = np.where(sounding, 10 ** (levels / 10), 0.0)
    share = uniform_filter1d(sounding.astype(np.float64), size)
    mean = uniform_filter1d(power, size) / np.maximum(share, 1e-6)
    return mashup._db(np.maximum(mean, 0.0))


def _held(gains, sounding):
    at = np.flatnonzero(sounding)
    return np.interp(np.arange(len(gains)), at, gains[at])


def _applied(audio, gains, glide=GLIDE_S):
    from scipy.ndimage import uniform_filter1d

    smooth = uniform_filter1d(gains, _frames_in(glide), mode="nearest")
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
    lifted = vocal * _applied(vocal, _held(gains, sounding))[:, None]
    return _peaks_held(lifted, usual + VOICE_PEAK_DB)


def _peaks_held(vocal, ceiling_db):
    from pedalboard import Limiter

    if float(np.max(np.abs(vocal))) <= 10 ** (ceiling_db / 20):
        return vocal
    room = 10 ** (-ceiling_db / 20)
    held = Limiter(threshold_db=0.0, release_ms=VOICE_RELEASE_MS)(
        np.ascontiguousarray((vocal * room).T, dtype=np.float32),
        mashup.SAMPLE_RATE,
    ).T
    return np.ascontiguousarray(held / room, dtype=np.float32)


def evened(audio, planned_db=None, bar=None):
    levels = _frames_db(audio)
    if len(levels) < _frames_in(2 * EVEN_S):
        return audio
    everywhere = np.ones(len(levels), dtype=bool)
    around = _phrase_db(levels, everywhere, EVEN_S)
    if planned_db is not None:
        frames = np.arange(len(levels)) * len(audio) / len(levels) / bar
        at = np.minimum(frames.astype(np.int64), len(planned_db) - 1)
        around = around - _phrase_db(planned_db[at], everywhere, EVEN_S)
    usual = float(np.percentile(around, 70))
    gains = np.clip(EVEN_SHARE * (usual - around), -MOST_EVEN_DB, MOST_EVEN_DB)
    gains = np.where(around > usual - EVEN_FLOOR_DB, gains, 0.0)
    return audio * _applied(audio, gains, EVEN_GLIDE_S)[:, None]


def with_headroom(audio, ceiling_db):
    size = int(PEAK_BLOCK_S * mashup.SAMPLE_RATE)
    count = len(audio) // size
    if not count:
        return audio
    peaks = np.abs(audio[: count * size]).reshape(count, -1).max(axis=1)
    top = float(np.percentile(peaks, 99))
    allowed = 10 ** ((ceiling_db + LIMITED_DB) / 20)
    return audio * np.float32(allowed / top) if top > allowed else audio


def under_voice(music, vocal):
    from scipy.ndimage import maximum_filter1d

    voice = _frames_db(voice_band(vocal, mashup.SAMPLE_RATE))
    sounding = _sounding(voice)
    if not sounding.any():
        return music
    band = voice_band(music, mashup.SAMPLE_RATE)
    around = _phrase_db(_frames_db(band), np.ones(len(voice), dtype=bool))
    over = _phrase_db(voice, sounding) - around
    cuts = np.clip(VOICE_OVER_MUSIC_DB - over, 0.0, MOST_CUT_DB)
    cuts = np.where(sounding, cuts, 0.0)
    cuts = maximum_filter1d(cuts, _frames_in(MUSIC_HOLD_S))
    rest = _applied(music, -REST_SHARE * cuts, MUSIC_GLIDE_S)[:, None]
    sung = _applied(music, -cuts, MUSIC_GLIDE_S)[:, None]
    return ((music - band) * rest + band * sung).astype(np.float32)
