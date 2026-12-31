import numpy as np

from korshmer.audio_processing import mashup
from korshmer.audio_processing.voice_room import voice_band

FRAME = 1024
SOUNDING_DB = 26.0
PHRASE_S = 0.5
GLIDE_S = 0.3
MUSIC_GLIDE_S = 1.5
MUSIC_HOLD_S = 2.0
VOICE_RANGE_DB = 3.0
VOICE_UP_DB = 3.0
VOICE_TONE_DB = 4.0
VOICE_OVER_DB = (5.0, 6.5)
MOST_MOVE_DB = 18.0
VOICE_OVER_MUSIC_DB = 4.0
MOST_CUT_DB = 4.0
BALANCE_S = 0.9
BALANCE_GLIDE_S = 0.3
GATE_DB = 40.0
GATE_KNEE_DB = 8.0
GATE_HOLD_S = 0.25
GATE_GLIDE_S = 0.08
REST_SHARE = 0.2
ENERGY_S = 6.0
ENERGY_SHARE = 1.0
MOST_CALM_DB = 3.0
CALM_GLIDE_S = 2.0
PEAK_BLOCK_S = 0.05
LIMITED_DB = 2.0
STEADY_S = 4.0
STEADY_GLIDE_S = 2.5
STEADY_SHARE = 0.65
STEADY_FREE_DB = 0.75
STEADY_REACH_DB = 12.0
MOST_STEADY_DB = 4.0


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


def _applied(audio, gains, glide=GLIDE_S):
    from scipy.ndimage import uniform_filter1d

    smooth = uniform_filter1d(gains, _frames_in(glide), mode="nearest")
    places = (np.arange(len(gains)) + 0.5) * FRAME
    curve = np.interp(np.arange(len(audio)), places, smooth)
    return 10 ** (curve / 20).astype(np.float32)


def _open_share(vocal):
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    levels = _frames_db(vocal)
    heard = levels[levels > mashup.SILENT_DB / 2]
    if not heard.size:
        return None
    loud = float(np.percentile(heard, 95))
    held = maximum_filter1d(levels, _frames_in(GATE_HOLD_S))
    opened = np.clip((held - loud + GATE_DB) / GATE_KNEE_DB, 0.0, 1.0)
    smooth = uniform_filter1d(opened, _frames_in(GATE_GLIDE_S), mode="nearest")
    places = (np.arange(len(smooth)) + 0.5) * FRAME
    return np.interp(np.arange(len(vocal)), places, smooth)


def rests_to_music(track):
    if not (track.has_vocal and track.has_music):
        return
    vocal, music = mashup.vocal_of(track), mashup.music_of(track)
    opened = _open_share(vocal) if len(vocal) >= FRAME else None
    if opened is None:
        return
    opened = opened.astype(np.float32)[:, None]
    music += vocal * (1.0 - opened)
    vocal *= opened


def held(vocal):
    from korshmer.audio_processing import mix_profiles

    return mix_profiles.held(
        vocal,
        mashup.SAMPLE_RATE,
        mix_profiles.VOICE,
        VOICE_RANGE_DB,
        VOICE_UP_DB,
        VOICE_TONE_DB,
    )


def _speech_db(audio, sample_rate):
    mono = np.asarray(mashup._mono(audio), dtype=np.float32)
    return _frames_db(voice_band(mono, sample_rate))


def balanced(vocal, music, sample_rate=mashup.SAMPLE_RATE, lone_db=None):
    voice = _speech_db(vocal, sample_rate)
    beside = _speech_db(music, sample_rate)
    sounding = _sounding(voice)
    if not sounding.any() or not np.any(music):
        return vocal
    around = _phrase_db(beside, np.ones(len(voice), dtype=bool), BALANCE_S)
    if lone_db is not None:
        around = np.maximum(around, float(np.percentile(around, 90)) - lone_db)
    over = _phrase_db(voice, sounding, BALANCE_S) - around
    middle = (VOICE_OVER_DB[0] + VOICE_OVER_DB[1]) / 2
    usual = float(middle - np.median(over[sounding]))
    gains = np.clip(over + usual, *VOICE_OVER_DB) - over
    gains = np.clip(gains, usual - MOST_MOVE_DB, usual + MOST_MOVE_DB)
    at = np.flatnonzero(sounding)
    gains = np.interp(np.arange(len(gains)), at, gains[at])
    return vocal * _applied(vocal, gains, BALANCE_GLIDE_S)[:, None]


def with_voice_energy(music, voice, sample_rate=mashup.SAMPLE_RATE):
    levels = _speech_db(voice, sample_rate)
    sounding = _sounding(levels)
    if not sounding.any():
        return music
    held = _phrase_db(levels, sounding, ENERGY_S)
    top = float(np.percentile(held[sounding], 90))
    calm = np.clip(ENERGY_SHARE * (held - top), -MOST_CALM_DB, 0.0)
    at = np.flatnonzero(sounding)
    gains = np.interp(np.arange(len(calm)), at, calm[at])
    return music * _applied(music, gains, CALM_GLIDE_S)[:, None]


def steadied(mix, sample_rate=mashup.SAMPLE_RATE):
    levels = _frames_db(mix)
    if not len(levels):
        return mix
    sounding = _sounding(levels)
    if not sounding.any():
        return mix
    held = _phrase_db(
        levels, sounding, STEADY_S * sample_rate / mashup.SAMPLE_RATE
    )
    middle = float(np.median(held[sounding]))
    near = sounding & (held > middle - STEADY_REACH_DB)
    far = held - middle
    beyond = np.sign(far) * np.maximum(np.abs(far) - STEADY_FREE_DB, 0.0)
    gains = np.clip(-STEADY_SHARE * beyond, -MOST_STEADY_DB, MOST_STEADY_DB)
    at = np.flatnonzero(near)
    gains = np.interp(np.arange(len(gains)), at, gains[at])
    glide = STEADY_GLIDE_S * sample_rate / mashup.SAMPLE_RATE
    return (mix * _applied(mix, gains, glide)[:, None]).astype(np.float32)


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

    voice = _speech_db(vocal, mashup.SAMPLE_RATE)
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
