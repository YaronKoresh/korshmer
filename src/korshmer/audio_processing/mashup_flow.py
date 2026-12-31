import numpy as np

from korshmer.audio_processing import (
    dynamic_eq,
    mashup,
    mashup_tension,
    mashup_voice,
)
from korshmer.audio_processing.mashup_voice import FRAME

HEARD_FROM_HZ = 150.0
RIDE_BARS = 2.0
RIDE_GLIDE_BARS = 0.5
MOST_RIDE_DB = 6.0
SOUNDING_DB = 25.0
FILL_DB = 3.5
FILL_HOLD_S = 0.7
FILL_GLIDE_S = 0.5
CARRY_BARS = 4
CARRY_FROM_DB = 3.0
REST_S = 0.25
REST_DB = 30.0
THROW_BARS = 2.0
THROW_DB = -10.0
BREATH_DB = -7.0
LAST_RIDE_BARS = 1.0
SWELL_BEATS = 4.0
SWELL_DB = -9.0
ROOM_HZ = (350.0, 6000.0)
TAKEN_BEATS = 1.0
EDGE_S = 0.02
LEVEL_SIZE = mashup.SAMPLE_RATE // 4


def _levels_db(audio):
    from scipy.signal import butter, sosfilt

    count = len(audio) // FRAME
    sos = butter(
        1, HEARD_FROM_HZ, "highpass", fs=mashup.SAMPLE_RATE, output="sos"
    )
    heard = sosfilt(sos, np.asarray(audio, dtype=np.float32), axis=0)
    rows = heard[: count * FRAME].reshape(count, -1)
    return mashup._db(np.mean(np.square(rows, dtype=np.float64), axis=1))


def _held_db(levels, sounding, size):
    from scipy.ndimage import gaussian_filter1d

    power = np.where(sounding, 10 ** (levels / 10), 0.0)
    share = gaussian_filter1d(sounding.astype(np.float64), size)
    mean = gaussian_filter1d(power, size) / np.maximum(share, 1e-6)
    return mashup._db(mean)


def held_breath(last, length, seed=0):
    if length <= 0 or not len(last):
        return np.zeros((max(0, length), 2), dtype=np.float32)
    seconds = 2.0 * length / mashup.SAMPLE_RATE
    level = mashup._rms(last) * 10 ** (BREATH_DB / 20)
    out = _leveled(_room(last, seconds, seed), level)[:length]
    edge = min(length // 4, int(EDGE_S * mashup.SAMPLE_RATE))
    if edge:
        out[-edge:] *= mashup._ramp(edge, False)[:, None]
    return out.astype(np.float32)


def ride(mix, plan, bar, bars=RIDE_BARS):
    from scipy.ndimage import gaussian_filter1d

    levels = _levels_db(mix)
    if not len(levels):
        return np.ones(len(mix), dtype=np.float32)
    sounding = levels > float(np.percentile(levels, 95)) - SOUNDING_DB
    size = bars * bar / FRAME / 4
    places = (np.arange(len(levels)) + 0.5) * FRAME
    planned = mashup_tension.level_of(plan, len(mix), bar)
    planned = np.interp(
        places, np.arange(len(planned)) * dynamic_eq.HOP, planned
    )
    wanted = _held_db(planned, sounding, size)
    far = _held_db(levels, sounding, size) - wanted
    if not sounding.any():
        return np.ones(len(mix), dtype=np.float32)
    gains = np.clip(np.median(far[sounding]) - far, -MOST_RIDE_DB, MOST_RIDE_DB)
    at = np.flatnonzero(sounding)
    gains = np.interp(np.arange(len(gains)), at, gains[at])
    glide = RIDE_GLIDE_BARS * bars / RIDE_BARS * bar / FRAME / 4
    gains = gaussian_filter1d(gains, max(1.0, glide), mode="nearest")
    curve = np.interp(np.arange(len(mix)), places, gains)
    return (10 ** (curve / 20)).astype(np.float32)


def filled(music, vocal):
    from scipy.ndimage import maximum_filter1d

    sounding = mashup_voice._sounding(mashup_voice._frames_db(vocal))
    if not sounding.any():
        return music
    size = mashup_voice._frames_in(FILL_HOLD_S)
    sung = maximum_filter1d(sounding.astype(np.float64), size)
    gains = FILL_DB * (1.0 - sung)
    return music * mashup_voice._applied(music, gains, FILL_GLIDE_S)[:, None]


def _hits(audio):
    from korshmer.processing import spectra

    return np.column_stack(
        [spectra.percussive(np.ascontiguousarray(side)) for side in audio.T]
    )


def carried(music, plan, bar):
    out = music
    length = CARRY_BARS * bar
    for edge in plan.falls:
        at = edge * bar
        if at < length or at + length > len(music):
            continue
        before = _hits(music[at - length : at])
        after = _hits(music[at : at + length])
        loud, left = mashup._rms(before), mashup._rms(after)
        if loud <= 1e-6 or loud < left * 10 ** (CARRY_FROM_DB / 20):
            continue
        if out is music:
            out = music.copy()
        share = np.sqrt(1.0 - (left / loud) ** 2)
        fade = np.linspace(1.0, 0.0, length) ** 1.5
        lead = int(EDGE_S * mashup.SAMPLE_RATE)
        fade[:lead] *= mashup._ramp(lead, True)
        out[at : at + length] += (before * (share * fade)[:, None]).astype(
            np.float32
        )
    return out


def _room(sound, seconds, seed):
    from scipy.signal import fftconvolve

    rate = mashup.SAMPLE_RATE
    length = int(seconds * rate)
    time = np.arange(length) / rate
    space = mashup_tension._noise(length, seed, *ROOM_HZ)
    space = space * np.exp(-4.5 * time / seconds)[:, None]
    out = fftconvolve(sound, space, axes=0)[:length]
    fall = min(length, int(0.25 * length))
    out[-fall:] *= mashup._ramp(fall, False)[:, None]
    return out


def _leveled(sound, level):
    from scipy.ndimage import uniform_filter1d

    power = np.mean(np.square(sound, dtype=np.float64), axis=1)
    held = uniform_filter1d(power, LEVEL_SIZE, mode="constant")
    top = float(np.sqrt(max(0.0, held.max(initial=0.0))))
    return sound * (level / top) if top > 0 else sound


def throw(sung, bar, seed=0):
    seconds = THROW_BARS * bar / mashup.SAMPLE_RATE
    level = mashup._rms(sung) * 10 ** (THROW_DB / 20)
    return _leveled(_room(sung, seconds, seed), level).astype(np.float32)


def swell(sung, beat, seed=0):
    seconds = SWELL_BEATS * beat / mashup.SAMPLE_RATE
    level = mashup._rms(sung) * 10 ** (SWELL_DB / 20)
    out = _leveled(_room(sung[::-1], seconds, seed), level)[::-1]
    edge = int(EDGE_S * mashup.SAMPLE_RATE)
    out = out.copy()
    out[-edge:] *= mashup._ramp(edge, False)[:, None]
    return out.astype(np.float32)


def turns_of(parts):
    found = []
    at = 0
    before = None
    for part in parts:
        if part.vocal != before:
            grows = part.vocal is not None and part.stage not in (
                mashup_tension.CALM,
                mashup_tension.RISE,
            )
            found.append((at, before is not None, grows))
        before = part.vocal
        at += part.bars
    return found


def _rests(vocal):
    count = len(vocal) // FRAME
    rows = np.asarray(vocal[: count * FRAME], dtype=np.float64)
    levels = mashup._db(np.mean(rows.reshape(count, -1) ** 2, axis=1))
    heard = levels[levels > mashup.SILENT_DB / 2]
    if not heard.size:
        return np.ones(count, dtype=bool)
    return levels < float(np.percentile(heard, 95)) - REST_DB


def _change_near(quiet, at, beat):
    reach = int(mashup.VOCAL_TAIL_BEATS * beat)
    first = max(0, (at - reach) // FRAME)
    last = min(len(quiet), (at + reach) // FRAME)
    edges = np.diff(np.r_[0, quiet[first:last].astype(np.int8), 0])
    starts, stops = np.flatnonzero(edges > 0), np.flatnonzero(edges < 0)
    least = int(np.ceil(REST_S * mashup.SAMPLE_RATE / FRAME))
    gaps = [
        ((first + a) * FRAME, (first + b) * FRAME)
        for a, b in zip(starts, stops, strict=True)
        if b - a >= least
    ]
    if not gaps:
        return at, at
    return min(
        gaps, key=lambda gap: max(gap[0] - at, at - gap[1], 0) - 1e-3 * gap[1]
    )


def voice_turns(vocal, parts, bar, beat):
    out = np.zeros_like(vocal)
    if not np.any(vocal):
        return out
    quiet = _rests(vocal)
    taken = int(TAKEN_BEATS * beat)
    for number, (edge, leaves, enters) in enumerate(turns_of(parts)):
        end, start = _change_near(quiet, edge * bar, beat)
        if leaves and end >= taken:
            tail = throw(vocal[end - taken : end], bar, number)
            room = min(len(tail), len(out) - end)
            out[end : end + room] += tail[:room]
        if enters and start + taken <= len(vocal):
            lead = swell(vocal[start : start + taken], beat, number)
            room = min(len(lead), start)
            out[start - room : start] += lead[len(lead) - room :]
    return out
