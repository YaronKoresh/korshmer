import zlib
from dataclasses import replace

import numpy as np

from korshmer.audio_processing import (
    mashup,
    mashup_builds,
    mashup_flow,
    mashup_layers,
    mashup_tension,
)

KINDS = ("hit", "echo", "stop", "stutter", "scratch", "strip", "fade")
LEAST_BARS = 6
LAST_BARS = 2
STRIP_BARS = 4
KEPT_ENERGY = 0.8
RING_DB = -3.0
IMPACT_DB = -5.0
BIG_IMPACT = 1.25
ECHO_DROP_DB = 6.0
ECHO_THIN_HZ = (60.0, 900.0)
STRIP_LOW_HZ = (30.0, 320.0)
END_S = 0.05
SHORT_RING = 0.5
STOPPED = 0.05


def kind_for(parts, names):
    last = parts[-1]
    if last.vocal is not None or last.bars < LEAST_BARS:
        return "fade"
    order = "|".join(f"{names[part.music]}:{part.bars}" for part in parts)
    sung = "|".join(names[p.vocal] for p in parts if p.vocal is not None)
    return KINDS[zlib.crc32(f"{order}/{sung}".encode()) % len(KINDS)]


def kept_strong(course, kind):
    if kind == "fade" or not course.spans:
        return course
    first, bars = course.spans[-1]
    energy = course.energy.copy()
    end = first + bars
    energy[first:end] = np.maximum(energy[first:end], KEPT_ENERGY)
    return replace(course, energy=energy)


def last_chord(tail, bar, beat):
    size = int(beat)
    starts = range(0, len(tail) - size + 1, bar)
    beats = [tail[at : at + size] for at in starts]
    tones = np.array([mashup_layers.tones_of(piece) for piece in beats])
    loud = np.array([mashup._rms(piece) for piece in beats])
    fits = (
        tones
        @ tones.mean(axis=0)
        * np.minimum(1.0, loud / (np.median(loud) + 1e-9))
    )
    return beats[int(np.argmax(fits))].copy()


def _put(out, sound, at):
    room = min(len(sound), len(out) - at)
    if room > 0:
        out[at : at + room] += sound[:room].astype(np.float32)


def _landing(out, at, chord, level, size=1.0, ring=1.0, seed=0):
    out[at:] = 0.0
    fall = mashup._power_ramp(len(chord), False)[:, None]
    _put(out, chord * (level / (mashup._rms(chord) + 1e-9)) * fall, at)
    seconds = ring * (len(out) - at) / mashup.SAMPLE_RATE
    room = mashup_flow._room(chord, seconds, seed)
    _put(out, mashup_flow._leveled(room, level * 10 ** (RING_DB / 20)), at)
    hit = mashup_tension.impact(seed, size)
    _put(out, hit * level * 10 ** (IMPACT_DB / 20), at)


def _echoed(out, at, beat, seed):
    size = int(beat)
    word = mashup_builds._soft_ends(out[at - size : at].copy())
    out[at:] = 0.0
    turns = (len(out) - at) // size
    for turn in range(turns):
        low, high = ECHO_THIN_HZ
        cut = low * (high / low) ** (turn / max(1, turns - 1))
        heard = word - mashup._band(word, None, cut)
        gain = 10 ** (-ECHO_DROP_DB * (turn + 1) / 20)
        _put(out, heard * gain, at + int(turn * beat))
    seconds = (len(out) - at) / mashup.SAMPLE_RATE
    level = mashup._rms(word) * 10 ** (RING_DB / 20)
    room = mashup_flow._room(word, seconds, seed)
    _put(out, mashup_flow._leveled(room, level) * 0.5, at)


def _stopped(out, at, bar, seed):
    slowed = mashup_builds._slowed(out[at : at + bar].copy(), STOPPED)
    slowed *= mashup._power_ramp(len(slowed), False)[:, None]
    word = slowed[: len(slowed) // 2].copy()
    level = mashup._rms(word) * 10 ** (RING_DB / 20)
    out[at:] = 0.0
    _put(out, slowed, at)
    start = at + len(word)
    seconds = (len(out) - start) / mashup.SAMPLE_RATE
    room = mashup_flow._room(word, seconds + 1.0, seed)
    rise = min(len(room), bar // 2)
    room[:rise] *= mashup._ramp(rise, True)[:, None]
    _put(out, mashup_flow._leveled(room, level), start)


def _stripped(out, first, at):
    piece = out[first:at]
    share = np.linspace(0.0, 1.0, len(piece), dtype=np.float32)
    hits = mashup_flow._hits(piece)
    quiet = piece - hits * np.minimum(1.0, 1.5 * share)[:, None]
    low, high = STRIP_LOW_HZ
    bass = mashup._band(quiet, None, high)
    out[first:at] = quiet - bass * (share**2)[:, None]


def _faded(out, first):
    out[first:] *= mashup._ramp(len(out) - first, False)[:, None]


def finished(audio, kind, bars, bar, beat, seed=0):
    out = audio.copy()
    first = max(0, len(out) - bars * bar)
    at = len(out) - LAST_BARS * bar
    if kind == "fade" or at - bar < first:
        _faded(out, first)
        return out
    level = mashup._rms(out[first:at])
    if level <= 0:
        return out
    chord = last_chord(out[first:at], bar, beat)
    if kind == "echo":
        _echoed(out, at, beat, seed)
    elif kind == "stop":
        _stopped(out, at, bar, seed)
    elif kind == "strip":
        _stripped(out, max(first, at - STRIP_BARS * bar), at)
        _landing(out, at, chord, level, BIG_IMPACT, 1.0, seed)
    else:
        before = out[at - bar : at].copy()
        ring = 1.0
        if kind == "stutter":
            cut = mashup_builds._stuttered(before, beat)
            out[at - bar : at] = mashup_builds._landed(before, cut, beat)
        elif kind == "scratch":
            half = bar // 2
            record = out[first : first + bar].copy()
            cut = mashup_builds._scratched(before[half:], record, beat / 2)
            step = len(cut) // 4
            out[at - half : at] *= 1.0 - 0.8 * mashup._ramp(half, True)[:, None]
            _put(out[: at - half + 4 * step], cut, at - half)
            ring = SHORT_RING
        else:
            fill = mashup_builds._hits(bar, beat, seed)
            loud = level * 10 ** (mashup_builds.END_UNDER_DB["roll"] / 20)
            end = mashup._rms(fill[-int(beat) :]) + 1e-9
            _put(out[:at], fill * loud / end, at - bar)
        _landing(out, at, chord, level, 1.0, ring, seed)
    edge = min(len(out), int(END_S * mashup.SAMPLE_RATE))
    out[-edge:] *= mashup._ramp(edge, False)[:, None]
    return out
