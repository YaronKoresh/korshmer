import hashlib
import math
import os
from dataclasses import dataclass

import librosa
import numpy as np

from korshmer.constants import NOTE_NAMES

TEMPO_FOLDS = (0.5, 1.0, 2.0)
SEMITONES_PER_OCTAVE = 12
STRETCH_WEIGHT = 12.0
SLOWEST_RATE = 0.8
FASTEST_RATE = 1.25
VOCAL_LIFT_DB = 3.0
PEAK_LIMIT = 0.98
RELATIVE_MAJOR_STEPS = 3
TAG = "mashup"


@dataclass(frozen=True)
class Song:
    bpm: float
    root: str = "C"
    scale: str = "Major"


@dataclass(frozen=True)
class MashupPlan:
    rate: float
    semitones: int
    cost: float


def home_class(song):
    root = NOTE_NAMES.index(song.root) if song.root in NOTE_NAMES else 0
    if str(song.scale).lower().startswith("minor"):
        root += RELATIVE_MAJOR_STEPS
    return root % SEMITONES_PER_OCTAVE


def key_shift(vocal, backing):
    steps = (home_class(backing) - home_class(vocal)) % SEMITONES_PER_OCTAVE
    return steps - SEMITONES_PER_OCTAVE if steps > 6 else steps


def stretch_rate(vocal_bpm, backing_bpm):
    if vocal_bpm <= 0 or backing_bpm <= 0:
        return 1.0
    rates = [backing_bpm / (vocal_bpm * fold) for fold in TEMPO_FOLDS]
    return min(rates, key=lambda rate: abs(math.log2(rate)))


def plan_mashup(vocal, backing):
    rate = stretch_rate(vocal.bpm, backing.bpm)
    semitones = key_shift(vocal, backing)
    cost = STRETCH_WEIGHT * abs(math.log2(rate)) + abs(semitones)
    return MashupPlan(rate, semitones, cost)


def fits(plan):
    return SLOWEST_RATE <= plan.rate <= FASTEST_RATE


def best_partner(vocal, backings):
    plans = [plan_mashup(vocal, backing) for backing in backings]
    usable = [i for i, plan in enumerate(plans) if fits(plan)]
    if not usable:
        return None, None
    best = min(usable, key=lambda i: plans[i].cost)
    return best, plans[best]


def _per_channel(audio, change):
    return np.stack(
        [
            change(np.ascontiguousarray(audio[:, c]))
            for c in range(audio.shape[1])
        ],
        axis=1,
    )


def fitted_vocal(vocal, sample_rate, plan):
    out = np.asarray(vocal, dtype=np.float32)
    if out.ndim == 1:
        out = out[:, None]
    if abs(plan.rate - 1.0) > 1e-3:
        out = _per_channel(
            out, lambda x: librosa.effects.time_stretch(x, rate=plan.rate)
        )
    if plan.semitones:
        out = _per_channel(
            out,
            lambda x: librosa.effects.pitch_shift(
                x, sr=sample_rate, n_steps=plan.semitones
            ),
        )
    return out


def _channels(audio, count):
    if audio.shape[1] == count:
        return audio
    return np.repeat(audio.mean(axis=1, keepdims=True), count, axis=1)


def mix_mashup(vocal, music, sample_rate, plan, lead_in=0):
    vocal = fitted_vocal(vocal, sample_rate, plan)
    music = np.asarray(music, dtype=np.float32)
    if music.ndim == 1:
        music = music[:, None]
    channels = max(vocal.shape[1], music.shape[1])
    vocal, music = _channels(vocal, channels), _channels(music, channels)
    length = max(len(music), lead_in + len(vocal))
    out = np.zeros((length, channels), dtype=np.float32)
    out[: len(music)] += music
    out[lead_in : lead_in + len(vocal)] += vocal * 10.0 ** (
        VOCAL_LIFT_DB / 20.0
    )
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > PEAK_LIMIT:
        out *= PEAK_LIMIT / peak
    return out


def song_of(path):
    from korshmer.audio_processing.stem_session import (
        detect_session_key,
        detect_session_tempo,
    )

    root, scale = detect_session_key(path)
    return Song(float(detect_session_tempo(path)), root, scale)


def summary(plan, partner):
    said = [f"the vocal now sings over '{partner}'"]
    if abs(plan.rate - 1.0) > 1e-3:
        said.append(f"it was stretched to {plan.rate:.0%} speed")
    if plan.semitones:
        said.append(f"moved {plan.semitones:+d} semitones into its key")
    return ", ".join(said)


def make_mashup_file(vocal_path, music_path, plan, folder=None):
    from korshmer.audio_processing import clip_polish

    vocal, vocal_rate = clip_polish._read(vocal_path)
    music, music_rate = clip_polish._read(music_path)
    if vocal_rate != music_rate:
        vocal = _per_channel(
            vocal,
            lambda x: librosa.resample(
                x, orig_sr=vocal_rate, target_sr=music_rate
            ),
        )
    out = mix_mashup(vocal, music, music_rate, plan)
    vocal_mark = hashlib.sha1(
        f"{os.path.abspath(vocal_path)}|{plan}".encode()
    ).hexdigest()[:6]
    target = clip_polish.fixed_clip_path(
        music_path, f"{TAG}{vocal_mark}", folder
    )
    clip_polish._write(target, out, music_rate)
    return target
