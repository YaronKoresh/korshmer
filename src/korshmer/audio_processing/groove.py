from dataclasses import dataclass

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from korshmer.processing import spectra
from korshmer.processing.beats import track

FRAME_SECONDS = 0.0025
KICK_LOW_HZ = 35.0
KICK_HIGH_HZ = 140.0
KICK_RISE_FRAMES = 6
KICK_RISE_DB = 6.0
KICK_LEVEL_RANGE_DB = 12.0
KICK_LOUD_PERCENTILE = 95.0
ONSET_DROP_DB = 15.0
BEAT_RATE = 11025
BEAT_HOP = 128
BEAT_MAX_HZ = 200.0
BEAT_MELS = 32
BEAT_LAG_SECONDS = 0.04
MIN_BPM = 60.0
MAX_BPM = 200.0
MIN_PULSE = 2.0
SECONDS_PER_STEADY_BEAT = 2.5
MIN_STEADY_BEATS = 4
SNAP_BEFORE_SECONDS = 0.08
SNAP_AFTER_SECONDS = 0.03
LONGEST_BEAT_SECONDS = 0.6
RECOVERY_SHARE = 0.75
PUMP_HOLD_SECONDS = 0.012
PUMP_ATTACK_SECONDS = 0.008
BASS_HOLD_SECONDS = 0.07
BASS_ATTACK_SECONDS = 0.02
HIT_BEFORE_SECONDS = 0.02
HIT_AFTER_SECONDS = 0.06
HIT_PEAK_SECONDS = 0.01
SILENCE = 1e-12


@dataclass(frozen=True)
class GrooveSettings:
    pump_db: float = 2.5
    kick_db: float = 5.0
    bass_duck_db: float = 2.0
    split_hz: float = 150.0
    bass_on_kicks: bool = False


def _frame_levels_db(x: np.ndarray, hop: int) -> np.ndarray:
    count = x.shape[-1] // hop
    frames = x[: count * hop].reshape(count, hop)
    power = np.mean(frames * frames, axis=1)
    level: np.ndarray = 10.0 * np.log10(np.maximum(power, SILENCE))
    return level


def _beat_grid(mono: np.ndarray, sr: float) -> np.ndarray:
    small = librosa.resample(mono, orig_sr=sr, target_sr=BEAT_RATE)
    strength = spectra.onset_strength(
        y=small,
        sr=BEAT_RATE,
        hop_length=BEAT_HOP,
        fmax=BEAT_MAX_HZ,
        n_mels=BEAT_MELS,
    )
    if strength.shape[0] < 4 or strength.mean() <= 0.0:
        return np.zeros(0)
    try:
        tempo, frames = track(strength, sr=BEAT_RATE, hop_length=BEAT_HOP)
    except ValueError:
        return np.zeros(0)
    beats_per_minute = float(np.atleast_1d(tempo)[0])
    if not MIN_BPM <= beats_per_minute <= MAX_BPM or frames.shape[0] < 2:
        return np.zeros(0)
    if strength[frames].mean() < MIN_PULSE * strength.mean():
        return np.zeros(0)
    result: np.ndarray = librosa.frames_to_time(
        frames, sr=BEAT_RATE, hop_length=BEAT_HOP
    )
    return result


def find_beats(mono: np.ndarray, sr: float) -> tuple[np.ndarray, np.ndarray]:
    hop = max(1, int(round(FRAME_SECONDS * sr)))
    empty = (np.zeros(0), np.zeros(0, dtype=bool))
    if mono.shape[-1] < hop * (KICK_RISE_FRAMES + 2):
        return empty
    beats = _beat_grid(mono, sr)
    seconds = mono.shape[-1] / sr
    if beats.shape[0] < max(
        MIN_STEADY_BEATS, seconds / SECONDS_PER_STEADY_BEAT
    ):
        return empty
    sos = butter(4, [KICK_LOW_HZ, KICK_HIGH_HZ], "band", fs=sr, output="sos")
    level = _frame_levels_db(sosfiltfilt(sos, mono), hop)
    rise = np.full_like(level, -np.inf)
    rise[KICK_RISE_FRAMES:] = (
        level[KICK_RISE_FRAMES:] - level[:-KICK_RISE_FRAMES]
    )
    loud = np.percentile(level, KICK_LOUD_PERCENTILE) - KICK_LEVEL_RANGE_DB
    before = int(SNAP_BEFORE_SECONDS / FRAME_SECONDS)
    after = int(SNAP_AFTER_SECONDS / FRAME_SECONDS)
    anchors = np.empty_like(beats)
    hits = np.zeros(beats.shape[0], dtype=bool)
    for index, beat in enumerate(beats):
        centre = int(beat / FRAME_SECONDS)
        first = max(KICK_RISE_FRAMES, centre - before)
        last = min(level.shape[0] - KICK_RISE_FRAMES, centre + after)
        anchors[index] = beat - BEAT_LAG_SECONDS
        if first >= last:
            continue
        peak = first + int(np.argmax(rise[first:last]))
        if (
            rise[peak] >= KICK_RISE_DB
            and level[peak + KICK_RISE_FRAMES - 1] > loud
        ):
            hits[index] = True
            top = level[peak : peak + KICK_RISE_FRAMES].max()
            early = max(0, peak - 2 * KICK_RISE_FRAMES)
            start = early + int(
                np.argmax(level[early : peak + 1] >= top - ONSET_DROP_DB)
            )
            anchors[index] = start * FRAME_SECONDS
    return np.maximum(anchors, 0.0), hits


def _duck_db(
    since: np.ndarray,
    depth: float,
    hold: float,
    attack: float,
    beat: float,
) -> np.ndarray:
    release = max(RECOVERY_SHARE * beat - hold - attack, attack)
    after = since - hold
    down = np.clip(after / attack, 0.0, 1.0)
    back = np.clip((after - attack) / release, 0.0, 1.0)
    shape: np.ndarray = depth * down * 0.5 * (1.0 + np.cos(np.pi * back))
    return shape


def _hit_db(since: np.ndarray, boost: float) -> np.ndarray:
    rising = (since + HIT_BEFORE_SECONDS) / (
        HIT_BEFORE_SECONDS + HIT_PEAK_SECONDS
    )
    falling = (since - HIT_PEAK_SECONDS) / (
        HIT_AFTER_SECONDS - HIT_PEAK_SECONDS
    )
    phase = np.where(since < HIT_PEAK_SECONDS, 1.0 - rising, falling)
    shape: np.ndarray = (
        boost * 0.5 * (1.0 + np.cos(np.pi * np.clip(phase, 0, 1)))
    )
    return shape


def groove_gains_db(
    kicks: np.ndarray, hits: np.ndarray, frames: int, settings: GrooveSettings
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pump = np.zeros(frames)
    bass = np.zeros(frames)
    hit = np.zeros(frames)
    times = np.arange(frames) * FRAME_SECONDS
    ends = np.append(kicks[1:], kicks[-1] + LONGEST_BEAT_SECONDS)
    for start, following, hit_here in zip(kicks, ends, hits, strict=True):
        beat = min(following - start, LONGEST_BEAT_SECONDS)
        first = max(0, int((start - HIT_BEFORE_SECONDS) / FRAME_SECONDS))
        last = min(frames, int((start + beat) / FRAME_SECONDS) + 1)
        if first >= last:
            continue
        since = times[first:last] - start
        part = slice(first, last)
        pump[part] = np.maximum(
            pump[part],
            _duck_db(
                since,
                settings.pump_db,
                PUMP_HOLD_SECONDS,
                PUMP_ATTACK_SECONDS,
                beat,
            ),
        )
        if hit_here or not settings.bass_on_kicks:
            bass[part] = np.maximum(
                bass[part],
                _duck_db(
                    since,
                    settings.bass_duck_db,
                    BASS_HOLD_SECONDS,
                    BASS_ATTACK_SECONDS,
                    beat,
                ),
            )
        if hit_here:
            hit[part] = np.maximum(hit[part], _hit_db(since, settings.kick_db))
    return -pump, -bass, hit


def _per_sample(gain_db: np.ndarray, count: int, sr: float) -> np.ndarray:
    frame_times = np.arange(gain_db.shape[0]) * FRAME_SECONDS
    sample_times = np.arange(count) / float(sr)
    level = np.interp(sample_times, frame_times, gain_db)
    result: np.ndarray = 10.0 ** (level / 20.0)
    return result


def apply_groove(
    y: np.ndarray, sr: float, settings: GrooveSettings | None = None
) -> np.ndarray:
    settings = settings or GrooveSettings()
    audio = np.atleast_2d(np.asarray(y, dtype=np.float64))
    kicks, hits = find_beats(audio.mean(axis=0), sr)
    if kicks.shape[0] == 0:
        return np.array(y, copy=True)
    count = audio.shape[-1]
    frames = int(np.ceil(count / (FRAME_SECONDS * sr))) + 1
    pump_db, bass_db, hit_db = groove_gains_db(kicks, hits, frames, settings)
    low = sosfiltfilt(
        butter(2, settings.split_hz, "low", fs=sr, output="sos"), audio, axis=-1
    )
    out: np.ndarray = audio - low
    out *= _per_sample(pump_db, count, sr)
    out += low * _per_sample(bass_db, count, sr)
    out *= _per_sample(hit_db, count, sr)
    if np.ndim(y) == 1:
        single: np.ndarray = out[0]
        return single
    return out
