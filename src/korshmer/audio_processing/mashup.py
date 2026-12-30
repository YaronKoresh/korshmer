import hashlib
import itertools
import json
import math
import os
from dataclasses import dataclass, field, replace

import librosa
import numpy as np

from korshmer.constants import NOTE_NAMES
from korshmer.processing import spectra

SAMPLE_RATE = 44100
STEM_QUALITY = "best"
TAG = "mashup"
STEMS_FOLDER = "mashup_stems"
BAR_BEATS = 4
SEMITONES_PER_OCTAVE = 12
RELATIVE_MAJOR_STEPS = 3
TEMPO_FOLDS = (0.5, 1.0, 2.0)
MOST_STRETCH = 0.15
MOST_VOCAL_STRETCH = 0.18
MOST_SLOW_DOWN = (MOST_STRETCH, MOST_VOCAL_STRETCH)
MOST_SPEED_UP = (0.1, 0.12)
SPEED_UP_COST = 1.5
SONG_WORTH = 0.4
VOCAL_ONLY_WORTH = 0.5
TEMPO_SEARCH_BPM = (60.0, 200.0)
TEMPO_SEARCH_STEPS = 400
OTHER_PULSES = (2 / 3, 3 / 4, 4 / 3, 3 / 2)
CLEARER_PULSE = 1.15
PULSE_REACH = 0.03
PULSE_BEATS = (1, 2, 4)
SPEED_TOLD = 0.03
STEADY_GAPS = 9
STEADY_DRIFT_BEATS = 16
CHUNK_BEATS = 32
VOCAL_CHUNK_BEATS = 32
EVEN_BEATS_S = 0.02
SAME_SPEED = 0.006
SAME_PITCH = 0.02
PACE_DETAIL = 4
VOCAL_ENTRY_BEATS = 0.5
JOIN_FADE_S = 0.01
JOIN_EARLY_S = 0.015
JOIN_MARGIN_S = 0.1
COMFORT_BPM = (90.0, 160.0)
ONSET_HOP = 512
BEAT_TIGHTNESS = 300
BEAT_SPREAD_LIMIT = 0.08
BAD_BEAT_SHARE = 0.2
SHORTEST_SONG_S = 8.0
GRID_FOLDS = (1, 2, 4)
GRID_REACH = 0.02
GRID_STEP_S = 0.005
GRID_WINDOW_BEATS = 16
FEWEST_GRID_WINDOWS = 3
STEADY_GRID = 0.85
UNSURE_PHASE = 0.85
SHORTEST_VOICE_S = 1.0
VOICE_EDGE_DB = 35.0
PLACED_BARS = 8
NO_MUSIC_DB = 18.0
MOST_HOME_SHIFT = 3
HOME_ONE_IN = 4
BLOCK_BARS = 4
SHORTEST_PART_BARS = 8
LONGEST_PART_BARS = 16
INTRO_BARS = 8
OUTRO_BARS = 8
BREAK_BARS = 4
RELEASE_BARS = 4
ARC_LIFT_DB = 2.0
SMALL_CAST = 3
SMALL_CAST_ROUNDS = 2
MOST_TURNS_EACH_ANSWERED = 4
SOLO_BARS = 8
MOST_BARS = 384
SHAPE_BARS = 288
USED_MUSIC_COST = 0.1
PLAY_ON_WORTH = 0.15
PHRASE_BARS = (8, 16)
SUNG_SHARE = 0.4
LEVEL_FRAME = 1024
TONE_HOP = 4096
QUIET_UNDER_LOUD_DB = 30.0
MUSIC_UNDER_LOUD_DB = 15.0
SILENT_DB = -200.0
SAME_SECTION = 0.92
CHORUS_LEVEL_DB = 3.0
SAME_SECTION_STRICT = 0.98
NOVELTY_FLOOR = 0.15
NOVELTY_SHARE = 0.5
BASS_HZ = 180.0
NEAR_FRAMES = 3
CHORD_TURNS = ((7, (2, 4)), (3, (1, 2)))
KICK_HZ = (30.0, 120.0)
SNARE_SHARE = 0.5
TURN_RATE = 22050
SNARE_HZ = (1500.0, 7000.0)
FINE_HOP = 128
FINE_FFT = 1024
FINE_REACH_S = 0.05
CROSSFADE_BEATS = 4
CROSSFADE_BRIGHT_HZ = 5000.0
CROSSFADE_BRIGHT_SHARE = 0.6
PART_LIFT_DB = {
    "intro": -2.0,
    "verse": -1.0,
    "break": -2.0,
    "bridge": -1.0,
    "chorus": 0.0,
    "release": -1.0,
    "outro": -1.0,
}
PART_REACH_DB = 6.0
PART_ACTIVE_DB = 30.0
TONE_BANDS_HZ = (
    (30.0, 120.0),
    (120.0, 400.0),
    (400.0, 1500.0),
    (1500.0, 4000.0),
    (4000.0, 12000.0),
)
TONE_REACH_DB = 3.0
VOCAL_LOW_CUT_HZ = 90.0
GOOD_FIT = 0.75
CHORD_SHARE = 0.5
SHARED_CHORD_TONES = 2
ECHO_BEATS = 0.5
ECHO_REPEATS = 3
ECHO_DROP_DB = 8.0
BUILD_ROLL_AMOUNT = 0.5
BUILD_EDGE_S = 0.005
SCRATCH_BEATS = 1.0
SCRATCH_UNDER_MUSIC_DB = 3.0
SCRATCH_FILLS = ("baby", "forward", "chirp", "tear")
LEAK_DUCK_DB = 6.0
LEAK_FREE = 0.2
VOCAL_FADE_S = 0.03
VOCAL_TAIL_BEATS = 8
VOCAL_BACK_BEATS = 4
VOCAL_OVERLAP_BEATS = 1
VOCAL_PICKUP_BEATS = 4
VOCAL_REST_S = 0.15
VOCAL_QUIET_SHARE = 0.03
MUSIC_LUFS = -16.0
VOCAL_OVER_MUSIC_LU = 1.0
DUCK_DB = 1.0
VOICE_DUCK_DB = 2.0
TURN_DUCK_DB = 14.0
VOICE_BAND_HZ = (300.0, 4000.0)
BAND_ORDER = 2
LOW_SWAP = (0.25, 0.75)
LIMIT_DB = -1.0
LIMIT_RELEASE_MS = 100.0
QUIET_LUFS = -70.0
SUNG_BAR_DB = -50.0
ALONE_UNDER_DB = 20.0
MOST_VOICE_SHIFT = 2
BRIDGE_BARS = 8
HOOK_FROM_TURNS = 3
MIDDLE_HOOK_FROM_TURNS = 6


@dataclass(frozen=True)
class Song:
    bpm: float
    root: str = "C"
    scale: str = "Major"


@dataclass(frozen=True)
class Take:
    name: str
    song: Song
    vocal: str | None = None
    music: str | None = None
    offset: float = 0.0
    duration: float | None = None


@dataclass(frozen=True)
class Section:
    first: int
    bars: int
    kind: str
    sung: bool


@dataclass
class Track:
    name: str
    song: Song
    audio: np.ndarray
    has_vocal: bool
    has_music: bool
    vocal_only: bool = False
    beats: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bpm: float = 0.0
    downbeat: int = 0
    shift: int = 0
    sections: tuple = ()
    sung: np.ndarray = field(default_factory=lambda: np.zeros(0))
    played: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tones: np.ndarray = field(default_factory=lambda: np.zeros((0, 12)))
    notes: np.ndarray = field(default_factory=lambda: np.zeros((0, 12)))
    chords: np.ndarray = field(default_factory=lambda: np.zeros((0, 12)))
    drive: float = 0.0
    placed: bool = False


@dataclass(frozen=True)
class Part:
    kind: str
    bars: int
    music: int
    music_bar: int
    vocal: int | None = None
    vocal_bar: int = 0
    lift: float = 0.0
    tune: int | None = None


@dataclass(frozen=True)
class MashupResult:
    path: str | None
    singers: tuple = ()
    players: tuple = ()
    left_out: tuple = ()
    parts: int = 0
    why: str | None = None
    report: dict = field(default_factory=dict)
    unheard: tuple = ()


def home_class(song):
    root = NOTE_NAMES.index(song.root) if song.root in NOTE_NAMES else 0
    if str(song.scale).lower().startswith("minor"):
        root += RELATIVE_MAJOR_STEPS
    return root % SEMITONES_PER_OCTAVE


def key_shift(song, target_class):
    steps = (target_class - home_class(song)) % SEMITONES_PER_OCTAVE
    return steps - SEMITONES_PER_OCTAVE if steps > 6 else steps


def common_key(songs):
    def cost(target):
        shifts = [abs(key_shift(song, target)) for song in songs]
        return sum(shifts), max(shifts, default=0), target

    return min(range(SEMITONES_PER_OCTAVE), key=cost)


def tempo_fold(bpm, target):
    if bpm <= 0 or target <= 0:
        return 1.0
    return min(
        TEMPO_FOLDS, key=lambda fold: abs(math.log(target / (bpm * fold)))
    )


def tempo_ratio(bpm, target):
    if bpm <= 0 or target <= 0:
        return 1.0
    return target / (bpm * tempo_fold(bpm, target))


def tempo_reach(ratio):
    far = abs(math.log(ratio))
    full, vocal = MOST_SPEED_UP if ratio > 1.0 else MOST_SLOW_DOWN
    if far <= math.log(1 + full):
        return "full"
    if far <= math.log(1 + vocal):
        return "vocal"
    return None


def common_tempo(tempos):
    def outside(bpm):
        low, high = COMFORT_BPM
        return max(0.0, math.log(low / bpm), math.log(bpm / high))

    def judged(anchor):
        ratios = [tempo_ratio(bpm, anchor) for bpm in tempos]
        reaches = [tempo_reach(r) for r in ratios]
        cost = sum(
            abs(math.log(r)) * (SPEED_UP_COST if r > 1.0 else 1.0)
            for r, k in zip(ratios, reaches, strict=True)
            if k is not None
        )
        worth = SONG_WORTH * (
            reaches.count("full") + VOCAL_ONLY_WORTH * reaches.count("vocal")
        )
        kept = len(reaches) - reaches.count(None)
        score = (kept < 2, -round(worth - cost, 6), outside(anchor))
        return score, anchor, reaches

    anchors = [bpm * fold for bpm in tempos for fold in TEMPO_FOLDS]
    low = COMFORT_BPM[0]
    anchors += [
        float(a) for a in np.geomspace(low, 2 * low, TEMPO_SEARCH_STEPS)
    ]
    best = min((judged(anchor) for anchor in anchors), key=lambda j: j[0])
    return best[1], best[2]


def _mono(audio):
    audio = np.asarray(audio, dtype=np.float32)
    return audio if audio.ndim == 1 else audio.mean(axis=1)


def _db(power):
    return 10.0 * np.log10(np.maximum(power, 1e-20))


def _power_db(audio):
    if len(audio) == 0:
        return SILENT_DB
    return float(_db(np.mean(np.square(audio, dtype=np.float64))))


def _read(path, take):
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    first = int(round(take.offset * rate))
    last = len(audio)
    if take.duration is not None:
        last = min(last, first + int(round(take.duration * rate)))
    audio = audio[first:last]
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    audio = audio[:, :2]
    if rate != SAMPLE_RATE and len(audio):
        audio = librosa.resample(
            audio.T, orig_sr=rate, target_sr=SAMPLE_RATE, res_type="soxr_hq"
        ).T
    return np.ascontiguousarray(audio, dtype=np.float32)


def load_track(take):
    parts = [
        None if path is None else _read(path, take)
        for path in (take.vocal, take.music)
    ]
    length = max((len(p) for p in parts if p is not None), default=0)
    audio = np.zeros((length, 4), dtype=np.float32)
    has = []
    for column, part in zip((0, 2), parts, strict=False):
        if part is not None:
            audio[: len(part), column : column + 2] = part
        has.append(
            part is not None and float(np.max(np.abs(part), initial=0.0)) > 1e-4
        )
    return Track(take.name, take.song, audio, has[0], has[1])


def vocal_of(track):
    return track.audio[:, 0:2]


def music_of(track):
    return track.audio[:, 2:4]


def _grid_audio(track):
    return music_of(track) if track.has_music else vocal_of(track)


def _onsets(mono):
    return spectra.onset_strength(
        y=mono, sr=SAMPLE_RATE, hop_length=ONSET_HOP, aggregate=np.median
    )


def find_beats(audio, hint_bpm):
    mono = _mono(audio)
    if len(mono) < SAMPLE_RATE * SHORTEST_SONG_S:
        return np.zeros(0)
    strength = _onsets(mono)
    start = hint_bpm if 60.0 <= hint_bpm <= 200.0 else 120.0
    times = _tracked(mono, strength, start)
    if len(times) < 8:
        return times
    found = 60.0 / float(np.median(np.diff(times)))
    hits = (strength, _low_onsets(mono))
    sure = bar_pulse(hits, found)
    for step in OTHER_PULSES:
        other = found * step
        while other > TEMPO_SEARCH_BPM[1]:
            other /= 2
        while other < TEMPO_SEARCH_BPM[0]:
            other *= 2
        score = bar_pulse(hits, other)
        if score <= CLEARER_PULSE * sure:
            continue
        again = _tracked(mono, strength, other, sure=True)
        if len(again) < 8:
            continue
        pace = 60.0 / float(np.median(np.diff(again)))
        turn = math.log2(pace / other)
        if abs(turn - round(turn)) < 0.1:
            times, sure = again, score
    return on_one_grid(times, hits)


def _beat_waves(hits, pulses):
    count = min(len(strength) for strength in hits)
    times = np.arange(count) * ONSET_HOP / SAMPLE_RATE
    waves = [
        (strength[:count] - strength[:count].mean()) / (strength.std() + 1e-9)
        for strength in hits
    ]
    return np.array(
        [
            sum(
                abs(np.dot(wave, np.exp(-2j * np.pi * fold * pulse * times)))
                for wave in waves
                for fold in GRID_FOLDS
            )
            for pulse in pulses
        ]
    )


def _steady_share(hits, pulse):
    count = min(len(strength) for strength in hits)
    both = sum(s[:count] / (s.std() + 1e-9) for s in hits)
    size = int(GRID_WINDOW_BEATS / pulse * SAMPLE_RATE / ONSET_HOP)
    windows = count // size
    if windows < FEWEST_GRID_WINDOWS:
        return 0.0
    times = np.arange(windows * size) * ONSET_HOP / SAMPLE_RATE
    turns = np.exp(-2j * np.pi * GRID_FOLDS[1] * pulse * times)
    held = both[: windows * size].reshape(windows, size)
    held = held - held.mean(axis=1, keepdims=True)
    found = np.sum(held * turns.reshape(windows, size), axis=1)
    return float(abs(found.sum()) / (np.abs(found).sum() + 1e-9))


def on_one_grid(times, hits):
    pulse = 1.0 / float(np.median(np.diff(times)))
    count = min(len(strength) for strength in hits)
    seconds = count * ONSET_HOP / SAMPLE_RATE
    for reach, parts in (
        (GRID_REACH * pulse, 6.0),
        (1.0 / (4.0 * seconds), 60.0),
    ):
        tried = np.arange(pulse - reach, pulse + reach, 1.0 / parts / seconds)
        pulse = float(tried[np.argmax(_beat_waves(hits, tried))])
    if _steady_share(hits, pulse) < STEADY_GRID:
        return times

    def grid(start):
        return np.arange(start % (1.0 / pulse), seconds, 1.0 / pulse)

    def score(start):
        return sum(on_beat(grid(start), s) / (s.std() + 1e-9) for s in hits)

    starts = np.arange(0.0, 1.0 / pulse, GRID_STEP_S)
    scores = [score(start) for start in starts]
    best = float(starts[int(np.argmax(scores))])
    other = best + 0.5 / pulse
    if score(other) > UNSURE_PHASE * max(scores):
        off = np.abs(np.angle(np.exp(2j * np.pi * pulse * (times - best))))
        if np.median(off) > np.pi / 2:
            best = other
    return grid(best)


def _tracked(mono, strength, start, sure=False):
    _tempo, frames = librosa.beat.beat_track(
        onset_envelope=strength,
        sr=SAMPLE_RATE,
        hop_length=ONSET_HOP,
        start_bpm=start,
        bpm=start if sure else None,
        tightness=BEAT_TIGHTNESS,
        trim=False,
    )
    times = librosa.frames_to_time(frames, sr=SAMPLE_RATE, hop_length=ONSET_HOP)
    if len(times) < 8:
        return np.zeros(0)
    step = float(np.median(np.diff(times)))
    times = _evened(times, step)
    gaps = np.diff(times)
    if np.mean(np.abs(gaps / step - 1.0) > BEAT_SPREAD_LIMIT) > BAD_BEAT_SHARE:
        first = float(np.median((times - times[0]) % step)) + times[0]
        count = int((len(mono) / SAMPLE_RATE - first) / step)
        rigid = first + step * np.arange(count)
        loose = steadied(times)
        return max((rigid, loose), key=lambda grid: on_beat(grid, strength))
    return refined(times, mono)


def steadied(times):
    from scipy.ndimage import median_filter, uniform_filter1d

    times = np.asarray(times, dtype=np.float64)
    if len(times) < STEADY_GAPS:
        return times
    gaps = median_filter(np.diff(times), size=STEADY_GAPS, mode="nearest")
    even = times[0] + np.r_[0.0, np.cumsum(gaps)]
    drift = uniform_filter1d(times - even, STEADY_DRIFT_BEATS, mode="nearest")
    return even + drift


def on_beat(times, strength):
    frames = np.round(np.asarray(times) * SAMPLE_RATE / ONSET_HOP).astype(
        np.int64
    )
    frames = frames[(frames >= 0) & (frames < len(strength))]
    if not frames.size:
        return 0.0
    near = np.maximum.reduce(
        [
            strength[np.clip(frames + k, 0, len(strength) - 1)]
            for k in (-1, 0, 1)
        ]
    )
    return float(np.mean(near))


def refined(times, mono):
    strength = spectra.onset_strength(
        y=mono, sr=SAMPLE_RATE, hop_length=FINE_HOP, n_fft=FINE_FFT
    )
    if not strength.size:
        return times
    floor = float(np.median(strength))
    reach = int(FINE_REACH_S * SAMPLE_RATE / FINE_HOP)
    out = []
    for time in times:
        at = int(round(time * SAMPLE_RATE / FINE_HOP))
        lo, hi = max(0, at - reach), min(strength.size, at + reach + 1)
        if hi <= lo:
            out.append(float(time))
            continue
        peak = lo + int(np.argmax(strength[lo:hi]))
        moved = strength[peak] > 2 * floor
        out.append(peak * FINE_HOP / SAMPLE_RATE if moved else float(time))
    out = np.asarray(out)
    keep = np.r_[True, np.diff(out) > 0]
    return out[keep]


def _evened(times, step):
    fixed = [float(times[0])]
    for t in times[1:]:
        gap = float(t) - fixed[-1]
        if gap < 0.5 * step:
            continue
        missing = int(round(gap / step)) - 1
        for _k in range(1, missing + 1):
            fixed.append(fixed[-1] + gap / (missing + 1))
        fixed.append(float(t))
    return np.asarray(fixed)


def folded(beats, fold, strength=None):
    if fold == 2.0:
        index = np.arange(0, len(beats) - 0.5, 0.5)
        return np.interp(index, np.arange(len(beats)), beats)
    if fold == 0.5:
        if strength is None:
            return beats[::2]
        return max(
            (beats[::2], beats[1::2]), key=lambda half: on_beat(half, strength)
        )
    return beats


def pulse(strength, bpm):
    if bpm <= 0 or len(strength) < 4:
        return 0.0
    moves = np.asarray(strength, dtype=np.float64)
    moves = moves - moves.mean()
    lag = 60.0 / bpm * SAMPLE_RATE / ONSET_HOP
    low = max(1, int(math.floor(lag * (1 - PULSE_REACH))))
    high = min(len(moves) - 2, int(math.ceil(lag * (1 + PULSE_REACH))))
    if high < low:
        return 0.0
    power = float(np.dot(moves, moves)) + 1e-12
    return max(
        float(np.dot(moves[:-k], moves[k:]))
        / power
        * len(moves)
        / (len(moves) - k)
        for k in range(low, high + 1)
    )


def bar_pulse(hits, bpm):
    return sum(
        max(0.0, pulse(strength, bpm / beats))
        for strength in hits
        for beats in PULSE_BEATS
    )


def _low_onsets(mono):
    spec = spectra.magnitudes(mono, 2048, ONSET_HOP)
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=2048)
    low = spec[freqs < BASS_HZ]
    rise = np.maximum(0.0, np.diff(low, axis=1, prepend=low[:, :1]))
    return rise.sum(axis=0)


def find_downbeat(audio, beats, bar_beats=BAR_BEATS):
    if len(beats) < bar_beats * 2:
        return 0
    spectrum = spectra.magnitudes(_mono(audio), 2048, ONSET_HOP)
    frames = librosa.time_to_frames(beats, sr=SAMPLE_RATE, hop_length=ONSET_HOP)
    frames = np.clip(frames, 0, spectrum.shape[1] - 1)
    marks = _marked(_strikes(spectrum, frames, KICK_HZ))
    marks -= SNARE_SHARE * _marked(_strikes(spectrum, frames, SNARE_HZ))
    mono = librosa.resample(
        _mono(audio), orig_sr=SAMPLE_RATE, target_sr=TURN_RATE
    )
    for octaves, reaches in CHORD_TURNS:
        chords = _beat_chords(mono, beats, octaves)
        for reach in reaches:
            marks += _marked(_chord_turns(chords, reach))
    score = [float(np.mean(marks[p::bar_beats])) for p in range(bar_beats)]
    return int(np.argmax(score))


def _marked(values):
    return (values - values.mean()) / (values.std() + 1e-9)


def _strikes(spectrum, frames, band_hz):
    hz = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=2048)
    rows = (hz >= band_hz[0]) & (hz < band_hz[1])
    loud = np.log1p(1000.0 * spectrum[rows] / (spectrum.max() + 1e-9))
    hits = np.maximum(0.0, np.diff(loud, axis=1, prepend=loud[:, :1]))
    hits = hits.mean(axis=0)
    return np.array(
        [
            hits[max(0, at - NEAR_FRAMES) : at + NEAR_FRAMES + 1].max()
            for at in frames
        ]
    )


def _beat_chords(mono, times, octaves):
    chroma = librosa.feature.chroma_cqt(
        y=mono, sr=TURN_RATE, hop_length=ONSET_HOP, n_octaves=octaves
    )
    frames = librosa.time_to_frames(times, sr=TURN_RATE, hop_length=ONSET_HOP)
    frames = np.clip(frames, 0, chroma.shape[1])
    totals = np.cumsum(np.pad(chroma, ((0, 0), (1, 0))), axis=1)
    ends = np.r_[frames[1:], chroma.shape[1]]
    beats = (totals[:, ends] - totals[:, frames]) / np.maximum(ends - frames, 1)
    return beats


def _chord_turns(chords, reach):
    count = chords.shape[1]
    turns = np.zeros(count)
    for at in range(reach, count - reach + 1):
        before = chords[:, at - reach : at].mean(axis=1)
        after = chords[:, at : at + reach].mean(axis=1)
        turns[at] = 1.0 - _cos(before, after)
    return turns


def bar_starts(track, bar_beats=BAR_BEATS):
    return track.beats[track.downbeat :: bar_beats]


def _spans(starts):
    return [
        (int(a * SAMPLE_RATE), int(b * SAMPLE_RATE))
        for a, b in zip(starts[:-1], starts[1:], strict=False)
    ]


def bar_levels(audio, starts):
    return np.asarray([_power_db(audio[a:b]) for a, b in _spans(starts)])


def bar_sung(vocal, starts):
    mono = _mono(vocal)
    count = len(mono) // LEVEL_FRAME
    if count == 0:
        return np.zeros(max(0, len(starts) - 1))
    frames = mono[: count * LEVEL_FRAME].reshape(count, LEVEL_FRAME)
    power = _db(np.mean(np.square(frames, dtype=np.float64), axis=1))
    loud = float(np.percentile(power, 95))
    active = power > loud - QUIET_UNDER_LOUD_DB
    out = []
    for a, b in _spans(starts):
        part = active[
            a // LEVEL_FRAME : max(a // LEVEL_FRAME + 1, b // LEVEL_FRAME)
        ]
        out.append(float(part.mean()) if part.size else 0.0)
    return np.asarray(out)


def bar_tones(audio, starts):
    mono = _mono(audio)
    chroma = librosa.feature.chroma_stft(
        y=mono, sr=SAMPLE_RATE, hop_length=TONE_HOP
    )
    out = []
    for a, b in _spans(starts):
        lo = a // TONE_HOP
        hi = max(lo + 1, b // TONE_HOP)
        tone = (
            chroma[:, lo:hi].mean(axis=1)
            if lo < chroma.shape[1]
            else np.zeros(12)
        )
        size = float(np.linalg.norm(tone))
        out.append(tone / size if size > 0 else tone)
    return np.asarray(out, dtype=np.float64).reshape(-1, 12)


def _cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def find_sections(sung, played, tones):
    count = len(sung)
    if count == 0:
        return ()
    singing = np.asarray(sung) >= SUNG_SHARE
    entries = [
        b for b in range(count) if singing[b] and (b == 0 or not singing[b - 1])
    ]
    phase = entries[0] % BLOCK_BARS if entries else 0
    edges = sorted({0, count, *range(phase, count, BLOCK_BARS)})
    blocks = [
        (a, b) for a, b in zip(edges[:-1], edges[1:], strict=False) if b > a
    ]
    feats = [
        (
            tones[a:b].mean(axis=0),
            float(np.mean(played[a:b])),
            float(np.mean(singing[a:b])),
        )
        for a, b in blocks
    ]
    novelty = [0.0] + [
        (1 - _cos(ta, tb)) + abs(la - lb) / 6.0 + abs(sa - sb)
        for (ta, la, sa), (tb, lb, sb) in zip(
            feats[:-1], feats[1:], strict=False
        )
    ]
    cut = float(np.percentile(novelty[1:], 25)) if len(novelty) > 1 else 0.0
    cut = max(cut, NOVELTY_FLOOR)
    spans, first = [], 0
    for i in range(1, len(blocks)):
        length = blocks[i][0] - blocks[first][0]
        flip = (feats[i][2] >= 0.5) != (feats[i - 1][2] >= 0.5)
        new = novelty[i] > cut * (1 + NOVELTY_SHARE)
        if (
            flip
            or (new and length >= SHORTEST_PART_BARS)
            or length >= LONGEST_PART_BARS
        ):
            spans.append((blocks[first][0], blocks[i][0]))
            first = i
    spans.append((blocks[first][0], count))
    return label_sections(spans, singing, played, tones)


def label_sections(spans, singing, played, tones):
    sung = [float(np.mean(singing[a:b])) >= 0.5 for a, b in spans]
    level = [float(np.mean(played[a:b])) for a, b in spans]
    tone = [tones[a:b].mean(axis=0) for a, b in spans]
    sung_ids = [i for i in range(len(spans)) if sung[i]]
    chorus_ids = set()
    if sung_ids:
        top = max(sung_ids, key=lambda i: level[i])
        chorus_ids = {
            i
            for i in sung_ids
            if level[i] >= level[top] - CHORUS_LEVEL_DB
            and _cos(tone[i], tone[top]) >= SAME_SECTION
        }
        if len(chorus_ids) == len(sung_ids) > 1:
            chorus_ids = {
                i
                for i in sung_ids
                if _cos(tone[i], tone[top]) >= SAME_SECTION_STRICT
            }
    out = []
    for i, (a, b) in enumerate(spans):
        if sung[i]:
            kind = "chorus" if i in chorus_ids else "verse"
        elif not sung_ids or i < sung_ids[0]:
            kind = "intro"
        elif i > sung_ids[-1]:
            kind = "outro"
        else:
            kind = "break"
        out.append(Section(a, b - a, kind, sung[i]))
    return tuple(out)


def drive_of(audio):
    mono = _mono(audio)
    size = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    if len(mono) < SAMPLE_RATE or size <= 0:
        return 0.0
    return float(np.mean(_onsets(mono / size)))


def _only_voice(track):
    if not (track.has_vocal and track.has_music):
        return
    voice, rest = (_power_db(part(track)) for part in (vocal_of, music_of))
    if rest < voice - NO_MUSIC_DB:
        track.has_music = False
        track.audio[:, 2:4] = 0.0


def placed_voice(track, target_bpm, bar_beats=BAR_BEATS):
    voice = vocal_of(track)
    size = SAMPLE_RATE // 50
    count = len(voice) // size
    if not track.has_vocal or not count:
        return None
    levels = _db(
        np.mean(
            np.square(voice[: count * size].reshape(count, -1), dtype=float),
            axis=1,
        )
    )
    heard = np.flatnonzero(levels > levels.max() - VOICE_EDGE_DB)
    voice = voice[heard[0] * size : (heard[-1] + 1) * size]
    if len(voice) < SHORTEST_VOICE_S * SAMPLE_RATE:
        return None
    beat = 60.0 / target_bpm
    bar = beat * bar_beats * SAMPLE_RATE
    bars = math.ceil(len(voice) / bar)
    turns = math.ceil(PLACED_BARS / bars)
    audio = np.zeros((math.ceil(bar * bars * turns), 4), dtype=np.float32)
    for turn in range(turns):
        at = int(round(turn * bars * bar))
        audio[at : at + len(voice), :2] = voice[: len(audio) - at]
    return replace(
        track,
        audio=audio,
        has_music=False,
        beats=np.arange(bars * turns * bar_beats + 1) * beat,
        bpm=float(target_bpm),
        placed=True,
    )


def listen(track):
    _only_voice(track)
    track.beats = find_beats(_grid_audio(track), track.song.bpm)
    if len(track.beats) >= 2:
        track.bpm = 60.0 / float(np.median(np.diff(track.beats)))
    return track


def analyse(track, target_bpm, bar_beats=BAR_BEATS):
    from korshmer.audio_processing import mashup_harmony

    grid = _grid_audio(track)
    fold = tempo_fold(track.bpm, target_bpm)
    hits = _low_onsets(_mono(grid)) if fold == 0.5 else None
    track.beats = folded(track.beats, fold, hits)
    track.bpm = 60.0 / float(np.median(np.diff(track.beats)))
    if not track.placed:
        track.downbeat = find_downbeat(
            music_of(track) if track.has_music else grid,
            track.beats,
            bar_beats,
        )
    starts = bar_starts(track, bar_beats)
    bars = max(0, len(starts) - 1)
    track.sung = (
        bar_sung(vocal_of(track), starts) if track.has_vocal else np.zeros(bars)
    )
    track.played = (
        bar_levels(music_of(track), starts)
        if track.has_music
        else np.full(bars, SILENT_DB)
    )
    track.tones = bar_tones(grid, starts)
    if track.has_vocal:
        track.notes = mashup_harmony.sung_notes(vocal_of(track), starts)
    if track.has_music:
        track.chords = mashup_harmony.played_tones(music_of(track), starts)
    track.drive = drive_of(grid)
    track.sections = find_sections(track.sung, track.played, track.tones)
    return track


def beat_times(track, first, last, beats=None):
    beats = track.beats if beats is None else beats
    step = float(np.median(np.diff(beats)))
    index = np.arange(first, last + 1)
    inside = np.clip(index, 0, len(beats) - 1)
    return beats[inside] + (index - inside) * step


def _stretched(audio, ratio, shift, voice=False):
    from pedalboard import time_stretch

    out = time_stretch(
        np.ascontiguousarray(audio.T),
        float(SAMPLE_RATE),
        stretch_factor=ratio,
        pitch_shift_in_semitones=float(shift),
        high_quality=True,
        preserve_formants=False,
    ).T
    out = np.ascontiguousarray(out, dtype=np.float32)
    if not (voice and shift):
        return out
    from korshmer.audio_processing import dynamic_eq

    return dynamic_eq.toned_like(out, audio, SAMPLE_RATE)


def _all_stretched(jobs):
    from concurrent.futures import ThreadPoolExecutor

    from korshmer.utils.worker_count import compute_worker_count

    if len(jobs) < 2:
        return [_stretched(*job) for job in jobs]
    with ThreadPoolExecutor(compute_worker_count("compute")) as pool:
        return list(pool.map(lambda job: _stretched(*job), jobs))


def even_beats(times):
    times = np.asarray(times, dtype=np.float64)
    if len(times) < 3:
        return times
    index = np.arange(len(times))
    slope, start = np.polyfit(index, times, 1)
    line = start + slope * index
    if float(np.max(np.abs(times - line))) <= EVEN_BEATS_S:
        return line
    return steadied(times)


def _resampled(audio, length):
    if len(audio) == length or len(audio) < 2 or length < 2:
        return _take(audio, 0, length)
    out = librosa.resample(
        np.ascontiguousarray(audio.T),
        orig_sr=SAMPLE_RATE * len(audio) / length,
        target_sr=SAMPLE_RATE,
        res_type="soxr_hq",
    ).T
    return _take(np.ascontiguousarray(out, dtype=np.float32), 0, length)


def _paced(audio, times, total):
    from scipy.interpolate import PchipInterpolator

    first = max(0, int(times[0] * SAMPLE_RATE) - SAMPLE_RATE // 10)
    last = min(len(audio), int(times[-1] * SAMPLE_RATE) + SAMPLE_RATE // 10)
    if last - first < SAMPLE_RATE // 10:
        return np.zeros((total, audio.shape[1]), dtype=np.float32)
    fine = librosa.resample(
        np.ascontiguousarray(audio[first:last].T),
        orig_sr=SAMPLE_RATE,
        target_sr=PACE_DETAIL * SAMPLE_RATE,
        res_type="soxr_hq",
    )
    marks = np.linspace(0, total, len(times))
    source = PchipInterpolator(marks, times * SAMPLE_RATE)(np.arange(total))
    at = (source - first) * PACE_DETAIL
    grid = np.arange(fine.shape[1])
    return np.stack(
        [np.interp(at, grid, side, left=0.0, right=0.0) for side in fine],
        axis=1,
    ).astype(np.float32)


def warp_beats(
    audio,
    times,
    target_bpm,
    shift,
    chunk=CHUNK_BEATS,
    voice=False,
    halves=None,
    wanted_half=0.5,
):
    beat = 60.0 / target_bpm * SAMPLE_RATE
    count = len(times) - 1
    total = int(round(count * beat))
    if halves is not None and not np.any(np.isfinite(halves)):
        halves = None
    if count > 0 and not shift and halves is None:
        line = np.linspace(times[0], times[-1], count + 1)
        speed = (times[-1] - times[0]) * SAMPLE_RATE / max(1, total)
        if (
            abs(speed - 1.0) <= SAME_SPEED
            and float(np.max(np.abs(times - line))) <= EVEN_BEATS_S
        ):
            first = int(round(times[0] * SAMPLE_RATE))
            last = int(round(times[-1] * SAMPLE_RATE))
            return _resampled(_take(audio, first, last - first), total)
    if count > 0 and not shift and halves is None:
        paces = np.diff(times) * SAMPLE_RATE / beat
        if float(np.max(np.abs(paces - 1.0))) <= SAME_PITCH:
            return _paced(audio, times, total)
    out = np.zeros((total, audio.shape[1]), dtype=np.float32)
    fade = int(JOIN_FADE_S * SAMPLE_RATE)
    marks = np.round(times * SAMPLE_RATE).astype(np.int64)
    gaps = np.diff(times) * SAMPLE_RATE / beat
    spans, jobs = [], []
    for lo in range(0, count, chunk):
        hi = min(count, lo + chunk)
        first = int(marks[lo] - round(JOIN_MARGIN_S * SAMPLE_RATE * gaps[lo]))
        last = int(
            marks[hi] + round(JOIN_MARGIN_S * SAMPLE_RATE * gaps[hi - 1])
        )
        piece = _take(audio, first, last - first)
        ratio = np.full(len(piece), gaps[hi - 1], dtype=np.float64)
        ratio[: marks[lo] - first] = gaps[lo]
        for k in range(lo, hi):
            ratio[marks[k] - first : marks[k + 1] - first] = gaps[k]
            if halves is not None and np.isfinite(halves[k]):
                middle = marks[k] + round(halves[k] * (marks[k + 1] - marks[k]))
                early = halves[k] / wanted_half
                late = (1 - halves[k]) / (1 - wanted_half)
                ratio[marks[k] - first : middle - first] *= early
                ratio[middle - first : marks[k + 1] - first] *= late
        spans.append((lo, hi, first))
        jobs.append((piece, ratio, shift, voice))
    for (lo, hi, first), stretched in zip(
        spans, _all_stretched(jobs), strict=True
    ):
        lead = int(round((marks[lo] - first) / gaps[lo]))
        early = int(JOIN_EARLY_S * SAMPLE_RATE)
        place = int(round(lo * beat))
        a = max(0, place - early - fade) if lo else 0
        b = int(round(hi * beat)) - early if hi < count else total
        piece = _take(stretched, lead - (place - a), b - a)
        if lo:
            piece[:fade] *= np.linspace(0, 1, fade)[:, None]
        if hi < count:
            piece[-fade:] *= np.linspace(1, 0, fade)[:, None]
        out[a:b] += piece
    return out


class Stems:
    def __init__(
        self,
        tracks,
        target_bpm,
        bar_beats=BAR_BEATS,
        step=None,
    ):
        self.step = step or (lambda done: None)
        self.done = 0
        self.tracks = tracks
        self.bpm = target_bpm
        self.bar_beats = bar_beats
        self.beat = 60.0 / target_bpm * SAMPLE_RATE
        self.gains = {}
        self.loud = {}
        self.tones = {}
        self.leaks = {}
        self.even = {}
        self.hits = {}

    def gain(self, index, columns):
        key = (index, columns)
        if key not in self.gains:
            audio = self.tracks[index].audio[:, columns : columns + 2]
            level = lufs(audio)
            wanted = MUSIC_LUFS + (VOCAL_OVER_MUSIC_LU if columns == 0 else 0)
            self.gains[key] = (
                10 ** ((wanted - level) / 20) if level > QUIET_LUFS else 1.0
            )
        return self.gains[key]

    def vocal_peak(self, index):
        if index not in self.loud:
            whole = np.abs(_mono(vocal_of(self.tracks[index])))
            sound = whole[whole > 0]
            self.loud[index] = (
                float(np.percentile(sound, 99)) * self.gain(index, 0)
                if sound.size
                else 0.0
            )
        return self.loud[index]

    def balance(self, index, columns):
        from scipy.signal import welch

        mono = _mono(self.tracks[index].audio[:, columns : columns + 2])
        if len(mono) < SAMPLE_RATE or not np.any(mono):
            return None
        freqs, power = welch(mono, SAMPLE_RATE, nperseg=4096)
        total = float(power.sum()) + 1e-20
        return [
            10.0
            * np.log10(
                float(power[(freqs >= low) & (freqs < high)].sum()) / total
                + 1e-12
            )
            for low, high in TONE_BANDS_HZ
        ]

    def tone_gains(self, index, columns):
        if columns not in self.tones:
            found = {}
            for number, track in enumerate(self.tracks):
                wanted = track.has_vocal if columns == 0 else track.has_music
                spread = self.balance(number, columns) if wanted else None
                if spread is not None:
                    found[number] = spread
            middle = (
                np.median(np.asarray(list(found.values())), axis=0)
                if len(found) > 1
                else None
            )
            self.tones[columns] = {
                number: np.clip(
                    middle - np.asarray(spread), -TONE_REACH_DB, TONE_REACH_DB
                )
                for number, spread in found.items()
                if middle is not None
            }
        return self.tones[columns].get(index)

    def toned(self, piece, index, columns):
        gains = self.tone_gains(index, columns)
        out = piece
        if gains is not None:
            for (low, high), gain in zip(TONE_BANDS_HZ, gains, strict=True):
                if abs(gain) >= 0.25:
                    out = out + (10 ** (gain / 20) - 1.0) * _band(
                        piece, low, high
                    )
        if columns == 0:
            out = out - _band(out, None, VOCAL_LOW_CUT_HZ)
        return np.ascontiguousarray(out, dtype=np.float32)

    def leak(self, index):
        from korshmer.audio_processing import stem_quality

        if index not in self.leaks:
            track = self.tracks[index]
            self.leaks[index] = (
                stem_quality.rate_stem(
                    music_of(track).T, vocal_of(track).T, SAMPLE_RATE
                ).leak
                if track.has_vocal and track.has_music
                else 0.0
            )
        return self.leaks[index]

    def heard(self, index, columns):
        from korshmer.audio_processing import mashup_feel

        key = (index, columns)
        if key not in self.hits:
            track = self.tracks[index]
            times, weights = mashup_feel.hits_of(
                track.audio[:, columns : columns + 2]
            )
            feel = mashup_feel.feel_of(times, weights, self.steady(index))
            self.hits[key] = times, weights, feel
        return self.hits[key]

    def halves(self, index, player, times):
        from korshmer.audio_processing import mashup_feel

        if player is None or player == index:
            return None, 0.5
        hits, weights, own = self.heard(index, 0)
        wanted = self.heard(player, 2)[2]
        found = mashup_feel.halves(hits, weights, times, own, wanted)
        return found, wanted or 0.5

    def slots(self, player):
        from korshmer.audio_processing import mashup_grid

        return mashup_grid.slots_for(self.heard(player, 2)[2])

    def steady(self, index):
        from korshmer.audio_processing import mashup_grid

        if index not in self.even:
            track = self.tracks[index]
            self.even[index] = mashup_grid.in_phase(
                even_beats(track.beats), _grid_audio(track)
            )
        return self.even[index]

    def get(
        self,
        index,
        columns,
        bar,
        before,
        length,
        counted=True,
        player=None,
        shift=None,
    ):
        track = self.tracks[index]
        at = track.downbeat + bar * self.bar_beats
        first = at - int(math.ceil(before / self.beat)) - 1
        last = at + int(math.ceil((length - before) / self.beat)) + 1
        times = beat_times(track, first, last, self.steady(index))
        audio = track.audio[:, columns : columns + 2]
        chunk = VOCAL_CHUNK_BEATS if columns == 0 else CHUNK_BEATS
        out = warp_beats(
            audio,
            times,
            self.bpm,
            track.shift if shift is None else shift,
            chunk,
            columns == 0,
            *self.halves(index, player, times),
        )
        if counted:
            self.done += 1
            self.step(self.done)
        start = int(round((at - first) * self.beat)) - before
        piece = _take(out, start, length) * self.gain(index, columns)
        return self.toned(piece, index, columns)


MUSIC_FOR = {
    "verse": ("verse", "break", "intro"),
    "chorus": ("chorus", "break", "outro"),
}


def music_holds(track, first, bars):
    if first < 0 or first + bars > len(track.played):
        return False
    known = track.played[track.played > SILENT_DB / 2]
    if not known.size:
        return False
    loud = float(np.percentile(known, 90))
    floor = loud - MUSIC_UNDER_LOUD_DB
    return bool(np.all(track.played[first : first + bars] > floor))


def _triads():
    found = []
    for root in range(SEMITONES_PER_OCTAVE):
        for third in (4, 3):
            found.append(
                frozenset(
                    (root + step) % SEMITONES_PER_OCTAVE
                    for step in (0, third, 7)
                )
            )
    return tuple(found)


TRIADS = _triads()


def bar_chords(tones):
    chords = []
    for tone in tones:
        if not np.any(tone):
            chords.append(None)
            continue
        chords.append(
            max(TRIADS, key=lambda triad: sum(tone[note] for note in triad))
        )
    return chords


def chords_agree(a, b):
    if a is None or b is None:
        return True
    return len(a & b) >= SHARED_CHORD_TONES


def chord_fit(sung, played):
    pairs = list(zip(bar_chords(sung), bar_chords(played), strict=False))
    if not pairs:
        return 0.0
    return sum(chords_agree(a, b) for a, b in pairs) / len(pairs)


def harmony(singer, sung_bar, player, played_bar, bars, tune=None):
    if tune is not None:
        from korshmer.audio_processing import mashup_harmony

        found = mashup_harmony.fit(
            singer, sung_bar, player, played_bar, bars, tune - player.shift
        )
        return GOOD_FIT + found - mashup_harmony.REAL_SONG_FIT
    a = singer.tones[sung_bar : sung_bar + bars]
    b = player.tones[played_bar : played_bar + bars]
    n = min(len(a), len(b))
    if n == 0:
        return -1.0
    a = np.roll(a[:n], singer.shift, axis=1)
    b = np.roll(b[:n], player.shift, axis=1)
    notes = float(np.mean([_cos(x, y) for x, y in zip(a, b, strict=False)]))
    return (1.0 - CHORD_SHARE) * notes + CHORD_SHARE * chord_fit(a, b)


def music_level(track, first, bars):
    return float(np.mean(track.played[first : first + bars]))


def times_used(used, first, bars):
    if not used:
        return 0.0
    return sum(used.get(bar, 0) for bar in range(first, first + bars)) / bars


def is_short_voice(track):
    return track.placed or (
        not track.has_music and len(track.played) <= LONGEST_PART_BARS
    )


def _unheard(used, choices, bars):
    fresh = [f for f in choices if not times_used(used, f, bars)]
    after_solo = [
        f
        for f in fresh
        if f >= SOLO_BARS and not times_used(used, f - SOLO_BARS, SOLO_BARS)
    ]
    return min(after_solo or fresh, default=None)


def pick_music(
    singer,
    sung_bar,
    player,
    bars,
    kinds,
    above=None,
    used=None,
    after=None,
    tune=None,
):
    def fit(first):
        return harmony(singer, sung_bar, player, first, bars, tune)

    def agrees(first):
        return tune is None or fit(first) >= GOOD_FIT

    if is_short_voice(singer):
        steps = range(0, len(player.played) - bars + 1, BLOCK_BARS)
        fresh = _unheard(
            used,
            [f for f in steps if music_holds(player, f, bars) and agrees(f)],
            bars,
        )
        if fresh is not None:
            return fresh
    choices = []
    for kind in kinds:
        choices = [
            first
            for section in player.sections
            if section.kind == kind
            for first in range(
                section.first, section.first + section.bars, BLOCK_BARS
            )
            if music_holds(player, first, bars)
        ]
        if any(map(agrees, choices)):
            break
    if not any(map(agrees, choices)):
        choices = [
            first
            for first in range(0, len(player.played) - bars + 1, BLOCK_BARS)
            if music_holds(player, first, bars)
        ]
    if not choices:
        return None
    return max(
        choices,
        key=lambda f: (
            agrees(f),
            above is None or music_level(player, f, bars) >= above,
            fit(f)
            - USED_MUSIC_COST * times_used(used, f, bars)
            + PLAY_ON_WORTH * (f == after),
            -f,
        ),
    )


def _grown(track, kind, first, bars):
    if bars >= PHRASE_BARS[0]:
        return kind, first, bars
    more = PHRASE_BARS[0] - bars
    ways = (first - more, first) if kind == "verse" else (first, first - more)
    sung = {
        bar
        for section in track.sections
        if section.sung
        for bar in range(section.first, section.first + section.bars)
    }
    for start in ways:
        added = set(range(start, start + bars + more)) - set(
            range(first, first + bars)
        )
        if (
            start >= 0
            and start + bars + more <= len(track.sung)
            and not added & sung
        ):
            return kind, start, bars + more
    return kind, first, bars


def _phrases(section, longest):
    lengths = []
    left = section.bars
    while left > longest:
        rest = left - longest
        lengths.append(longest if rest >= BLOCK_BARS else longest - BLOCK_BARS)
        left -= lengths[-1]
    lengths.append(left)
    first = section.first
    for bars in lengths:
        yield section.kind, first, bars
        first += bars


def sung_turns(track, longest=LONGEST_PART_BARS, with_verse=True):
    most = longest * (2 if with_verse else 1)
    turns = []
    turn = []
    for section in track.sections:
        if not section.sung:
            continue
        for phrase in _phrases(section, longest):
            part = _grown(track, *phrase)
            bars = sum(bars for _kind, _first, bars in turn)
            if turn and (turn[-1][0] == "chorus" or bars + part[2] > most):
                turns.append(turn)
                turn = []
            turn.append(part)
    if turn:
        turns.append(turn)
    if not with_verse:
        turns.sort(key=lambda parts: parts[-1][0] != "chorus")
    return turns


@dataclass(frozen=True)
class MusicForTurn:
    starts: list
    rises: bool
    fits: list
    tunes: tuple

    @property
    def fit(self):
        return float(np.mean(self.fits))


def _music_in_tune(singer, player, wanted, used, tunes):
    starts, level, rises, fits, after = [], None, [], [], None
    for (kind, first, bars), tune in zip(wanted, tunes, strict=True):
        start = pick_music(
            singer,
            first,
            player,
            bars,
            MUSIC_FOR[kind],
            level,
            used,
            after,
            tune,
        )
        if start is None:
            return None
        rises.append(level is None or music_level(player, start, bars) >= level)
        level = music_level(player, start, bars)
        after = start + bars
        starts.append(start)
        fits.append(harmony(singer, first, player, start, bars, tune))
    return MusicForTurn(starts, all(rises), fits, tunes)


def _tune_worth(found):
    from korshmer.audio_processing import mashup_harmony

    worst = min(min(found.fits), GOOD_FIT)
    moved = [mashup_harmony.shift_cost(tune) for tune in found.tunes]
    return found.fit + worst - float(np.mean(moved))


def music_for(singer, player, wanted, used=None):
    from korshmer.audio_processing import mashup_harmony

    if not mashup_harmony.known(singer, player):
        return _music_in_tune(
            singer, player, wanted, used, (None,) * len(wanted)
        )
    every = range(-MOST_VOICE_SHIFT, MOST_VOICE_SHIFT + 1)

    def best_of(choices):
        tried = (
            _music_in_tune(singer, player, wanted, used, tunes)
            for tunes in choices
        )
        return max(
            (found for found in tried if found is not None),
            key=_tune_worth,
            default=None,
        )

    best = best_of((tune,) * len(wanted) for tune in every)
    if best is None or min(best.fits) >= GOOD_FIT:
        return best
    for number in range(len(wanted)):
        if best.fits[number] < GOOD_FIT:
            head, tail = best.tunes[:number], best.tunes[number + 1 :]
            best = best_of([best.tunes, *((*head, t, *tail) for t in every)])
    return best


def turn_shape(count):
    room = min(MOST_BARS, SHAPE_BARS) - INTRO_BARS - OUTRO_BARS
    gap = BREAK_BARS + RELEASE_BARS
    shapes = (
        (LONGEST_PART_BARS, True),
        (SHORTEST_PART_BARS, True),
        (SHORTEST_PART_BARS, False),
    )
    for longest, with_verse in shapes:
        bars = gap + longest * (2 if with_verse else 1)
        if count * bars <= room:
            return longest, with_verse
    return shapes[-1]


def _own_music(track, wanted):
    if any(first + bars > len(track.played) for _kind, first, bars in wanted):
        return None
    count = len(wanted)
    starts = [first for _kind, first, _bars in wanted]
    return MusicForTurn(starts, False, [1.0] * count, (track.shift,) * count)


def _music_turn(tracks, singer, wanted, players, used, last):
    if players == [singer]:
        found = _own_music(tracks[singer], wanted)
        return None if found is None else (0, singer, found)
    best = None
    for player in players:
        if player == singer:
            continue
        found = music_for(tracks[singer], tracks[player], wanted, used[player])
        if found is None:
            continue
        score = (
            -sum(used[player].values()),
            found.fit >= GOOD_FIT,
            player != last,
            found.rises,
            found.fit,
            -((player - singer) % len(tracks)),
        )
        if best is None or score > best[0]:
            best = (score, player, found)
    return best


def backbone_of(tracks, singers, players, longest, with_verse):
    best = None
    for player in players:
        fits = []
        for singer in singers:
            if singer == player:
                continue
            wanted = sung_turns(tracks[singer], longest, with_verse)[0]
            found = music_for(tracks[singer], tracks[player], wanted)
            if found is None and len(wanted) > 1:
                found = music_for(tracks[singer], tracks[player], wanted[-1:])
            if found is not None:
                fits.append(found.fit)
        if not fits:
            continue
        score = (len(fits), float(np.mean(fits)), -player)
        if best is None or score > best[0]:
            best = (score, player)
    return None if best is None else best[1]


def in_rounds(tracks, singers, longest, with_verse):
    turns = {i: sung_turns(tracks[i], longest, with_verse) for i in singers}
    if len(singers) <= SMALL_CAST:
        for own in turns.values():
            own.extend(own[-1:] * (SMALL_CAST_ROUNDS - len(own)))
    rounds = max(map(len, turns.values()), default=0)
    return [
        (singer, turns[singer][number])
        for number in range(rounds)
        for singer in singers
        if number < len(turns[singer])
    ]


def _turn_bars(turn):
    return SOLO_BARS + RELEASE_BARS + sum(bars for _kind, _first, bars in turn)


def whole_song(tracks, backbone, turns, own):
    if not turns or not all(
        is_short_voice(tracks[singer]) for singer, _turn in turns
    ):
        return turns
    answers = itertools.cycle(turns)
    if own:
        every = 1 if len(own) <= MOST_TURNS_EACH_ANSWERED else 2
        made = []
        for number, turn in enumerate(own):
            made.append((backbone, turn))
            if number % every == 0:
                made.append(next(answers))
        rest = max(0, len(turns) - sum(one != backbone for one, _ in made))
        return [*made, *itertools.islice(answers, rest)]
    room = min(len(tracks[backbone].played), MOST_BARS)
    room -= INTRO_BARS + OUTRO_BARS + sum(_turn_bars(t) for _one, t in turns)
    made = list(turns)
    for singer, turn in answers:
        room -= _turn_bars(turn)
        if room < -_turn_bars(turn) / 2:
            return made
        made.append((singer, turn))


def _turn_of_parts(tracks, singer, wanted, players, used, parts):
    last = parts[-1].music if parts else None
    best = _music_turn(tracks, singer, wanted, players, used, last)
    if best is None:
        fits = [
            part
            for part in wanted
            if _music_turn(tracks, singer, [part], players, used, last)
        ]
        for tried in (fits, fits[-1:]):
            best = tried and _music_turn(
                tracks, singer, tried, players, used, last
            )
            wanted = tried
            if best:
                break
    if not best:
        return []
    _score, player, found = best
    starts = found.starts
    made = []
    if parts:
        made.extend(_release_after(parts[-1], tracks))
    solos = (
        (SOLO_BARS, BREAK_BARS)
        if is_short_voice(tracks[singer])
        else (BREAK_BARS,)
    )
    for bars in solos if parts else ():
        lead = starts[0] - bars
        if music_holds(tracks[player], lead, bars):
            made.append(Part("break", bars, player, lead))
            break
    made.extend(
        Part(kind, bars, player, start, singer, first, tune=tune)
        for (kind, first, bars), start, tune in zip(
            wanted, starts, found.tunes, strict=True
        )
    )
    return made


def arrange(tracks):
    from korshmer.audio_processing import mashup_tension

    singers = [
        i
        for i, t in enumerate(tracks)
        if t.has_vocal and any(s.sung for s in t.sections)
    ]
    players = [
        i for i, t in enumerate(tracks) if t.has_music and not t.vocal_only
    ]
    if not singers or not players:
        return []
    longest, with_verse = turn_shape(max(1, len(singers) - 1))
    backbone = backbone_of(tracks, singers, players, longest, with_verse)
    if backbone is None:
        return []
    in_key_of(tracks, backbone)
    others = [i for i in players if i != backbone]
    leads = [i for i in singers if i != backbone]
    leads.sort(key=lambda i: tracks[i].drive)
    longest, with_verse = turn_shape(len(leads))
    turns = in_rounds(tracks, leads, longest, with_verse)
    own = []
    if backbone in singers and not others:
        own = sung_turns(tracks[backbone], *turn_shape(1))
    turns = whole_song(tracks, backbone, turns, own)
    swapped = []
    if backbone in singers and others:
        second = backbone_of(tracks, [backbone], others, longest, with_verse)
        if second is not None:
            swapped = in_rounds(tracks, [backbone], longest, with_verse)
    used = {i: {} for i in players}
    share = MOST_BARS // (len(leads) + 1)
    rooms = (
        (turns, [backbone], MOST_BARS - (share if swapped else 0)),
        (swapped, [second] if swapped else [], MOST_BARS),
    )
    parts, turn_of = [], []
    done = 0
    for wanted_turns, carriers, room in rooms:
        for singer, wanted in wanted_turns:
            made = _turn_of_parts(tracks, singer, wanted, carriers, used, parts)
            bars = sum(part.bars for part in (*parts, *made))
            full = parts and bars > room - INTRO_BARS - OUTRO_BARS
            if full or not made:
                continue
            for part in made:
                heard = used[part.music]
                for bar in range(part.music_bar, part.music_bar + part.bars):
                    heard[bar] = heard.get(bar, 0) + 1
                turn_of.append(done - (part.kind == "release"))
            parts.extend(made)
            done += 1
    if not parts:
        return []
    parts = [
        replace(part, lift=-ARC_LIFT_DB * (1.0 - turn / max(1, done - 1)))
        if done > 1
        else part
        for part, turn in zip(parts, turn_of, strict=True)
    ]
    if done >= HOOK_FROM_TURNS:
        room = MOST_BARS - INTRO_BARS - OUTRO_BARS
        parts = with_hook(parts, turn_of, tracks, room)
    head = parts[0]
    intro = head.music_bar - INTRO_BARS
    if not music_holds(tracks[head.music], intro, INTRO_BARS):
        intro = head.music_bar
    tail = parts[-1]
    outro = tail.music_bar + tail.bars
    if not music_holds(tracks[tail.music], outro, OUTRO_BARS):
        outro = tail.music_bar
    return mashup_tension.flowing(
        [
            Part("intro", INTRO_BARS, head.music, intro, lift=head.lift),
            *parts,
            Part("outro", OUTRO_BARS, tail.music, outro),
        ]
    )


def lufs(audio):
    import pyloudnorm

    if len(audio) < SAMPLE_RATE:
        return QUIET_LUFS
    meter = pyloudnorm.Meter(SAMPLE_RATE)
    value = meter.integrated_loudness(np.asarray(audio, dtype=np.float64))
    return float(value) if np.isfinite(value) else QUIET_LUFS


def _take(audio, first, length):
    out = np.zeros((max(0, length), audio.shape[1]), dtype=np.float32)
    lo, hi = max(0, first), min(len(audio), first + length)
    if hi > lo:
        out[lo - first : hi - first] = audio[lo:hi]
    return out


def breath_after(vocal, at, latest, loud):
    if latest <= at:
        return at
    mono = np.abs(_mono(vocal[at:latest]))
    size = int(VOCAL_REST_S * SAMPLE_RATE)
    if mono.size < size:
        return latest
    quiet = (mono < loud * VOCAL_QUIET_SHARE).astype(np.int32)
    run = np.convolve(quiet, np.ones(size, dtype=np.int32), "valid")
    found = np.flatnonzero(run == size)
    return at + int(found[0]) if found.size else latest


def breath_before(vocal, at, loud):
    if at <= 0:
        return None
    mono = np.abs(_mono(vocal[:at]))
    size = int(VOCAL_REST_S * SAMPLE_RATE)
    if mono.size < size:
        return None
    quiet = (mono < loud * VOCAL_QUIET_SHARE).astype(np.int32)
    run = np.convolve(quiet, np.ones(size, dtype=np.int32), "valid")
    found = np.flatnonzero(run == size)
    return int(found[-1]) + size if found.size else None


def breath_near(vocal, at, back, loud):
    low = max(0, at - back)
    mono = np.abs(_mono(vocal[low:at]))
    size = int(VOCAL_REST_S * SAMPLE_RATE)
    if mono.size < size:
        return None
    quiet = (mono < loud * VOCAL_QUIET_SHARE).astype(np.int32)
    run = np.convolve(quiet, np.ones(size, dtype=np.int32), "valid")
    found = np.flatnonzero(run == size)
    return low + int(found[-1]) if found.size else None


def _ramp(length, rising):
    curve = np.sin(np.linspace(0.0, np.pi / 2, max(1, length))) ** 2
    return (curve if rising else curve[::-1]).astype(np.float32)


def _band(audio, low_hz, high_hz):
    from scipy.signal import butter, sosfiltfilt

    if len(audio) < SAMPLE_RATE // 10:
        return np.zeros_like(audio)
    if low_hz is None:
        sos = butter(
            BAND_ORDER, high_hz, "lowpass", fs=SAMPLE_RATE, output="sos"
        )
    else:
        sos = butter(
            BAND_ORDER,
            (low_hz, high_hz),
            "bandpass",
            fs=SAMPLE_RATE,
            output="sos",
        )
    return sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def _power_ramp(length, rising):
    curve = np.sin(np.linspace(0.0, np.pi / 2, max(1, length)))
    return (curve if rising else curve[::-1]).astype(np.float32)


def _faded(piece, rising):
    length = len(piece)
    low = _band(piece, None, BASS_HZ)
    start, stop = LOW_SWAP
    place = np.clip(
        (np.linspace(0.0, 1.0, length) - start) / (stop - start), 0.0, 1.0
    )
    swap = np.sin(place * np.pi / 2) ** 2
    swap = (swap if rising else swap[::-1]).astype(np.float32)
    rest = piece - low
    out = rest * _power_ramp(length, rising)[:, None] + low * swap[:, None]
    if not rising and length >= SAMPLE_RATE // 10:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(
            BAND_ORDER,
            CROSSFADE_BRIGHT_HZ,
            "highpass",
            fs=SAMPLE_RATE,
            output="sos",
        )
        bright = sosfiltfilt(sos, rest, axis=0).astype(np.float32)
        early = np.clip(
            np.linspace(0.0, 1.0, length) / CROSSFADE_BRIGHT_SHARE, 0.0, 1.0
        )
        gone = (np.cos(early * np.pi / 2) - _power_ramp(length, False)).astype(
            np.float32
        )
        out = out + bright * gone[:, None]
    return out


def part_level_db(piece):
    mono = _mono(piece)
    count = len(mono) // LEVEL_FRAME
    if count == 0:
        return SILENT_DB
    frames = mono[: count * LEVEL_FRAME].reshape(count, LEVEL_FRAME)
    levels = _db(np.mean(frames**2, axis=1))
    loud = float(levels.max())
    if loud <= SILENT_DB / 2:
        return SILENT_DB
    active = levels[levels > loud - PART_ACTIVE_DB]
    return float(_db(np.mean(10.0 ** (active / 10.0))))


def part_gains(levels, kinds):
    known = [level for level in levels if level > SILENT_DB / 2]
    if not known:
        return [0.0] * len(levels)
    middle = float(np.median(known))
    return [
        float(
            np.clip(
                middle + PART_LIFT_DB.get(kind, 0.0) - level,
                -PART_REACH_DB,
                PART_REACH_DB,
            )
        )
        if level > SILENT_DB / 2
        else 0.0
        for level, kind in zip(levels, kinds, strict=True)
    ]


def echoes(source, beat):
    step = max(1, int(ECHO_BEATS * beat))
    last = np.array(source[-step:], dtype=np.float32)
    if len(last) < step:
        return np.zeros((0, 2), dtype=np.float32)
    last *= np.hanning(step).astype(np.float32)[:, None]
    out = np.zeros((step * ECHO_REPEATS, 2), dtype=np.float32)
    for turn in range(1, ECHO_REPEATS + 1):
        out[(turn - 1) * step : turn * step] = last * 10 ** (
            -ECHO_DROP_DB * turn / 20
        )
    return out


def _rms(audio):
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def leads_into_chorus(parts, number):
    return (
        number + 1 < len(parts)
        and parts[number].kind != "chorus"
        and parts[number + 1].kind == "chorus"
    )


def builds_of(parts):
    return [
        number
        for number in range(1, len(parts))
        if leads_into_chorus(parts, number - 1)
    ]


def voice_shift(part, tracks):
    return tracks[part.vocal].shift if part.tune is None else part.tune


def in_key_of(tracks, player):
    steps = tracks[player].shift
    for track in tracks:
        shift = (track.shift - steps) % SEMITONES_PER_OCTAVE
        track.shift = shift - SEMITONES_PER_OCTAVE if shift > 6 else shift


def _hook_of(parts, turn_of, tracks, last_turn):
    from korshmer.audio_processing import mashup_harmony

    def fit(number):
        part = parts[number]
        singer, player = tracks[part.vocal], tracks[part.music]
        found = harmony(
            singer,
            part.vocal_bar,
            player,
            part.music_bar,
            part.bars,
            part.tune,
        )
        return found - mashup_harmony.shift_cost(part.tune or 0)

    sung = [
        number
        for number, part in enumerate(parts)
        if part.kind == "chorus" and turn_of[number] <= last_turn
    ]
    return max(sung, key=lambda n: (fit(n), -n), default=None)


def _release_after(part, tracks):
    after = part.music_bar + part.bars
    if music_holds(tracks[part.music], after, RELEASE_BARS):
        return [Part("release", RELEASE_BARS, part.music, after)]
    return []


def with_hook(parts, turn_of, tracks, room):
    turns = max(turn_of) + 1
    half = turns // 2 if turns >= MIDDLE_HOOK_FROM_TURNS else None
    chosen = _hook_of(
        parts, turn_of, tracks, turns if half is None else half - 1
    )
    if chosen is None:
        return parts
    hook = replace(parts[chosen], lift=0.0)
    calm = replace(hook, kind="bridge", bars=min(BRIDGE_BARS, hook.bars))
    ending = [*_release_after(parts[-1], tracks), calm, hook]
    if sum(part.bars for part in (*parts, *ending)) > room:
        return parts
    made = [*parts, *ending]
    if half is None:
        return made
    sung_last = {
        turn: (part.vocal, part.vocal_bar)
        for turn, part in zip(turn_of, parts, strict=True)
        if part.vocal is not None
    }
    if sung_last.get(half - 1) == (hook.vocal, hook.vocal_bar):
        half += 1
    at = turn_of.index(half)
    before = parts[at - 1]
    middle = [
        *([] if before.kind == "release" else _release_after(before, tracks)),
        replace(hook, lift=parts[at].lift),
    ]
    if parts[at].kind != "release":
        middle += _release_after(hook, tracks)
    if sum(part.bars for part in (*made, *middle)) > room:
        return made
    return [*made[:at], *middle, *made[at:]]


def scratches_of(parts):
    return [
        number
        for number, part in enumerate(parts)
        if number and parts[number - 1].music != part.music
    ]


def _follows(before, part, kind):
    if before is None:
        return False
    if kind == "music":
        return (
            before.music == part.music
            and before.music_bar + before.bars == part.music_bar
        )
    return (
        before.vocal is not None
        and before.vocal == part.vocal
        and before.vocal_bar + before.bars == part.vocal_bar
    )


def _music_bed(parts, stems, bar, beat, total, made=None):
    from korshmer.audio_processing import mashup_breaks

    made = made or mashup_breaks.counts()
    out = np.zeros((total, 2), dtype=np.float32)
    fade = int(CROSSFADE_BEATS * beat)
    scratch = int(SCRATCH_BEATS * beat)
    at = 0
    pieces, levels, cues = [], [], []
    for number, part in enumerate(parts):
        length = part.bars * bar
        before = parts[number - 1] if number else None
        after = parts[number + 1] if number + 1 < len(parts) else None
        lo = (
            fade
            if before is not None and not _follows(before, part, "music")
            else 0
        )
        hi = (
            fade
            if after is not None and not _follows(part, after, "music")
            else 0
        )
        piece = stems.get(part.music, 2, part.music_bar, lo, lo + length + hi)
        leak = stems.leak(part.music)
        if leak > LEAK_FREE:
            own = stems.get(
                part.music, 0, part.music_bar, lo, len(piece), counted=False
            )
            piece = voice_ducked(
                piece,
                own,
                LEAK_DUCK_DB * leak,
                0.0,
                stems.vocal_peak(part.music),
            )
        piece = mashup_breaks.mended_music(piece, lo, bar, beat, made)
        levels.append(part_level_db(piece[lo : lo + length]))
        changes = lo and before.music != part.music
        cue = piece[: lo + scratch].copy() if changes else None
        cues.append(cue)
        pieces.append((at - lo, lo, hi, piece))
        at += length
    for _start, lo, hi, piece in pieces:
        if lo:
            piece[: 2 * lo] = _faded(piece[: 2 * lo], True)
        if hi:
            piece[-2 * hi :] = _faded(piece[-2 * hi :], False)
    pieces = [(start, piece) for start, _lo, _hi, piece in pieces]
    gains = part_gains(levels, [part.kind for part in parts])
    gains = [gain + part.lift for gain, part in zip(gains, parts, strict=True)]
    for (start, piece), gain in zip(pieces, gains, strict=True):
        first, last = max(0, start), min(total, start + len(piece))
        out[first:last] += piece[first - start : last - start] * 10 ** (
            gain / 20
        )
    turn = 0
    for (start, _piece), cue in zip(pieces, cues, strict=True):
        if cue is None:
            continue
        at = start + len(cue) - scratch
        out[at - scratch : at] += scratch_cue(
            cue, scratch, _rms(out[at - scratch : at]), turn
        )
        turn += 1
    return out


def scratch_cue(record, length, level, turn=0):
    from korshmer.audio_processing import clip_versions

    start = len(record) - length
    if length < 64 or start < length:
        return np.zeros((max(0, length), 2), dtype=np.float32)
    fill = SCRATCH_FILLS[turn % len(SCRATCH_FILLS)]
    heard = clip_versions.scratch_piece(
        record,
        start,
        length,
        SAMPLE_RATE,
        fill,
        strokes=clip_versions.strokes_in(length, length / SCRATCH_BEATS),
    )
    edge = min(length // 2, int(BUILD_EDGE_S * SAMPLE_RATE))
    heard[:edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
    heard[-edge:] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)[:, None]
    wanted = level * 10 ** (-SCRATCH_UNDER_MUSIC_DB / 20)
    return (heard * (wanted / (_rms(heard) + 1e-9))).astype(np.float32)


def _vocal_line(parts, stems, bar, beat, total, made=None):
    from korshmer.audio_processing import mashup_breaks, mashup_grid

    made = made or mashup_breaks.counts()
    out = np.zeros((total, 2), dtype=np.float32)
    edge = int(VOCAL_FADE_S * SAMPLE_RATE)
    pickup = int(VOCAL_PICKUP_BEATS * beat)
    tail = int(VOCAL_TAIL_BEATS * beat)
    overlap = int(VOCAL_OVERLAP_BEATS * beat)
    at = 0
    sung_until = 0
    pieces, levels = [], []
    for number, part in enumerate(parts):
        length = part.bars * bar
        if part.vocal is None:
            at += length
            continue
        before = parts[number - 1] if number else None
        after = parts[number + 1] if number + 1 < len(parts) else None
        joined = _follows(before, part, "vocal")
        early = 0 if joined or sung_until > at - pickup else pickup
        room = 0
        if not _follows(part, after, "vocal"):
            room = (
                overlap
                if after is not None and after.vocal is not None
                else tail
            )
        piece = stems.get(
            part.vocal,
            0,
            part.vocal_bar,
            early,
            early + length + room,
            player=part.music,
            shift=voice_shift(part, stems.tracks),
        )
        own_music = stems.tracks[part.vocal].has_music
        if not own_music:
            piece = mashup_grid.seated(
                piece, beat, mashup_grid.everywhere(stems.slots(part.music))
            )
        peak = stems.vocal_peak(part.vocal)
        end = breath_after(piece, early + length, len(piece), peak)
        cut_short = bool(room) and end >= len(piece)
        if cut_short and room > overlap:
            rest = breath_near(
                piece, early + length, int(VOCAL_BACK_BEATS * beat), peak
            )
            cut_short = rest is None
            end = early + length + min(room, int(beat)) if cut_short else rest
        piece = piece[:end]
        if not joined:
            rest = breath_before(piece, early, stems.vocal_peak(part.vocal))
            if rest is not None:
                piece[: max(0, rest - edge)] = 0.0
                lo = max(0, rest - edge)
                piece[lo:rest] *= np.linspace(
                    0, 1, rest - lo, dtype=np.float32
                )[:, None]
            else:
                entry = min(len(piece), int(VOCAL_ENTRY_BEATS * beat))
                first = max(0, early - entry) if early else 0
                piece[:first] = 0.0
                piece[first : first + entry] *= _ramp(
                    len(piece[first : first + entry]), True
                )[:, None]
        piece = mashup_breaks.clean_stops(piece, beat, made)
        hands_over = (
            after is not None
            and after.vocal is not None
            and after.vocal != part.vocal
        )
        tail_echo = (
            echoes(piece, beat) if hands_over or cut_short else piece[:0]
        )
        out_edge = min(len(piece), int(beat)) if cut_short else edge
        piece[-out_edge:] *= _ramp(out_edge, False)[:, None]
        place = at - early
        if len(tail_echo):
            piece = np.concatenate([piece, tail_echo])
        levels.append(part_level_db(piece[early : early + length]))
        pieces.append((place, piece))
        sung_until = place + len(piece) - len(tail_echo)
        at += length
    gains = part_gains(levels, ["chorus"] * len(levels))
    for (place, piece), gain in zip(pieces, gains, strict=True):
        first, last = max(0, place), min(total, place + len(piece))
        out[first:last] += piece[first - place : last - place] * 10 ** (
            gain / 20
        )
    return out


def render(parts, stems):
    from korshmer.audio_processing import (
        dynamic_eq,
        mashup_band,
        mashup_breaks,
        mashup_flow,
        mashup_tension,
        mashup_voice,
    )

    beat = stems.beat
    bar = int(round(beat * stems.bar_beats))
    total = sum(p.bars for p in parts) * bar
    made = mashup_breaks.counts()
    music = _music_bed(parts, stems, bar, beat, total, made)
    vocal = _vocal_line(parts, stems, bar, beat, total, made)
    backing = mashup_band.fill(parts, stems, music, vocal, bar)
    backing = replace(
        backing,
        scratches=backing.scratches + made["scratch"],
        glitches=backing.glitches + made["glitch"],
    )
    music = dynamic_eq.held_in_range(
        backing.audio, SAMPLE_RATE, dynamic_eq.MUSIC_SHAPE_DB
    )
    vocal = mashup_voice.held(vocal)
    course = mashup_tension.plan_of(parts, clashing_parts(parts, stems.tracks))
    music = mashup_flow.carried(ducked(music, vocal), course, bar)
    music = mashup_tension.shaped(music, course, bar)
    music = mashup_voice.under_voice(music, vocal)
    sung = mashup_voice.balanced(vocal, music)
    music = mashup_flow.filled(music, sung)
    steady = mashup_flow.ride(music + sung, course, bar)[:, None]
    music, vocal = music * steady, sung * steady
    turns = mashup_tension.soft_turns(music, course, bar)
    turns += mashup_flow.voice_turns(vocal, parts, bar, beat)
    turns = voice_ducked(turns, vocal, TURN_DUCK_DB, TURN_DUCK_DB)
    music = mashup_tension.with_builds(music, course, bar, beat)
    vocal = mashup_voice.balanced(vocal, music)
    music = music + turns
    out = music + vocal
    opening = min(bar, total)
    out[:opening] *= _ramp(opening, True)[:, None]
    closing = min(parts[-1].bars * bar, total)
    out[total - closing :] *= _ramp(closing, False)[:, None]
    out = mashup_voice.with_headroom(out, LIMIT_DB)
    return limited(out), music, vocal, backing


def ducked(music, vocal):
    return voice_ducked(music, vocal, VOICE_DUCK_DB, DUCK_DB)


def voice_ducked(music, vocal, voice_db, broad_db, loud=None):
    from korshmer.audio_processing.voice_room import make_room

    return make_room(music, vocal, SAMPLE_RATE, voice_db, broad_db, loud)


def limited(audio):
    from pedalboard import Limiter

    if not np.any(audio):
        return audio
    out = Limiter(threshold_db=LIMIT_DB, release_ms=LIMIT_RELEASE_MS)(
        np.ascontiguousarray(audio.T), SAMPLE_RATE
    ).T
    ceiling = 10 ** (LIMIT_DB / 20)
    top = float(np.max(np.abs(out), initial=0.0))
    if top > ceiling:
        out = out * (ceiling / top)
    return np.ascontiguousarray(out, dtype=np.float32)


def off_beat_ms(music, target_bpm):
    mono = _mono(music)
    if len(mono) < SAMPLE_RATE * 4:
        return 0.0
    strength = spectra.onset_strength(
        y=mono, sr=SAMPLE_RATE, hop_length=FINE_HOP, n_fft=FINE_FFT
    )
    beat = 60.0 / target_bpm * SAMPLE_RATE / FINE_HOP
    reach = int(FINE_REACH_S * SAMPLE_RATE / FINE_HOP)
    floor = 2 * float(np.median(strength))
    off = []
    for k in range(int(strength.size / beat)):
        at = int(round(k * beat))
        lo, hi = max(0, at - reach), min(strength.size, at + reach + 1)
        if hi - lo < 2:
            continue
        peak = lo + int(np.argmax(strength[lo:hi]))
        if strength[peak] > floor:
            off.append(abs(peak - k * beat) * FINE_HOP / SAMPLE_RATE)
    return float(np.median(off) * 1000) if off else 0.0


def alone_bars(music, vocal, bar):
    count = 0
    sung = 0
    for b in range(len(music) // bar):
        v = _power_db(vocal[b * bar : (b + 1) * bar])
        if v <= SUNG_BAR_DB:
            continue
        sung += 1
        if _power_db(music[b * bar : (b + 1) * bar]) < v - ALONE_UNDER_DB:
            count += 1
    return count, sung


def at_home(parts, tracks):
    from korshmer.audio_processing import mashup_tension

    sung = [n for n, part in enumerate(parts) if part.vocal is not None]
    beside = {
        number: {*sung[max(0, at - 1) : at], *sung[at + 1 : at + 2]}
        for at, number in enumerate(sung)
    }
    stages = mashup_tension.stages(parts)
    clashing = sorted(
        clashing_parts(parts, tracks),
        key=lambda number: (stages[number] != mashup_tension.PEAK, number),
    )
    out = list(parts)
    home = set()
    for number in clashing:
        if len(home) >= len(sung) // HOME_ONE_IN or home & beside[number]:
            continue
        part = parts[number]
        singer = tracks[part.vocal]
        if (
            singer.has_music
            and not singer.vocal_only
            and abs(singer.shift) <= MOST_HOME_SHIFT
            and music_holds(singer, part.vocal_bar, part.bars)
        ):
            home.add(number)
            out[number] = replace(
                part,
                music=part.vocal,
                music_bar=part.vocal_bar,
                tune=singer.shift,
            )
    return out


def clashing_parts(parts, tracks):
    from korshmer.audio_processing import mashup_harmony

    return {
        number
        for number, part in enumerate(parts)
        if part.vocal is not None
        and part.tune is not None
        and part.music != part.vocal
        and _voice_fit(part, tracks) < mashup_harmony.CLASH_FIT
    }


def _voice_fit(part, tracks):
    from korshmer.audio_processing import mashup_harmony

    player = tracks[part.music]
    return mashup_harmony.fit(
        tracks[part.vocal],
        part.vocal_bar,
        player,
        part.music_bar,
        part.bars,
        part.tune - player.shift,
    )


def voice_fits(parts, tracks):
    return [
        {
            "voice": tracks[p.vocal].name,
            "shift": p.tune,
            "fit": round(_voice_fit(p, tracks), 2),
        }
        for p in parts
        if p.vocal is not None and p.tune is not None
    ]


def report_of(
    parts, tracks, out, music, vocal, target_bpm, bar_beats, left_out
):
    bar = int(round(60.0 / target_bpm * SAMPLE_RATE * bar_beats))
    alone, sung = alone_bars(music, vocal, bar)
    used = sorted(
        {p.music for p in parts}
        | {p.vocal for p in parts if p.vocal is not None}
    )
    return {
        "bpm": round(target_bpm, 2),
        "parts": [
            {
                "kind": p.kind,
                "bars": p.bars,
                "music": tracks[p.music].name,
                "vocal": None if p.vocal is None else tracks[p.vocal].name,
            }
            for p in parts
        ],
        "backbone": tracks[parts[0].music].name if parts else None,
        "songs_used": [tracks[i].name for i in used],
        "left_out": list(left_out),
        "not_heard": [t.name for i, t in enumerate(tracks) if i not in used],
        "glitches": len(builds_of(parts)),
        "scratches": len(scratches_of(parts)),
        "vocal_only": [t.name for t in tracks if t.vocal_only],
        "vocal_alone_bars": alone,
        "sung_bars": sung,
        "off_beat_ms": round(off_beat_ms(music, target_bpm), 1),
        "pitch_shifts": {tracks[i].name: tracks[i].shift for i in used},
        "voice_fits": voice_fits(parts, tracks),
        "tempo_changes": {
            tracks[i].name: round(target_bpm / tracks[i].bpm, 3) for i in used
        },
        "peak": round(float(np.max(np.abs(out), initial=0.0)), 3),
        "seconds": round(len(out) / SAMPLE_RATE, 1),
    }


def song_of(path):
    from korshmer.audio_processing.stem_session import (
        detect_session_key,
        detect_session_tempo,
    )

    root, scale = detect_session_key(path)
    return Song(float(detect_session_tempo(path)), root, scale)


def _usable_stems(parts):
    return (
        isinstance(parts, dict)
        and bool(parts)
        and all(
            isinstance(found, str) and os.path.exists(found)
            for found in parts.values()
        )
    )


def cached_stems(path, separate, folder=None):
    from korshmer.audio_processing import clip_polish

    folder = folder or os.path.join(str(clip_polish.DATA_DIR), STEMS_FOLDER)
    os.makedirs(folder, exist_ok=True)
    marker = os.path.splitext(
        clip_polish.fixed_clip_path(path, "stems", folder)
    )[0]
    marker += ".json"
    try:
        with open(marker, encoding="utf-8") as handle:
            parts = json.load(handle)
        if _usable_stems(parts):
            return parts
    except (OSError, ValueError):
        pass
    parts = dict(separate(path, folder))
    with open(marker, "w", encoding="utf-8") as handle:
        json.dump(parts, handle)
    return parts


def plan(takes, bar_beats=BAR_BEATS, step=None):
    from korshmer.audio_processing import mashup_voice

    step = step or (lambda done, total: None)
    tracks = []
    for number, take in enumerate(takes):
        step(number, len(takes) * 2)
        tracks.append(listen(load_track(take)))
    songs = [t for t in tracks if t.has_music and len(t.beats) >= bar_beats * 4]
    if not songs:
        heard = any(t.has_music for t in tracks)
        return None, [], (), "short" if heard else "music"
    target_bpm, reaches = common_tempo([t.bpm for t in songs])
    target_bpm = float(max(1, round(target_bpm)))
    reached = {
        id(song): reach for song, reach in zip(songs, reaches, strict=True)
    }
    chosen, left = [], []
    for track in tracks:
        found = track
        if id(track) in reached:
            reach = reached[id(track)]
        elif track.has_music or len(track.beats) < bar_beats * 4:
            reach, found = "vocal", placed_voice(track, target_bpm, bar_beats)
        else:
            reach = tempo_reach(tempo_ratio(track.bpm, target_bpm))
            if reach is None:
                reach = "vocal"
                found = placed_voice(track, target_bpm, bar_beats)
        if reach is None or found is None:
            left.append(track.name)
            continue
        found.vocal_only = reach == "vocal"
        chosen.append(found)
    left_out = tuple(left)
    if len(chosen) < 2:
        return None, [], left_out, "tempo"
    key = common_key([t.song for t in chosen])
    for track in chosen:
        track.shift = key_shift(track.song, key)
        analyse(track, target_bpm, bar_beats)
        mashup_voice.rests_to_music(track)
    return target_bpm, chosen, left_out, None


def build_mashup(takes, bar_beats=BAR_BEATS, folder=None, step=None):
    from korshmer.audio_processing import clip_polish, smart_mastering

    step = step or (lambda done, total: None)
    target_bpm, chosen, left_out, why = plan(takes, bar_beats, step)
    if why is not None:
        return MashupResult(None, left_out=left_out, why=why)
    parts = at_home(arrange(chosen), chosen)
    if not parts:
        why = "vocal" if not any(t.has_vocal for t in chosen) else "music"
        return MashupResult(None, left_out=left_out, why=why)
    pieces = len(parts) + sum(p.vocal is not None for p in parts)
    stems = Stems(
        chosen,
        target_bpm,
        bar_beats,
        lambda done: step(pieces + done, 2 * pieces),
    )
    out, music, vocal, backing = render(parts, stems)
    report = report_of(
        parts, chosen, out, music, vocal, target_bpm, bar_beats, left_out
    )
    paths = [p for t in takes for p in (t.vocal, t.music) if p]
    mark = hashlib.sha1(
        "|".join(os.path.abspath(p) for p in paths).encode()
    ).hexdigest()[:6]
    target_path = clip_polish.fixed_clip_path(paths[0], f"{TAG}{mark}", folder)
    clip_polish._write(target_path, out, SAMPLE_RATE)
    smart_mastering.mark_finished(target_path)
    report["added"] = backing.report()
    if backing.notes is not None:
        backing.notes.write(os.path.splitext(target_path)[0] + ".mid")
    report_path = os.path.splitext(target_path)[0] + ".json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    singers = tuple(
        dict.fromkeys(
            chosen[p.vocal].name for p in parts if p.vocal is not None
        )
    )
    players = tuple(dict.fromkeys(chosen[p.music].name for p in parts))
    return MashupResult(
        target_path,
        singers,
        players,
        left_out,
        len(parts),
        report=report,
        unheard=tuple(report["not_heard"]),
    )


def _listed(names):
    quoted = [f"'{name}'" for name in names]
    if len(quoted) < 2:
        return "".join(quoted)
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def speed_notes(changes):
    notes = []
    for name, ratio in changes.items():
        if abs(ratio - 1.0) < SPEED_TOLD:
            continue
        way = "faster" if ratio > 1.0 else "slower"
        notes.append(f"'{name}' plays {abs(ratio - 1.0):.0%} {way}")
    return notes


def summary(result):
    said = [
        f"vocals of {_listed(result.singers)} sing their verse and chorus "
        f"over the music of {_listed(result.players)} in {result.parts} parts"
    ]
    said.extend(speed_notes(result.report.get("tempo_changes", {})))
    added = result.report.get("added", {})
    if added.get("bars"):
        layers = added["layers"]
        played = " and ".join(
            filter(None, (", ".join(layers[:-1]), layers[-1]))
        )
        said.append(f"{played} added in {added['bars']} weak bars")
    if result.left_out:
        said.append(f"{_listed(result.left_out)} left out, too far in tempo")
    if result.unheard:
        said.append(
            f"{_listed(result.unheard)} not heard, no part fits the others"
        )
    return ", ".join(said)
