import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import librosa
import numpy as np

from korshmer.constants import NOTE_NAMES

SAMPLE_RATE = 44100
STEM_QUALITY = "best"
TAG = "mashup"
STEMS_FOLDER = "mashup_stems"
BAR_BEATS = 4
SEMITONES_PER_OCTAVE = 12
RELATIVE_MAJOR_STEPS = 3
TEMPO_FOLDS = (0.5, 1.0, 2.0)
MOST_STRETCH = 0.15
MOST_VOCAL_STRETCH = 0.3
CHUNK_BEATS = 8
VOCAL_CHUNK_BEATS = 16
JOIN_FADE_S = 0.01
JOIN_EARLY_S = 0.015
JOIN_MARGIN_S = 0.1
COMFORT_BPM = (90.0, 160.0)
ONSET_HOP = 512
BEAT_TIGHTNESS = 300
BEAT_SPREAD_LIMIT = 0.08
BAD_BEAT_SHARE = 0.2
SHORTEST_SONG_S = 8.0
BLOCK_BARS = 4
SHORTEST_PART_BARS = 8
LONGEST_PART_BARS = 16
INTRO_BARS = 8
OUTRO_BARS = 8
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
CHORD_WEIGHT = 2.0
FINE_HOP = 128
FINE_FFT = 1024
FINE_REACH_S = 0.05
CROSSFADE_BEATS = 1
VOCAL_FADE_S = 0.03
VOCAL_TAIL_BEATS = 4
VOCAL_OVERLAP_BEATS = 1
VOCAL_PICKUP_BEATS = 1
VOCAL_REST_S = 0.15
VOCAL_QUIET_SHARE = 0.03
MUSIC_LUFS = -16.0
VOCAL_UNDER_MUSIC_LU = 1.0
DUCK_DB = 2.0
DUCK_SMOOTH_S = 0.12
LIMIT_DB = -1.0
LIMIT_RELEASE_MS = 100.0
QUIET_LUFS = -70.0
SUNG_BAR_DB = -50.0
ALONE_UNDER_DB = 20.0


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


@dataclass(frozen=True)
class Part:
    kind: str
    bars: int
    music: int
    music_bar: int
    vocal: int | None = None
    vocal_bar: int = 0


@dataclass(frozen=True)
class MashupResult:
    path: str | None
    singers: tuple = ()
    players: tuple = ()
    left_out: tuple = ()
    parts: int = 0
    why: str | None = None
    report: dict = field(default_factory=dict)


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


def common_tempo(tempos):
    def reach(ratio):
        far = abs(math.log(ratio))
        if far <= math.log(1 + MOST_STRETCH):
            return "full"
        if far <= math.log(1 + MOST_VOCAL_STRETCH):
            return "vocal"
        return None

    def outside(bpm):
        low, high = COMFORT_BPM
        return max(0.0, math.log(low / bpm), math.log(bpm / high))

    best = None
    anchors = [bpm * fold for bpm in tempos for fold in TEMPO_FOLDS]
    for anchor in anchors:
        ratios = [tempo_ratio(bpm, anchor) for bpm in tempos]
        reaches = [reach(r) for r in ratios]
        cost = sum(
            abs(math.log(r))
            for r, k in zip(ratios, reaches, strict=True)
            if k is not None
        )
        score = (
            -reaches.count("full"),
            -reaches.count("vocal"),
            round(cost, 6),
            outside(anchor),
        )
        if best is None or score < best[0]:
            best = (score, anchor, reaches)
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
    return librosa.onset.onset_strength(
        y=mono, sr=SAMPLE_RATE, hop_length=ONSET_HOP, aggregate=np.median
    )


def find_beats(audio, hint_bpm):
    mono = _mono(audio)
    if len(mono) < SAMPLE_RATE * SHORTEST_SONG_S:
        return np.zeros(0)
    strength = _onsets(mono)
    start = hint_bpm if 60.0 <= hint_bpm <= 200.0 else 120.0
    _tempo, frames = librosa.beat.beat_track(
        onset_envelope=strength,
        sr=SAMPLE_RATE,
        hop_length=ONSET_HOP,
        start_bpm=start,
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
        return first + step * np.arange(count)
    return refined(times, mono)


def refined(times, mono):
    strength = librosa.onset.onset_strength(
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


def folded(beats, fold):
    if fold == 2.0:
        index = np.arange(0, len(beats) - 0.5, 0.5)
        return np.interp(index, np.arange(len(beats)), beats)
    if fold == 0.5:
        return beats[::2]
    return beats


def _low_onsets(mono):
    spec = np.abs(librosa.stft(mono, n_fft=2048, hop_length=ONSET_HOP))
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=2048)
    low = spec[freqs < BASS_HZ]
    rise = np.maximum(0.0, np.diff(low, axis=1, prepend=low[:, :1]))
    return rise.sum(axis=0)


def find_downbeat(audio, beats, bar_beats=BAR_BEATS):
    if len(beats) < bar_beats * 2:
        return 0
    mono = _mono(audio)
    chroma = librosa.feature.chroma_stft(
        y=mono, sr=SAMPLE_RATE, hop_length=ONSET_HOP
    )
    frames = librosa.time_to_frames(beats, sr=SAMPLE_RATE, hop_length=ONSET_HOP)
    frames = np.clip(frames, 0, chroma.shape[1] - 1)
    synced = librosa.util.sync(chroma, frames, aggregate=np.median)
    synced = synced / (np.linalg.norm(synced, axis=0, keepdims=True) + 1e-9)
    change = np.r_[0.0, 1.0 - np.sum(synced[:, 1:] * synced[:, :-1], axis=0)]
    change = change[1 : len(beats)] if len(change) > len(beats) else change
    low = _low_onsets(mono)
    near = np.array(
        [
            float(low[max(0, f - NEAR_FRAMES) : f + NEAR_FRAMES + 1].max())
            for f in np.clip(frames, 0, len(low) - 1)
        ]
    )
    size = min(len(change), len(near))
    marks = change[:size] / (change[:size].mean() + 1e-9) * CHORD_WEIGHT
    marks = marks + near[:size] / (near[:size].mean() + 1e-9)
    score = [float(np.mean(marks[p::bar_beats])) for p in range(bar_beats)]
    return int(np.argmax(score))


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


def listen(track):
    track.beats = find_beats(_grid_audio(track), track.song.bpm)
    if len(track.beats) >= 2:
        track.bpm = 60.0 / float(np.median(np.diff(track.beats)))
    return track


def analyse(track, target_bpm, bar_beats=BAR_BEATS):
    track.beats = folded(track.beats, tempo_fold(track.bpm, target_bpm))
    track.bpm = 60.0 / float(np.median(np.diff(track.beats)))
    grid = _grid_audio(track)
    track.downbeat = find_downbeat(grid, track.beats, bar_beats)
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
    track.sections = find_sections(track.sung, track.played, track.tones)
    return track


def beat_times(track, first, last):
    beats = track.beats
    step = float(np.median(np.diff(beats)))
    index = np.arange(first, last + 1)
    inside = np.clip(index, 0, len(beats) - 1)
    return beats[inside] + (index - inside) * step


def _stretched(audio, ratio, shift):
    from pedalboard import time_stretch

    out = time_stretch(
        np.ascontiguousarray(audio.T),
        float(SAMPLE_RATE),
        stretch_factor=ratio,
        pitch_shift_in_semitones=float(shift),
        high_quality=True,
    ).T
    return np.ascontiguousarray(out, dtype=np.float32)


def warp_beats(audio, times, target_bpm, shift, chunk=CHUNK_BEATS):
    beat = 60.0 / target_bpm * SAMPLE_RATE
    count = len(times) - 1
    total = int(round(count * beat))
    out = np.zeros((total, audio.shape[1]), dtype=np.float32)
    fade = int(JOIN_FADE_S * SAMPLE_RATE)
    marks = np.round(times * SAMPLE_RATE).astype(np.int64)
    gaps = np.diff(times) * SAMPLE_RATE / beat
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
        stretched = _stretched(piece, ratio, shift)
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
    def __init__(self, tracks, target_bpm, bar_beats=BAR_BEATS, step=None):
        self.step = step or (lambda done: None)
        self.done = 0
        self.tracks = tracks
        self.bpm = target_bpm
        self.bar_beats = bar_beats
        self.beat = 60.0 / target_bpm * SAMPLE_RATE
        self.gains = {}
        self.loud = {}

    def gain(self, index, columns):
        key = (index, columns)
        if key not in self.gains:
            audio = self.tracks[index].audio[:, columns : columns + 2]
            level = lufs(audio)
            wanted = MUSIC_LUFS - (VOCAL_UNDER_MUSIC_LU if columns == 0 else 0)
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

    def get(self, index, columns, bar, before, length):
        track = self.tracks[index]
        at = track.downbeat + bar * self.bar_beats
        first = at - int(math.ceil(before / self.beat)) - 1
        last = at + int(math.ceil((length - before) / self.beat)) + 1
        times = beat_times(track, first, last)
        audio = track.audio[:, columns : columns + 2]
        chunk = VOCAL_CHUNK_BEATS if columns == 0 else CHUNK_BEATS
        out = warp_beats(audio, times, self.bpm, track.shift, chunk)
        self.done += 1
        self.step(self.done)
        start = int(round((at - first) * self.beat)) - before
        return _take(out, start, length) * self.gain(index, columns)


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


def harmony(singer, sung_bar, player, played_bar, bars):
    a = singer.tones[sung_bar : sung_bar + bars]
    b = player.tones[played_bar : played_bar + bars]
    n = min(len(a), len(b))
    if n == 0:
        return -1.0
    a = np.roll(a[:n], singer.shift, axis=1)
    b = np.roll(b[:n], player.shift, axis=1)
    return float(np.mean([_cos(x, y) for x, y in zip(a, b, strict=False)]))


def pick_music(singer, sung_bar, player, bars, kinds):
    choices = [
        first
        for section in player.sections
        if section.kind in kinds
        for first in range(
            section.first, section.first + section.bars, BLOCK_BARS
        )
        if music_holds(player, first, bars)
    ]
    if not choices:
        choices = [
            first
            for first in range(0, len(player.played) - bars + 1, BLOCK_BARS)
            if music_holds(player, first, bars)
        ]
    if not choices:
        return None
    return max(
        choices,
        key=lambda f: (harmony(singer, sung_bar, player, f, bars), -f),
    )


def sung_parts(track):
    sections = [s for s in track.sections if s.sung]
    if not sections:
        return []
    choruses = [s for s in sections if s.kind == "chorus"]
    chorus = choruses[0] if choruses else sections[-1]
    verses = [
        s for s in sections if s.kind == "verse" and s.first < chorus.first
    ]
    parts = []
    if verses:
        verse = verses[-1]
        bars = min(verse.bars, LONGEST_PART_BARS)
        parts.append(("verse", verse.first + verse.bars - bars, bars))
    parts.append(("chorus", chorus.first, min(chorus.bars, LONGEST_PART_BARS)))
    return parts


def arrange(tracks):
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
    uses = dict.fromkeys(players, 0)
    parts = []
    for singer in singers:
        for kind, first, bars in sung_parts(tracks[singer]):
            kinds = MUSIC_FOR[kind]
            last = parts[-1].music if parts else None
            options = [p for p in players if p not in (singer, last)]
            options = options or [p for p in players if p != singer]
            best = None
            for player in options:
                start = pick_music(
                    tracks[singer], first, tracks[player], bars, kinds
                )
                if start is None:
                    continue
                fit = harmony(
                    tracks[singer], first, tracks[player], start, bars
                )
                score = (-uses[player], fit)
                if best is None or score > best[0]:
                    best = (score, player, start)
            if best is not None:
                _score, player, start = best
                uses[player] += 1
                parts.append(Part(kind, bars, player, start, singer, first))
    if not parts:
        return []
    head = parts[0]
    intro = head.music_bar - INTRO_BARS
    if not music_holds(tracks[head.music], intro, INTRO_BARS):
        intro = head.music_bar
    tail = parts[-1]
    outro = tail.music_bar + tail.bars
    if not music_holds(tracks[tail.music], outro, OUTRO_BARS):
        outro = tail.music_bar
    return [
        Part("intro", INTRO_BARS, head.music, intro),
        *parts,
        Part("outro", OUTRO_BARS, tail.music, outro),
    ]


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


def _ramp(length, rising):
    curve = np.sin(np.linspace(0.0, np.pi / 2, max(1, length))) ** 2
    return (curve if rising else curve[::-1]).astype(np.float32)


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


def _music_bed(parts, stems, bar, beat, total):
    out = np.zeros((total, 2), dtype=np.float32)
    fade = int(CROSSFADE_BEATS * beat)
    at = 0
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
        if lo:
            piece[: 2 * lo] *= _ramp(2 * lo, True)[:, None]
        if hi:
            piece[-2 * hi :] *= _ramp(2 * hi, False)[:, None]
        start = at - lo
        first, last = max(0, start), min(total, start + len(piece))
        out[first:last] += piece[first - start : last - start]
        at += length
    return out


def _vocal_line(parts, stems, bar, beat, total):
    out = np.zeros((total, 2), dtype=np.float32)
    edge = int(VOCAL_FADE_S * SAMPLE_RATE)
    pickup = int(VOCAL_PICKUP_BEATS * beat)
    tail = int(VOCAL_TAIL_BEATS * beat)
    overlap = int(VOCAL_OVERLAP_BEATS * beat)
    at = 0
    sung_until = 0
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
            part.vocal, 0, part.vocal_bar, early, early + length + room
        )
        end = breath_after(
            piece, early + length, len(piece), stems.vocal_peak(part.vocal)
        )
        piece = piece[:end]
        if not joined:
            piece[:edge] *= np.linspace(0, 1, edge, dtype=np.float32)[:, None]
        piece[-edge:] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None]
        place = at - early
        first, last = max(0, place), min(total, place + len(piece))
        out[first:last] += piece[first - place : last - place]
        sung_until = place + len(piece)
        at += length
    return out


def render(parts, stems):
    beat = stems.beat
    bar = int(round(beat * stems.bar_beats))
    total = sum(p.bars for p in parts) * bar
    music = _music_bed(parts, stems, bar, beat, total)
    vocal = _vocal_line(parts, stems, bar, beat, total)
    music = ducked(music, vocal)
    out = music + vocal
    opening = min(bar, total)
    out[:opening] *= _ramp(opening, True)[:, None]
    closing = min(parts[-1].bars * bar, total)
    out[total - closing :] *= np.linspace(1, 0, closing, dtype=np.float32)[
        :, None
    ]
    return limited(out), music, vocal


def ducked(music, vocal):
    from scipy.ndimage import uniform_filter1d

    size = max(1, int(DUCK_SMOOTH_S * SAMPLE_RATE))
    level = uniform_filter1d(np.abs(_mono(vocal)), size)
    if not np.any(level > 0):
        return music
    loud = float(np.percentile(level[level > 0], 95))
    presence = np.clip(level / max(loud, 1e-9), 0.0, 1.0)
    gain = 10 ** (-DUCK_DB * presence / 20)
    return (music * gain[:, None]).astype(np.float32)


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
    strength = librosa.onset.onset_strength(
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
        "songs_used": [tracks[i].name for i in used],
        "left_out": list(left_out),
        "vocal_only": [t.name for t in tracks if t.vocal_only],
        "vocal_alone_bars": alone,
        "sung_bars": sung,
        "off_beat_ms": round(off_beat_ms(music, target_bpm), 1),
        "pitch_shifts": {tracks[i].name: tracks[i].shift for i in used},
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
        if all(os.path.exists(found) for found in parts.values()):
            return parts
    except (OSError, ValueError):
        pass
    parts = dict(separate(path, folder))
    with open(marker, "w", encoding="utf-8") as handle:
        json.dump(parts, handle)
    return parts


def plan(takes, bar_beats=BAR_BEATS, step=None):
    step = step or (lambda done, total: None)
    tracks = []
    for number, take in enumerate(takes):
        step(number, len(takes) * 2)
        tracks.append(listen(load_track(take)))
    usable = [t for t in tracks if len(t.beats) >= bar_beats * 4]
    if len(usable) < 2:
        return None, [], (), "tempo"
    target_bpm, reaches = common_tempo([t.bpm for t in usable])
    chosen = []
    for track, reach in zip(usable, reaches, strict=True):
        if reach is not None:
            track.vocal_only = reach == "vocal"
            chosen.append(track)
    left_out = tuple(t.name for t in tracks if t not in chosen)
    if len(chosen) < 2:
        return None, [], left_out, "tempo"
    key = common_key([t.song for t in chosen])
    for track in chosen:
        track.shift = key_shift(track.song, key)
        analyse(track, target_bpm, bar_beats)
    return target_bpm, chosen, left_out, None


def build_mashup(takes, bar_beats=BAR_BEATS, folder=None, step=None):
    from korshmer.audio_processing import clip_polish

    step = step or (lambda done, total: None)
    target_bpm, chosen, left_out, why = plan(takes, bar_beats, step)
    if why is not None:
        return MashupResult(None, left_out=left_out, why=why)
    parts = arrange(chosen)
    if not parts:
        why = "vocal" if not any(t.has_vocal for t in chosen) else "music"
        return MashupResult(None, left_out=left_out, why=why)
    pieces = len(parts) + sum(p.vocal is not None for p in parts)
    stems = Stems(
        chosen,
        target_bpm,
        bar_beats,
        lambda done: step(len(takes) + done, len(takes) + pieces),
    )
    out, music, vocal = render(parts, stems)
    report = report_of(
        parts, chosen, out, music, vocal, target_bpm, bar_beats, left_out
    )
    paths = [p for t in takes for p in (t.vocal, t.music) if p]
    mark = hashlib.sha1(
        "|".join(os.path.abspath(p) for p in paths).encode()
    ).hexdigest()[:6]
    target_path = clip_polish.fixed_clip_path(paths[0], f"{TAG}{mark}", folder)
    clip_polish._write(target_path, out, SAMPLE_RATE)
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
        target_path, singers, players, left_out, len(parts), report=report
    )


def _listed(names):
    quoted = [f"'{name}'" for name in names]
    if len(quoted) < 2:
        return "".join(quoted)
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def summary(result):
    said = [
        f"vocals of {_listed(result.singers)} sing their verse and chorus "
        f"over the music of {_listed(result.players)} in {result.parts} parts"
    ]
    if result.left_out:
        said.append(f"{_listed(result.left_out)} left out, too far in tempo")
    return ", ".join(said)
