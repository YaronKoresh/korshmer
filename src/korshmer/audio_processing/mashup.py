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
RELATIVE_MAJOR_STEPS = 3
LOUD_TIE_DB = 1.0
BAR_BEATS = 4
PHRASE_BARS = 4
TURN_PHRASES = 4
INTRO_PHRASES = 2
OUTRO_PHRASES = 2
ONSET_HOP = 512
LEVEL_FRAME = 2048
LOUD_PERCENTILE = 95.0
ACTIVE_BELOW_LOUD_DB = 30.0
SUNG_SHARE = 0.35
PLAYED_SHARE = 0.6
LEVEL_TARGET_DB = -20.0
MOST_LIFT_DB = 12.0
VOCAL_LIFT_DB = 3.0
DUET_DROP_DB = 3.0
SPAN_TURNS = 3
BASS_SWAP_HZ = 180.0
BASS_SWAP_BEATS = 0.5
VOCAL_EDGE_S = 0.03
QUIET_FRAME = 512
ECHO_TONE_HZ = 3000.0
ECHO_REPEATS = 3
ECHO_FEEDBACK = 0.35
PEAK_LIMIT = 0.98
SILENT_DB = -120.0
TAG = "mashup"


@dataclass(frozen=True)
class Song:
    bpm: float
    root: str = "C"
    scale: str = "Major"


@dataclass(frozen=True)
class Fit:
    rate: float
    semitones: int
    cost: float


@dataclass(frozen=True)
class Take:
    name: str
    song: Song
    vocal: str | None = None
    music: str | None = None
    offset: float = 0.0
    duration: float | None = None


@dataclass(frozen=True)
class Material:
    sung: tuple
    played: tuple


@dataclass(frozen=True)
class Turn:
    voices: tuple
    length: int
    backing: int
    backing_phrases: tuple


@dataclass(frozen=True)
class MashupResult:
    path: str | None
    singers: tuple = ()
    players: tuple = ()
    left_out: tuple = ()
    turns: int = 0
    why: str | None = None


def home_class(song):
    root = NOTE_NAMES.index(song.root) if song.root in NOTE_NAMES else 0
    if str(song.scale).lower().startswith("minor"):
        root += RELATIVE_MAJOR_STEPS
    return root % SEMITONES_PER_OCTAVE


def key_shift(song, target):
    steps = (home_class(target) - home_class(song)) % SEMITONES_PER_OCTAVE
    return steps - SEMITONES_PER_OCTAVE if steps > 6 else steps


def stretch_rate(song_bpm, target_bpm):
    if song_bpm <= 0 or target_bpm <= 0:
        return 1.0
    rates = [target_bpm / (song_bpm * fold) for fold in TEMPO_FOLDS]
    return min(rates, key=lambda rate: abs(math.log2(rate)))


def plan_fit(song, target):
    rate = stretch_rate(song.bpm, target.bpm)
    semitones = key_shift(song, target)
    cost = STRETCH_WEIGHT * abs(math.log2(rate)) + abs(semitones)
    return Fit(rate, semitones, cost)


def fits(fit):
    return SLOWEST_RATE <= fit.rate <= FASTEST_RATE


def common_ground(songs):
    best = None
    for anchor, target in enumerate(songs):
        plans = [plan_fit(song, target) for song in songs]
        usable = [plan if fits(plan) else None for plan in plans]
        count = sum(plan is not None for plan in usable)
        cost = sum(plan.cost for plan in usable if plan is not None)
        score = (-count, cost, anchor)
        if best is None or score < best[0]:
            best = (score, anchor, usable)
    if best is None:
        return None, []
    return best[1], best[2]


def _per_channel(audio, change):
    return np.stack(
        [
            change(np.ascontiguousarray(audio[:, c]))
            for c in range(audio.shape[1])
        ],
        axis=1,
    )


def fitted(audio, sample_rate, fit):
    out = np.asarray(audio, dtype=np.float32)
    if out.ndim == 1:
        out = out[:, None]
    if abs(fit.rate - 1.0) > 1e-3:
        out = _per_channel(
            out, lambda x: librosa.effects.time_stretch(x, rate=fit.rate)
        )
    if fit.semitones:
        out = _per_channel(
            out,
            lambda x: librosa.effects.pitch_shift(
                x, sr=sample_rate, n_steps=fit.semitones
            ),
        )
    return out.astype(np.float32, copy=False)


def _mono(audio):
    audio = np.asarray(audio, dtype=np.float32)
    return audio if audio.ndim == 1 else audio.mean(axis=1)


def bar_origin(audio, sample_rate, bpm, bar_beats=BAR_BEATS):
    mono = _mono(audio)
    if bpm <= 0 or mono.size < 2 * ONSET_HOP:
        return 0.0
    from scipy.ndimage import maximum_filter1d

    pulse = maximum_filter1d(
        librosa.onset.onset_strength(
            y=mono, sr=sample_rate, hop_length=ONSET_HOP
        ),
        3,
    )
    beat = 60.0 / bpm * sample_rate / ONSET_HOP
    if not pulse.size or not np.any(pulse > 0) or beat < 1.0:
        return 0.0

    def comb(start, step):
        spots = np.round(np.arange(start, pulse.size, step)).astype(int)
        spots = spots[spots < pulse.size]
        return float(pulse[spots].mean()) if spots.size else 0.0

    beat_phase = max(range(int(math.ceil(beat))), key=lambda p: comb(p, beat))
    bar_phase = max(
        (beat_phase + k * beat for k in range(bar_beats)),
        key=lambda p: comb(p, beat * bar_beats),
    )
    bar_phase %= beat * bar_beats
    return float(bar_phase * ONSET_HOP / sample_rate)


def frame_levels(audio):
    mono = _mono(audio)
    count = mono.size // LEVEL_FRAME
    if not count:
        return np.full(0, SILENT_DB)
    frames = mono[: count * LEVEL_FRAME].reshape(count, LEVEL_FRAME)
    power = np.mean(frames.astype(np.float64) ** 2, axis=1)
    return np.maximum(10.0 * np.log10(power + 1e-20), SILENT_DB)


def _active(levels):
    if not levels.size:
        return levels > 0, SILENT_DB
    loud = float(np.percentile(levels, LOUD_PERCENTILE))
    if loud <= SILENT_DB:
        return levels > 0, SILENT_DB
    return levels > loud - ACTIVE_BELOW_LOUD_DB, loud


def active_level_db(audio):
    levels = frame_levels(audio)
    active, _loud = _active(levels)
    if not np.any(active):
        return None
    power = np.mean(10.0 ** (levels[active] / 10.0))
    return float(10.0 * np.log10(power))


def leveled(audio, target_db=LEVEL_TARGET_DB):
    level = active_level_db(audio)
    if level is None:
        return audio
    lift = min(MOST_LIFT_DB, target_db - level)
    return (audio * 10.0 ** (lift / 20.0)).astype(np.float32)


def phrase_levels(audio, origin, phrase, share):
    levels = frame_levels(audio)
    active, _loud = _active(levels)
    found = []
    first = origin
    while first + phrase <= len(audio):
        low = first // LEVEL_FRAME
        high = max(low + 1, (first + phrase) // LEVEL_FRAME)
        part = active[low:high]
        if part.size and float(part.mean()) >= share:
            found.append(float(levels[low:high][part].mean()))
        else:
            found.append(None)
        first += phrase
    return tuple(found)


def _sections(sung):
    sections, run = [], []
    for index, level in enumerate(sung):
        if level is None:
            if run:
                sections.append(tuple(run))
            run = []
            continue
        run.append(index)
        if len(run) == TURN_PHRASES:
            sections.append(tuple(run))
            run = []
    if run:
        sections.append(tuple(run))
    return sections


def _hook(sung, sections):
    return max(
        sections,
        key=lambda section: (
            len(section) == TURN_PHRASES,
            np.mean([sung[i] for i in section]),
        ),
    )


def _block(sections, hook):
    at = sections.index(hook)
    before = sections[at - 1] if at else None
    after = sections[at + 1] if at + 1 < len(sections) else None
    if before is not None and before[-1] + 1 == hook[0]:
        return [before, hook]
    if after is not None and hook[-1] + 1 == after[0]:
        return [hook, after]
    return [before, hook] if before is not None else [hook]


def _next_block(sections, used):
    left = [s for s in sections if s not in used]
    if not left:
        return []
    block = [left[0]]
    later = [s for s in left[1:] if s[0] == left[0][-1] + 1]
    return block + later[:1]


def _chosen_sections(materials, singers, budget):
    queues = {song: _sections(materials[song].sung) for song in singers}
    hooks = {
        song: _hook(materials[song].sung, queues[song]) for song in singers
    }
    chosen = {song: _block(queues[song], hooks[song]) for song in singers}
    order = [(song, s) for song in singers for s in chosen[song]]
    used = sum(len(s) for _song, s in order)
    while used < budget:
        added = False
        for song in singers:
            block = _next_block(queues[song], chosen[song])
            if not block or used >= budget:
                continue
            chosen[song].extend(block)
            order.extend((song, s) for s in block)
            used += sum(len(s) for s in block)
            added = True
        if not added:
            break
    return order, hooks


def _played(material):
    return [i for i, level in enumerate(material.played) if level is not None]


def _loudest_start(material, length, cursor=0):
    played = material.played
    scores = {}
    for start in range(len(played)):
        span = played[start : start + length]
        if len(span) == length and all(level is not None for level in span):
            scores[start] = float(np.mean(span))
    if not scores:
        return None
    loudest = max(scores.values())
    near = [s for s, score in scores.items() if score >= loudest - LOUD_TIE_DB]
    fresh = [s for s in near if s >= cursor]
    return fresh[0] if fresh else max(near, key=scores.__getitem__)


class _Backings:
    def __init__(self, materials, players):
        self.materials = materials
        self.players = players
        self.cursor = dict.fromkeys(players, 0)
        self.uses = dict.fromkeys(players, 0)
        self.last = None

    def free(self, singers):
        return [song for song in self.players if song not in singers]

    def pick(self, singers):
        pool = self.free(singers) or list(self.players)
        song = min(
            pool,
            key=lambda s: (
                self.uses[s],
                s == self.last and len(pool) > 1,
                pool.index(s),
            ),
        )
        self.uses[song] += 1
        self.last = song
        return song

    def phrases(self, song, length, loud=False):
        material = self.materials[song]
        played = _played(material)
        start = None
        if loud:
            start = _loudest_start(material, length, self.cursor[song])
        if start is not None:
            self.cursor[song] = start + length
            return tuple(range(start, start + length))
        found, at = [], self.cursor[song]
        for _ in range(length):
            after = [i for i in played if i >= at]
            index = after[0] if after else played[0]
            found.append(index)
            at = index + 1
        self.cursor[song] = at
        return tuple(found)

    def lead_in(self, song, first, length):
        played = set(_played(self.materials[song]))
        before = tuple(range(first - length, first))
        if first >= length and all(i in played for i in before):
            return before
        return None

    def ending(self, song, after, length):
        played = _played(self.materials[song])
        later = [i for i in played if i > after]
        if len(later) >= length:
            return tuple(later[:length])
        return tuple(played[(i - length) % len(played)] for i in range(length))


def _continues(before, turn):
    return (
        len(before.voices) == 1
        and turn.voices
        and before.voices[0][0] == turn.voices[0][0]
        and before.voices[0][1] + before.length == turn.voices[0][1]
    )


def _spans(turns, backings):
    spans = []
    for turn in turns:
        singers = {song for song, _phrase in turn.voices}
        if spans:
            span = spans[-1]
            together = span["singers"] | singers
            grows = (
                len(span["turns"]) < SPAN_TURNS
                and not _continues(span["turns"][-1], turn)
                and backings.free(together)
            )
            if grows:
                span["turns"].append(turn)
                span["singers"] = together
                continue
        spans.append({"turns": [turn], "singers": singers})
    return spans


def _hook_level(materials, hooks, song):
    return float(np.mean([materials[song].sung[i] for i in hooks[song]]))


def arrange(materials, budget=None):
    singers = [i for i, m in enumerate(materials) if any(m.sung)]
    players = [i for i, m in enumerate(materials) if any(m.played)]
    if not singers or not players:
        return []
    if budget is None:
        longest = max(max(len(m.sung), len(m.played)) for m in materials)
        budget = max(TURN_PHRASES, longest - INTRO_PHRASES - OUTRO_PHRASES)
    order, hooks = _chosen_sections(materials, singers, budget)
    sung = [Turn(((song, s[0]),), len(s), -1, ()) for song, s in order]
    if len(singers) > 1:
        last = order[-1][0]
        partner = max(
            (s for s in singers if s != last),
            key=lambda s: _hook_level(materials, hooks, s),
        )
        duet = (last, partner)
        length = min(len(hooks[s]) for s in duet)
        sung.append(Turn(tuple((s, hooks[s][0]) for s in duet), length, -1, ()))
    hook_starts = {(song, hooks[song][0]) for song in singers}
    backings = _Backings(materials, players)
    turns, previous = [], None
    for span in _spans(sung, backings):
        backing = backings.pick(span["singers"])
        length = sum(turn.length for turn in span["turns"])
        loud = backing != previous and any(
            voice in hook_starts
            for turn in span["turns"]
            for voice in turn.voices
        )
        phrases = backings.phrases(backing, length, loud)
        if not turns:
            intro = backings.lead_in(backing, phrases[0], INTRO_PHRASES)
            if intro is None:
                backings.cursor[backing] = 0
                intro = backings.phrases(backing, INTRO_PHRASES)
                phrases = backings.phrases(backing, length, loud)
            turns.append(Turn((), INTRO_PHRASES, backing, intro))
        for turn in span["turns"]:
            turns.append(
                Turn(turn.voices, turn.length, backing, phrases[: turn.length])
            )
            phrases = phrases[turn.length :]
        previous = backing
    last = turns[-1]
    outro = backings.ending(
        last.backing, last.backing_phrases[-1], OUTRO_PHRASES
    )
    return [*turns, Turn((), OUTRO_PHRASES, last.backing, outro)]


def _fade(length, rising):
    if length <= 0:
        return np.ones(0, dtype=np.float32)
    curve = np.sin(0.5 * np.pi * (np.arange(length) + 0.5) / length)
    curve = curve if rising else curve[::-1]
    return curve.astype(np.float32)


def _take(audio, first, length):
    out = np.zeros((length, audio.shape[1]), dtype=np.float32)
    low, high = max(0, first), min(len(audio), first + length)
    if high > low:
        out[low - first : high - first] = audio[low:high]
    return out


def _bands(audio, sample_rate):
    from scipy.signal import butter, sosfiltfilt

    if len(audio) < 64:
        return audio, np.zeros_like(audio)
    sos = butter(4, BASS_SWAP_HZ, btype="low", fs=sample_rate, output="sos")
    low = sosfiltfilt(sos, audio, axis=0).astype(np.float32)
    return low, audio - low


def _backing_runs(turns, phrase):
    runs, at = [], 0
    for turn in turns:
        for index in turn.backing_phrases:
            last = runs[-1] if runs else None
            if (
                last is not None
                and last[0] == turn.backing
                and last[1] + last[2] == index
            ):
                last[2] += 1
            else:
                runs.append([turn.backing, index, 1, at])
            at += phrase
    return runs


def _blend(length, lead, tail, swap, has_lead, has_tail):
    low = np.ones(length, dtype=np.float32)
    high = np.ones(length, dtype=np.float32)
    half = swap // 2
    if has_lead:
        high[:lead] = _fade(lead, True)
        low[: lead - half] = 0.0
        low[lead - half : lead - half + swap] = _fade(swap, True)
    if has_tail:
        high[length - tail :] *= _fade(tail, False)
        end = length - tail
        low[end - half : end - half + swap] *= _fade(swap, False)
        low[end - half + swap :] = 0.0
    return low[:, None], high[:, None]


def _music(turns, musics, origins, phrase, bar, beat, sample_rate, total):
    channels = musics[0].shape[1]
    out = np.zeros((total, channels), dtype=np.float32)
    swap = max(2, int(round(BASS_SWAP_BEATS * beat)))
    runs = _backing_runs(turns, phrase)
    for number, (song, index, count, at) in enumerate(runs):
        has_lead, has_tail = number > 0, number + 1 < len(runs)
        lead = bar if has_lead else 0
        tail = bar if has_tail else 0
        length = lead + count * phrase + tail
        first = origins[song] + index * phrase - lead
        piece = _take(musics[song], first, length)
        low, high = _bands(piece, sample_rate)
        low_gain, high_gain = _blend(
            length, lead, tail, swap, has_lead, has_tail
        )
        start = at - lead
        end = min(total, start + length)
        out[start:end] += (low * low_gain + high * high_gain)[: end - start]
    return out


def _vocal_runs(turns, phrase):
    runs, at = [], 0
    for turn in turns:
        gain = 10.0 ** (VOCAL_LIFT_DB / 20.0)
        if len(turn.voices) > 1:
            gain *= 10.0 ** (-DUET_DROP_DB / 20.0)
        for song, index in turn.voices:
            match = next(
                (
                    run
                    for run in runs
                    if run[0] == song
                    and run[1] + run[2] == index
                    and run[3] + run[2] * phrase == at
                    and run[4] == gain
                ),
                None,
            )
            if match is not None:
                match[2] += turn.length
            else:
                runs.append([song, index, turn.length, at, gain])
        at += turn.length * phrase
    return runs


def _quiet_spot(audio, low, high):
    low, high = max(0, low), min(len(audio), high)
    if high - low < 2 * QUIET_FRAME:
        return max(low, min(high, (low + high) // 2))
    mono = np.abs(_mono(audio[low:high]))
    count = mono.size // QUIET_FRAME
    frames = mono[: count * QUIET_FRAME].reshape(count, QUIET_FRAME)
    quietest = int(np.argmin(frames.mean(axis=1)))
    return low + quietest * QUIET_FRAME + QUIET_FRAME // 2


def _echo(piece, beat, sample_rate):
    from scipy.signal import butter, sosfilt

    sos = butter(2, ECHO_TONE_HZ, btype="low", fs=sample_rate, output="sos")
    dull = sosfilt(sos, piece, axis=0).astype(np.float32)
    out = np.zeros(
        (len(piece) + ECHO_REPEATS * beat, piece.shape[1]), np.float32
    )
    for repeat in range(1, ECHO_REPEATS + 1):
        at = repeat * beat
        out[at : at + len(piece)] += dull * ECHO_FEEDBACK**repeat
    return out


def _vocals(turns, vocals, origins, phrase, beat, sample_rate, total):
    channels = vocals[0].shape[1]
    out = np.zeros((total, channels), dtype=np.float32)
    beat = int(round(beat))
    fade = max(1, int(VOCAL_EDGE_S * sample_rate))
    music_end = total - turns[-1].length * phrase
    for song, index, count, at, gain in _vocal_runs(turns, phrase):
        audio = vocals[song]
        source = origins[song] + index * phrase
        length = count * phrase
        begin = _quiet_spot(audio, source - beat, source + 1)
        end = _quiet_spot(audio, source + length - beat, source + length + beat)
        end = min(end, source + (music_end - at))
        if end - begin <= 2 * fade:
            continue
        piece = _take(audio, begin, end - begin) * gain
        piece[:fade] *= _fade(fade, True)[:, None]
        piece[-fade:] *= _fade(fade, False)[:, None]
        last = piece[-min(len(piece), beat) :]
        tail = _echo(last * _fade(len(last), False)[:, None], beat, sample_rate)
        start = at + begin - source
        for part, place in (
            (piece, start),
            (tail, start + len(piece) - len(last)),
        ):
            low, high = max(0, place), min(total, place + len(part))
            if high > low:
                out[low:high] += part[low - place : high - place]
    return out


def render(turns, vocals, musics, origins, phrase, beat, sample_rate):
    channels = max(audio.shape[1] for audio in (*vocals, *musics))
    vocals = [_channels(v, channels) for v in vocals]
    musics = [_channels(m, channels) for m in musics]
    total = phrase * sum(turn.length for turn in turns)
    bar = int(round(beat * BAR_BEATS))
    out = _music(turns, musics, origins, phrase, bar, beat, sample_rate, total)
    outro = turns[-1].length * phrase
    out[total - outro :] *= np.linspace(1.0, 0.0, outro, dtype=np.float32)[
        :, None
    ]
    out += _vocals(turns, vocals, origins, phrase, beat, sample_rate, total)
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


def _read_part(path, take, sample_rate):
    from korshmer.audio_processing import clip_polish

    audio, rate = clip_polish._read(path)
    first = int(round(take.offset * rate))
    last = len(audio)
    if take.duration is not None:
        last = min(last, first + int(round(take.duration * rate)))
    audio = audio[first:last]
    if rate != sample_rate:
        audio = _per_channel(
            audio,
            lambda x: librosa.resample(x, orig_sr=rate, target_sr=sample_rate),
        )
    return audio


def _channels(audio, count):
    if audio is None or audio.shape[1] == count:
        return audio
    return np.repeat(audio.mean(axis=1, keepdims=True), count, axis=1)


def build_mashup(takes, bar_beats=BAR_BEATS, folder=None, step=None):
    from korshmer.audio_processing import clip_polish

    step = step or (lambda done, total: None)
    anchor, plans = common_ground([take.song for take in takes])
    kept = [i for i, plan in enumerate(plans) if plan is not None]
    left_out = tuple(takes[i].name for i in range(len(takes)) if i not in kept)
    if anchor is None or len(kept) < 2:
        return MashupResult(None, left_out=left_out, why="tempo")
    target = takes[anchor].song
    paths = [p for i in kept for p in (takes[i].vocal, takes[i].music) if p]
    sample_rate = clip_polish._read(paths[0])[1]
    beat_s = 60.0 / target.bpm
    phrase = int(round(PHRASE_BARS * bar_beats * beat_s * sample_rate))
    vocals, musics, origins, materials = [], [], [], []
    channels = 1
    for number, i in enumerate(kept):
        take, plan = takes[i], plans[i]
        step(number, len(kept))
        parts = [
            None
            if path is None
            else leveled(
                fitted(_read_part(path, take, sample_rate), sample_rate, plan)
            )
            for path in (take.vocal, take.music)
        ]
        vocal, music = parts
        grid = music if music is not None else vocal
        origin = int(
            round(
                bar_origin(grid, sample_rate, target.bpm, bar_beats)
                * sample_rate
            )
        )
        materials.append(
            Material(
                ()
                if vocal is None
                else phrase_levels(vocal, origin, phrase, SUNG_SHARE),
                ()
                if music is None
                else phrase_levels(music, origin, phrase, PLAYED_SHARE),
            )
        )
        channels = max(channels, *(p.shape[1] for p in parts if p is not None))
        vocals.append(vocal)
        musics.append(music)
        origins.append(origin)
    step(len(kept), len(kept))
    turns = arrange(materials)
    if not turns:
        why = "vocal" if not any(any(m.sung) for m in materials) else "music"
        return MashupResult(None, left_out=left_out, why=why)
    silent = np.zeros((phrase, channels), dtype=np.float32)
    vocals = [
        _channels(v, channels) if v is not None else silent for v in vocals
    ]
    musics = [
        _channels(m, channels) if m is not None else silent for m in musics
    ]
    beat = beat_s * sample_rate
    out = render(turns, vocals, musics, origins, phrase, beat, sample_rate)
    mark = hashlib.sha1(
        "|".join(os.path.abspath(p) for p in paths).encode()
    ).hexdigest()[:6]
    target_path = clip_polish.fixed_clip_path(paths[0], f"{TAG}{mark}", folder)
    clip_polish._write(target_path, out, sample_rate)
    singers = sorted({kept[s] for turn in turns for s, _i in turn.voices})
    players = sorted({kept[turn.backing] for turn in turns})
    return MashupResult(
        target_path,
        tuple(takes[i].name for i in singers),
        tuple(takes[i].name for i in players),
        left_out,
        len(turns),
    )


def _listed(names):
    quoted = [f"'{name}'" for name in names]
    if len(quoted) < 2:
        return "".join(quoted)
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def summary(result):
    said = [
        f"vocals of {_listed(result.singers)} take turns over the music of "
        f"{_listed(result.players)} in {result.turns} parts"
    ]
    if len(result.singers) > 1:
        said.append("the last hook is sung together")
    if result.left_out:
        said.append(f"{_listed(result.left_out)} left out, too far in tempo")
    return ", ".join(said)
