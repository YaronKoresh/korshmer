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
REST_BELOW_LOUD_DB = 35.0
REST_S = 0.2
LINE_RUN_ON_BARS = 2
LINE_LEAD_IN_BARS = 2
LINE_SWELL_BEATS = 1
LINE_RELEASE_S = 0.12
LINE_ATTACK_S = 0.04
SHORTEST_SECTION = 2
PEAK_LIMIT = 0.98
SILENT_DB = -120.0
TAG = "mashup"
STEM_QUALITY = "best"
CLEAN_FFT = 2048
CLEAN_HOP = 512
CLEAN_SMOOTH_FRAMES = 3
ENERGY_RANGE_DB = 6.0
ENERGY_JUMP_COST = 0.15
ENERGY_REUSE_COST = 0.1
ENERGY_USE_COST = 0.2
ENERGY_SAME_COST = 0.1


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
    rests: tuple = ()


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
    return frame_levels_of(audio, LEVEL_FRAME)


def frame_levels_of(audio, size):
    mono = _mono(audio)
    count = mono.size // size
    if not count:
        return np.full(0, SILENT_DB)
    frames = mono[: count * size].reshape(count, size)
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


def energies(levels):
    known = [level for level in levels if level is not None]
    if not known:
        return tuple(None for _ in levels)
    middle = (min(known) + max(known)) / 2.0
    span = max(max(known) - min(known), ENERGY_RANGE_DB)
    return tuple(
        None if level is None else 0.5 + (level - middle) / span
        for level in levels
    )


def cleaner_stems(vocal, music):
    from scipy.ndimage import uniform_filter1d

    channels = max(vocal.shape[1], music.shape[1])
    vocal, music = _channels(vocal, channels), _channels(music, channels)
    length = min(len(vocal), len(music))
    vocal, music = vocal[:length], music[:length]
    if length < CLEAN_FFT:
        return vocal, music
    cleaned = np.empty_like(vocal)
    for c in range(channels):
        sung = librosa.stft(vocal[:, c], n_fft=CLEAN_FFT, hop_length=CLEAN_HOP)
        played = librosa.stft(
            music[:, c], n_fft=CLEAN_FFT, hop_length=CLEAN_HOP
        )
        sung_power = uniform_filter1d(
            np.abs(sung) ** 2, CLEAN_SMOOTH_FRAMES, axis=1
        )
        played_power = uniform_filter1d(
            np.abs(played) ** 2, CLEAN_SMOOTH_FRAMES, axis=1
        )
        mask = sung_power / (sung_power + played_power + 1e-12)
        cleaned[:, c] = librosa.istft(
            mask * (sung + played), hop_length=CLEAN_HOP, length=length
        )
    mix = vocal + music
    return cleaned, (mix - cleaned).astype(np.float32)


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


def _runs(sung):
    runs, run = [], []
    for index, level in enumerate(sung):
        if level is None:
            if run:
                runs.append(run)
            run = []
            continue
        run.append(index)
    if run:
        runs.append(run)
    return runs


def vocal_rests(audio, sample_rate):
    levels = frame_levels_of(audio, QUIET_FRAME)
    if not levels.size:
        return []
    loud = float(np.percentile(levels, LOUD_PERCENTILE))
    quiet = levels < loud - REST_BELOW_LOUD_DB
    shortest = max(1, int(REST_S * sample_rate / QUIET_FRAME))
    rests, first = [], None
    for index, still in enumerate([*quiet, False]):
        if still and first is None:
            first = index
        elif not still and first is not None:
            if index - first >= shortest:
                rests.append((first * QUIET_FRAME, index * QUIET_FRAME))
            first = None
    return rests


def boundary_rests(rests, origin, phrase, count, beat):
    reach = beat / 2.0
    return tuple(
        any(
            low - reach <= origin + k * phrase <= high + reach
            for low, high in rests
        )
        for k in range(count + 1)
    )


def _sections(sung, rests=()):
    def rest(index):
        return index < len(rests) and rests[index]

    sections = []
    for run in _runs(sung):
        first, end = run[0], run[-1] + 1
        while end - first > TURN_PHRASES:
            low = first + SHORTEST_SECTION
            high = min(first + TURN_PHRASES, end - SHORTEST_SECTION)
            cuts = list(range(low, high + 1)) or [first + TURN_PHRASES]
            cut = max(cuts, key=lambda c: (rest(c), c))
            sections.append(tuple(range(first, cut)))
            first = cut
        sections.append(tuple(range(first, end)))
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
    queues = {
        song: _sections(materials[song].sung, materials[song].rests)
        for song in singers
    }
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


class _Backings:
    def __init__(self, materials, players):
        self.materials = materials
        self.players = players
        self.energy = {s: energies(materials[s].played) for s in players}
        self.cursor = dict.fromkeys(players, INTRO_PHRASES)
        self.uses = dict.fromkeys(players, 0)
        self.used = {s: set() for s in players}
        self.last = None

    def free(self, singers):
        return [song for song in self.players if song not in singers]

    def _following(self, song, length):
        played = _played(self.materials[song])
        found, at = [], self.cursor[song]
        for _ in range(length):
            after = [i for i in played if i >= at]
            index = after[0] if after else played[0]
            found.append(index)
            at = index + 1
        return tuple(found)

    def _cost(self, song, phrases, targets):
        energy = self.energy[song]
        gap = np.mean(
            [abs(energy[i] - t) for i, t in zip(phrases, targets, strict=False)]
        )
        if phrases[0] != self.cursor[song]:
            gap += ENERGY_JUMP_COST
        reused = sum(i in self.used[song] for i in phrases) / len(phrases)
        return float(gap + ENERGY_REUSE_COST * reused)

    def best(self, song, targets, earliest=0):
        length = len(targets)
        energy = self.energy[song]
        options = [self._following(song, length)]
        for start in range(earliest, len(energy) - length + 1):
            span = energy[start : start + length]
            if all(level is not None for level in span):
                options.append(tuple(range(start, start + length)))
        return min(
            (self._cost(song, phrases, targets), phrases) for phrases in options
        )

    def pick(self, singers, targets, earliest=0):
        pool = self.free(singers) or list(self.players)
        scored = []
        for song in pool:
            cost, phrases = self.best(song, targets, earliest)
            cost += ENERGY_USE_COST * self.uses[song]
            if song == self.last and len(pool) > 1:
                cost += ENERGY_SAME_COST
            scored.append((cost, pool.index(song), song, phrases))
        _cost, _order, song, phrases = min(scored)
        self.uses[song] += 1
        self.used[song].update(phrases)
        self.cursor[song] = phrases[-1] + 1
        self.last = song
        return song, phrases

    def first_phrases(self, song, length):
        played = _played(self.materials[song])
        return tuple(played[i % len(played)] for i in range(length))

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
    sung_energy = {s: energies(materials[s].sung) for s in singers}

    def target(song, index):
        energy = sung_energy[song]
        found = energy[index] if index < len(energy) else None
        return 0.5 if found is None else found

    backings = _Backings(materials, players)
    turns = []
    for span in _spans(sung, backings):
        targets = [
            float(
                np.mean(
                    [target(song, index + j) for song, index in turn.voices]
                )
            )
            for turn in span["turns"]
            for j in range(turn.length)
        ]
        backing, phrases = backings.pick(
            span["singers"], targets, 0 if turns else INTRO_PHRASES
        )
        if not turns:
            intro = backings.lead_in(backing, phrases[0], INTRO_PHRASES)
            if intro is None:
                intro = backings.first_phrases(backing, INTRO_PHRASES)
            turns.append(Turn((), len(intro), backing, intro))
        for turn in span["turns"]:
            turns.append(
                Turn(turn.voices, turn.length, backing, phrases[: turn.length])
            )
            phrases = phrases[turn.length :]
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


def _line_end(rests, nominal, latest, beat):
    for low, high in rests:
        if high < nominal - beat:
            continue
        if low > latest:
            return None
        return nominal if low <= nominal <= high else low
    return None


def _line_start(rests, nominal, earliest, not_before, beat, latest):
    starts = [0, *(high for _low, high in rests)]
    lowest = max(earliest, not_before)
    before = [high for high in starts if lowest <= high <= nominal + beat]
    if before:
        return max(before)
    first = max(nominal, not_before)
    after = [high for high in starts if first <= high < latest]
    return min(after) if after else None


def _vocals(turns, vocals, origins, phrase, beat, sample_rate, total):
    channels = vocals[0].shape[1]
    out = np.zeros((total, channels), dtype=np.float32)
    beat = int(round(beat))
    bar = beat * BAR_BEATS
    attack = max(1, int(LINE_ATTACK_S * sample_rate))
    release = max(1, int(LINE_RELEASE_S * sample_rate))
    edge = max(1, int(VOCAL_EDGE_S * sample_rate))
    swell = max(1, int(LINE_SWELL_BEATS * beat))
    rests_of = {}
    busy, busy_at = 0, -1
    ended_at = {}
    for song, index, count, at, gain in _vocal_runs(turns, phrase):
        audio = vocals[song]
        if song not in rests_of:
            rests_of[song] = [
                *vocal_rests(audio, sample_rate),
                (len(audio), len(audio)),
            ]
        rests = rests_of[song]
        if at != busy_at:
            busy = max(ended_at.values(), default=0)
            busy_at = at
        source = origins[song] + index * phrase
        shift = at - source
        length = count * phrase
        nominal = source + length
        begin = _line_start(
            rests,
            source,
            source - LINE_LEAD_IN_BARS * bar,
            busy - shift,
            beat,
            min(nominal, source + LINE_RUN_ON_BARS * bar),
        )
        fade_in = attack
        if begin is None:
            begin = _quiet_spot(audio, source - beat, source + 1)
            fade_in = swell
        if begin < busy - shift:
            begin, fade_in = busy - shift, swell
        end = _line_end(rests, nominal, nominal + LINE_RUN_ON_BARS * bar, beat)
        fade_out, cut = release, False
        if end is None:
            end = _quiet_spot(audio, nominal - beat, nominal + beat)
            fade_out, cut = edge, True
        end = min(end, total - shift, len(audio))
        if end - begin <= fade_in + fade_out:
            continue
        piece = _take(audio, begin, end - begin) * gain
        piece[:fade_in] *= _fade(fade_in, True)[:, None]
        piece[-fade_out:] *= _fade(fade_out, False)[:, None]
        parts = [(piece, begin + shift)]
        if cut:
            last = piece[-min(len(piece), beat) :]
            tail = _echo(
                last * _fade(len(last), False)[:, None], beat, sample_rate
            )
            parts.append((tail, end + shift - len(last)))
        ended_at[(song, at)] = end + shift
        for part, place in parts:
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
        raw = [
            None if path is None else _read_part(path, take, sample_rate)
            for path in (take.vocal, take.music)
        ]
        if raw[0] is not None and raw[1] is not None:
            raw = list(cleaner_stems(*raw))
        parts = [
            None if part is None else leveled(fitted(part, sample_rate, plan))
            for part in raw
        ]
        vocal, music = parts
        grid = music if music is not None else vocal
        origin = int(
            round(
                bar_origin(grid, sample_rate, target.bpm, bar_beats)
                * sample_rate
            )
        )
        sung = (
            ()
            if vocal is None
            else phrase_levels(vocal, origin, phrase, SUNG_SHARE)
        )
        materials.append(
            Material(
                sung,
                ()
                if music is None
                else phrase_levels(music, origin, phrase, PLAYED_SHARE),
                ()
                if vocal is None
                else boundary_rests(
                    vocal_rests(vocal, sample_rate),
                    origin,
                    phrase,
                    len(sung),
                    beat_s * sample_rate,
                ),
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
