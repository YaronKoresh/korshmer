from dataclasses import dataclass

import numpy as np

from korshmer.audio_processing import mashup

HOP = 441
UNDER_LOUD_DB = (26.0, 20.0, 14.0, 9.0)
LONGEST_PHRASE_S = 9.0
SMOOTH_FRAMES = 3
SHORTEST_REST_S = 0.12
SHORTEST_PHRASE_S = 0.12
EARLY_BEATS = 4.0
LATE_BEATS = 2.5
KEPT_BEFORE_S = 0.12
KEPT_AFTER_S = 0.3
UNIT_BARS = 4
SIZES = (4, 8, 12, 16)
SIZE_WORTH = {4: 0.0, 8: 1.5, 12: 1.0, 16: 1.5}
EDGE_COST = 0.4
SHORT_REST_COST = 0.8
SURE_REST_S = 0.35
NO_REST_COST = 3.0
LATE_ENTRY_COST = 0.3
LATE_ENTRY_BEATS = 1.0
LEAST_SUNG = 0.3
LEAST_ENDING_BARS = 0.5
VOICE_LEVEL_DB = 15.0
MUSIC_LEVEL_DB = 18.0
LOW_HZ = (40.0, 160.0)
BODY_HZ = (250.0, 1200.0)
BRIGHT_HZ = (2000.0, 8000.0)
EVEN_ENERGY = 1e-3


@dataclass(frozen=True)
class Rest:
    first: float
    last: float
    seconds: float


@dataclass(frozen=True)
class Edge:
    leave: float
    enter: float
    cost: float


@dataclass(frozen=True)
class Piece:
    vocal: int
    first: int
    bars: int
    enter: float
    leave: float
    energy: float = 0.5
    middle: Edge | None = None


def _levels(vocal):
    from scipy.ndimage import uniform_filter1d

    mono = mashup._mono(vocal)
    count = len(mono) // HOP
    if not count:
        return np.zeros(0)
    rows = mono[: count * HOP].reshape(count, HOP).astype(np.float64)
    return mashup._db(uniform_filter1d(np.mean(rows**2, axis=1), SMOOTH_FRAMES))


def _runs(flags):
    edges = np.diff(np.r_[0, flags.astype(np.int8), 0])
    return np.column_stack(
        [np.flatnonzero(edges > 0), np.flatnonzero(edges < 0)]
    )


def _phrases_in(levels, first, last, loud, depth=0):
    step = HOP / mashup.SAMPLE_RATE
    joined = []
    for low, high in _runs(levels[first:last] > loud - UNDER_LOUD_DB[depth]):
        if joined and (low + first - joined[-1][1]) * step < SHORTEST_REST_S:
            joined[-1][1] = high + first
        else:
            joined.append([low + first, high + first])
    for low, high in joined:
        long = (high - low) * step > LONGEST_PHRASE_S
        if long and depth + 1 < len(UNDER_LOUD_DB):
            yield from _phrases_in(levels, low, high, loud, depth + 1)
        elif (high - low) * step >= SHORTEST_PHRASE_S:
            yield low * step, high * step


def phrase_times(vocal):
    levels = _levels(vocal)
    heard = levels[levels > mashup.SILENT_DB / 2]
    if not heard.size:
        return []
    loud = float(np.percentile(heard, 95))
    return list(_phrases_in(levels, 0, len(levels), loud))


def _to_beats(track, seconds):
    beats = np.asarray(track.beats, dtype=np.float64)
    step = 60.0 / track.bpm
    seconds = np.asarray(seconds, dtype=np.float64)
    out = np.interp(seconds, beats, np.arange(len(beats)))
    out = np.where(seconds < beats[0], (seconds - beats[0]) / step, out)
    late = len(beats) - 1 + (seconds - beats[-1]) / step
    return np.where(seconds > beats[-1], late, out) - track.downbeat


def sung_phrases(track):
    if not track.has_vocal or len(track.beats) < 2:
        return ()
    found = phrase_times(mashup.vocal_of(track))
    if not found:
        return ()
    return tuple(map(tuple, _to_beats(track, found).tolist()))


def rests_between(phrases, beat_s):
    far = 1e6
    edges = [(-far, phrases[0][0])]
    edges += [
        (before[1], after[0])
        for before, after in zip(phrases[:-1], phrases[1:], strict=True)
    ]
    edges.append((phrases[-1][1], far))
    return [Rest(a, b, (b - a) * beat_s) for a, b in edges]


def edge_at(bar, rests, beat_s, bar_beats):
    line = bar * bar_beats
    best = None
    for rest in rests:
        if rest.first > line + LATE_BEATS or rest.last < line - EARLY_BEATS:
            continue
        away = max(rest.first - line, line - rest.last, 0.0)
        cost = EDGE_COST * away
        cost += SHORT_REST_COST * max(0.0, 1.0 - rest.seconds / SURE_REST_S)
        if best is not None and cost >= best.cost:
            continue
        half = (rest.last - rest.first) / 2
        best = Edge(
            rest.first + min(half, KEPT_AFTER_S / beat_s) - line,
            rest.last - min(half, KEPT_BEFORE_S / beat_s) - line,
            cost,
        )
    return best


def _sung_bars(phrases, bars, bar_beats):
    out = np.zeros(bars)
    for first, last in phrases:
        low = max(0, int(first // bar_beats))
        for bar in range(low, min(bars, int(last // bar_beats) + 1)):
            start = bar * bar_beats
            share = min(last, start + bar_beats) - max(first, start)
            out[bar] += max(0.0, share) / bar_beats
    return out


def pieces_of(track, vocal, bar_beats=mashup.BAR_BEATS, longest=SIZES[-1]):
    found = _split(track, vocal, bar_beats, longest)
    return found or _split(track, vocal, bar_beats, longest, False)


def _split(track, vocal, bar_beats, longest, full=True):
    phrases = track.phrases
    if not phrases:
        return []
    beat_s = 60.0 / track.bpm
    rests = rests_between(phrases, beat_s)
    first = int(np.floor(phrases[0][0] / bar_beats))
    last = int(np.ceil(phrases[-1][1] / bar_beats))
    shift = min(0, first)
    count = last - shift
    sung = np.zeros(count)
    moved = [(a - shift * bar_beats, b - shift * bar_beats) for a, b in phrases]
    sung = _sung_bars(moved, count, bar_beats)
    whole = np.r_[0.0, np.cumsum(sung)]
    edges = [
        edge_at(bar + shift, rests, beat_s, bar_beats)
        for bar in range(count + max(SIZES) + 1)
    ]
    if not full:
        edges = [edge or Edge(0.0, 0.0, NO_REST_COST) for edge in edges]
    late = [
        0.0
        if edge is None
        else LATE_ENTRY_COST * max(0.0, edge.enter - LATE_ENTRY_BEATS)
        for edge in edges
    ]
    worth = np.zeros(count + 1)
    taken = [None] * (count + 1)
    for at in range(count - 1, -1, -1):
        worth[at] = worth[at + 1] - sung[at]
        if edges[at] is None:
            continue
        for size in SIZES:
            stop = at + size
            if edges[stop] is None or size > longest:
                continue
            if any(at <= bar - shift < stop for bar in track.broken):
                continue
            filled = whole[min(stop, count)] - whole[at]
            ending = (
                whole[min(stop, count)] - whole[min(stop - UNIT_BARS, count)]
            )
            sparse = filled < LEAST_SUNG * size or ending < LEAST_ENDING_BARS
            if (full and sparse) or not filled:
                continue
            got = (
                worth[min(stop, count)]
                + (filled if full else size)
                + SIZE_WORTH[size]
                - edges[at].cost
                - late[at]
                - edges[stop].cost
                - 0.25 * (size - filled)
            )
            if got > worth[at]:
                worth[at], taken[at] = got, size
    out = []
    at = 0
    while at < count:
        size = taken[at]
        if size is None:
            at += 1
            continue
        half = edges[at + size // 2] if size % (2 * UNIT_BARS) == 0 else None
        out.append(
            Piece(
                vocal,
                at + shift,
                size,
                edges[at].enter,
                edges[at + size].leave,
                middle=half,
            )
        )
        at += size
    return out


def _bar_features(audio, starts):
    import librosa

    mono = mashup._mono(audio)
    spectrum = np.abs(librosa.stft(mono, n_fft=2048, hop_length=HOP))
    hz = np.arange(len(spectrum)) * mashup.SAMPLE_RATE / 2048

    def band(low, high):
        rows = (hz >= low) & (hz < high)
        return np.sum(np.square(spectrum[rows], dtype=np.float64), axis=0)

    logs = np.log1p(100 * spectrum[(hz >= 200) & (hz < 8000)])
    rises = np.maximum(np.diff(logs, axis=1, prepend=logs[:, :1]), 0.0)
    flux = rises.mean(axis=0)
    whole, low = band(40, 16000), band(*LOW_HZ)
    body, bright = band(*BODY_HZ), band(*BRIGHT_HZ)
    out = []
    for first, last in mashup._spans(starts):
        inside = slice(first // HOP, max(first // HOP + 1, last // HOP))
        if inside.start >= len(whole):
            out.append((mashup.SILENT_DB, 0.0, 0.0, 0.0))
            continue
        level = float(mashup._db(whole[inside].mean()))
        near = body[inside].sum() + 1e-9
        out.append(
            (
                level,
                10 * np.log10(bright[inside].sum() / near + 1e-6),
                float(flux[inside].mean()),
                10 * np.log10(low[inside].sum() / near + 1e-6),
            )
        )
    return np.asarray(out, dtype=np.float64).reshape(-1, 4)


def listen_to_energy(track, bar_beats=mashup.BAR_BEATS):
    starts = mashup.bar_starts(track, bar_beats)
    bars = max(0, len(starts) - 1)
    empty = np.zeros((bars, 4))
    track.voice_feel = (
        _bar_features(mashup.vocal_of(track), starts)
        if track.has_vocal
        else empty
    )
    track.music_feel = (
        _bar_features(mashup.music_of(track), starts)
        if track.has_music
        else empty
    )


def _ranked(rows):
    order = np.argsort(np.argsort(rows, kind="stable"), kind="stable")
    return order / max(1, len(rows) - 1)


def _pooled(found, weights, reach_db):
    rows = []
    for feel, heard in found:
        top = float(np.percentile(feel[heard, 0], 95))
        own = feel[heard].copy()
        own[:, 0] = np.clip((own[:, 0] - top) / reach_db, -1.0, 0.0)
        rows.append(own)
    whole = np.concatenate(rows)
    spread = whole.std(axis=0)
    if not np.any(spread > EVEN_ENERGY):
        return [np.full(len(row), 0.5) for row in rows]
    scaled = np.where(
        spread > EVEN_ENERGY,
        (whole - whole.mean(axis=0)) / np.maximum(spread, EVEN_ENERGY),
        0.0,
    )
    ranks = _ranked(scaled @ np.asarray(weights))
    edges = np.cumsum([len(row) for row in rows])[:-1]
    return np.split(ranks, edges)


def rate_energy(tracks):
    for name, target, weights, reach in (
        ("voice_feel", "voice_energy", (1.0, 0.7, 0.7, 0.0), VOICE_LEVEL_DB),
        ("music_feel", "music_energy", (1.0, 0.4, 0.8, 0.4), MUSIC_LEVEL_DB),
    ):
        found, owners = [], []
        for track in tracks:
            feel = getattr(track, name)
            setattr(track, target, np.full(len(feel), 0.5))
            has = track.has_vocal if name == "voice_feel" else track.has_music
            if not has or not len(feel):
                continue
            top = float(np.percentile(feel[:, 0], 95))
            heard = feel[:, 0] > top - 2 * reach
            found.append((feel, heard))
            owners.append((track, heard))
        if not found:
            continue
        ranks = _pooled(found, weights, reach)
        for (track, heard), ranked in zip(owners, ranks, strict=True):
            energy = np.zeros(len(heard))
            energy[heard] = ranked
            setattr(track, target, energy)
