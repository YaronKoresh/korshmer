from dataclasses import dataclass, field, replace

import numpy as np

from korshmer.audio_processing import (
    mashup,
    mashup_harmony,
    mashup_phrases,
    mashup_stanzas,
    mashup_tension,
)
from korshmer.audio_processing.mashup import Answer

CALM, RISE, PEAK = (
    mashup_tension.CALM,
    mashup_tension.RISE,
    mashup_tension.PEAK,
)
MOST_KEY_MOVE = 2
MOST_BED_SHIFT = 3
TUNES = range(-mashup.MOST_VOICE_SHIFT, mashup.MOST_VOICE_SHIFT + 1)
MOVES = range(TUNES[0] - MOST_KEY_MOVE, TUNES[-1] + MOST_KEY_MOVE + 1)
FIT_WORTH = 1.2
CLASH_COST = 14.0
LOUD_OVER_CALM_COST = 1.4
PROMISE_ROOM = 0.15
WEAK_PEAK = 0.3
LONG_HOOK_COST = 0.03
MOST_OVERLAP_BEATS = mashup_stanzas.MOST_OVERLAP_BEATS
TUNE_COST = 0.1
MOST_MUSIC_SHIFT = 2
MUSIC_SHIFT_COST = 0.03
SHORT_VOICE_USES = 3
LEAST_CYCLES = 2
LEAST_ANSWER_FIT = 0.6
HOOK_BARS = 8
ANSWER_REST_BEATS = 3.0
ANSWER_BEATS = (1.0, 7.0)
ANSWER_GAP_BEATS = 0.5
ANSWER_EVERY_BARS = 16
TEASER_BAR = 4


@dataclass
class Desk:
    tracks: list
    players: list
    pieces: list
    bar_beats: int
    fits: dict = field(default_factory=dict)
    starts: dict = field(default_factory=dict)
    known: dict = field(default_factory=dict)
    heard: dict = field(default_factory=dict)

    def bars_fit(self, singer, player):
        key = (singer, player)
        if key not in self.fits:
            self.fits[key] = _bar_fits(self.tracks[singer], self.tracks[player])
        return self.fits[key]

    def places(self, player, bars):
        key = (player, bars)
        if key not in self.starts:
            self.starts[key] = _places(self.tracks[player], bars)
        return self.starts[key]

    def fit(self, turn, player, starts):
        key = (turn, player, len(starts), int(starts[0]))
        if key not in self.known:
            self.known[key] = turn_fits(self, turn, player, starts)
        return self.known[key]


def _bar_fits(singer, player):
    if not mashup_harmony.known(singer, player):
        return None
    notes = singer.notes
    out = []
    for tune in MOVES:
        turned = np.roll(player.chords, player.shift - tune, axis=1)
        out.append(notes @ turned.T)
    return np.asarray(out)


def _places(track, bars):
    most = len(track.played) - bars
    phases = [s.first % mashup.BLOCK_BARS for s in track.sections]
    phase = max(set(phases), key=phases.count) if phases else 0
    even = range(phase, most + 1, mashup.BLOCK_BARS)
    for starts in (even, range(most + 1)):
        found = [n for n in starts if mashup.music_holds(track, n, bars)]
        if found:
            return np.asarray(found, dtype=np.int64)
    return np.zeros(0, dtype=np.int64)


def _windowed(values, starts, bars):
    whole = np.r_[0.0, np.cumsum(values)]
    return (whole[starts + bars] - whole[starts]) / bars


def _blocks(values, first, bars):
    size = mashup_phrases.UNIT_BARS
    out = []
    for low in range(first, first + bars, size):
        heard = values[max(0, low) : max(0, low + size)]
        heard = heard[heard > 0]
        out.append(float(np.mean(heard)) if len(heard) else np.nan)
    return np.asarray(out)


def mismatch(desk, piece, player, starts):
    music = desk.tracks[player].music_energy
    size = mashup_phrases.UNIT_BARS
    energy = desk.tracks[piece.vocal].voice_energy
    costs = []
    for step, wanted in enumerate(_blocks(energy, piece.first, piece.bars)):
        if np.isfinite(wanted):
            far = _windowed(music, starts + step * size, size) - wanted
            costs.append(np.where(far < 0, -LOUD_OVER_CALM_COST * far, far))
    if not costs:
        return np.zeros(len(starts))
    return np.mean(costs, axis=0)


def _plain_fit(singer, turn, music, starts):
    lead = max(0, -turn.first)
    bars = max(1, turn.bars - lead)
    first = turn.first + lead
    return np.asarray(
        [
            mashup.harmony(singer, first, music, int(start) + lead, bars)
            for start in starts
        ]
    )


def turn_fits(desk, turn, player, starts):
    singer = desk.tracks[turn.vocal]
    table = desk.bars_fit(turn.vocal, player)
    bars = np.arange(turn.first, turn.first + turn.bars)
    inside = np.flatnonzero((bars >= 0) & (bars < len(singer.sung)))
    if table is None or not len(inside):
        plain = _plain_fit(singer, turn, desk.tracks[player], starts)
        return np.tile(plain, (len(MOVES), 1))
    rows = bars[inside]
    total = float(singer.notes[rows].sum())
    if total <= 0:
        return np.full((len(MOVES), len(starts)), mashup.GOOD_FIT)
    columns = starts[:, None] + inside[None, :]
    columns = np.minimum(columns, table.shape[2] - 1)
    found = table[:, rows[None, :], columns].sum(axis=2) / total
    return mashup.GOOD_FIT + found - mashup_harmony.REAL_SONG_FIT


def tune_players(tracks, players):
    known = [p for p in players if np.any(tracks[p].chords)]
    if not known:
        return
    home = max(known, key=lambda p: (len(tracks[p].played), -p))

    def key_of(track):
        tones = np.maximum(track.chords, 0.0).mean(axis=0)
        return tones - tones.mean()

    wanted = key_of(tracks[home])
    moved = tracks[home].shift
    for number, track in enumerate(tracks):
        if number not in known:
            track.shift = (track.shift - moved + 5) % 12 - 5
    for player in known:
        own = key_of(tracks[player])
        tracks[player].shift = max(
            range(-MOST_MUSIC_SHIFT, MOST_MUSIC_SHIFT + 1),
            key=lambda step, own=own: (
                mashup._cos(np.roll(own, step), wanted)
                - MUSIC_SHIFT_COST * abs(step)
            ),
        )
    tracks[home].shift = 0


def fit_worth(fits):
    short = np.maximum(0.0, mashup.GOOD_FIT - fits)
    return FIT_WORTH * np.minimum(fits, mashup.GOOD_FIT) - CLASH_COST * short


def _mean(values, otherwise):
    return float(np.mean(values)) if len(values) else otherwise


def hook_of(desk):
    def fit(piece):
        turns = [
            [
                float(desk.fit(turn, player, starts).max())
                for player in desk.players
                for starts in [desk.places(player, turn.bars)]
                if len(starts)
            ]
            for turn in piece.turns
        ]
        return min(max(fits, default=-1.0) for fits in turns)

    def worth(piece):
        long = LONG_HOOK_COST * max(0, piece.bars - HOOK_BARS)
        return min(fit(piece), mashup.GOOD_FIT) + piece.level - long

    peaks = [piece for piece in desk.pieces if piece.peak]
    return max(
        peaks or desk.pieces, key=lambda piece: (worth(piece), -piece.first)
    )


def _phrases_near(desk, singer, energy, longest):
    track = desk.tracks[singer]
    beats = desk.bar_beats
    found = []
    for first, last in track.phrases:
        size = last - first
        if not ANSWER_BEATS[0] <= size <= min(longest, ANSWER_BEATS[1]):
            continue
        bar = int(np.clip(first // beats, 0, len(track.voice_energy) - 1))
        found.append((abs(track.voice_energy[bar] - energy), first, last))
    return sorted(found)


def _gaps(track, part, beats, following):
    limit = part.bars * beats
    if following is not None and following.enter is not None:
        limit += min(0.0, following.enter)
    low = part.vocal_bar * beats
    start, end = low + max(0.0, part.enter), low + part.bars * beats
    sung = [(a, b) for a, b in track.phrases if b > start and a < end]
    edges = [(a[1], b[0]) for a, b in zip(sung[:-1], sung[1:], strict=True)]
    if sung:
        edges.append((sung[-1][1], end))
    return [
        (a - low, min(b - low, limit))
        for a, b in edges
        if min(b - low, limit) - (a - low) >= ANSWER_REST_BEATS
    ]


def _place_in(gap, first, size, beats):
    at = gap[0] + ANSWER_GAP_BEATS
    last = gap[1] - ANSWER_GAP_BEATS - size
    for step in (beats, 1):
        found = at + (first - at) % step
        if found <= last:
            return found
    return None


def _tunes_in(fits, key):
    first = MOVES.index(TUNES[0] - key)
    return fits[first : first + len(TUNES)]


def _tune_of(desk, singer, player, fits):
    if desk.bars_fit(singer, player) is None:
        return None
    if np.ptp(fits) == 0:
        return desk.tracks[singer].shift
    costs = TUNE_COST * np.abs(np.asarray(TUNES, dtype=np.float64))
    return TUNES[int(np.argmax(fits - costs))]


def _answer(desk, part, singer, gap, energy, said):
    beats = desk.bar_beats
    room = gap[1] - gap[0] - 2 * ANSWER_GAP_BEATS
    for _far, first, last in _phrases_near(desk, singer, energy, room):
        at = _place_in(gap, first, last - first, beats)
        if at is None or (singer, first) in said:
            continue
        where = part.music_bar + int(at // beats)
        if where >= len(desk.tracks[part.music].played):
            continue
        bar = int(max(0, first // beats))
        piece = mashup_phrases.Piece(singer, bar, 1, 0.0, 0.0)
        fits = turn_fits(desk, piece, part.music, np.asarray([where]))
        fits = _tunes_in(fits[:, 0], part.key)
        if fits.max() < LEAST_ANSWER_FIT:
            continue
        said.add((singer, first))
        tune = _tune_of(desk, singer, part.music, fits)
        return Answer(singer, first, last - first, at, tune)
    return None


def with_answers(desk, parts):
    said = set()
    out = []
    since = ANSWER_EVERY_BARS
    names = sorted({piece.vocal for piece in desk.pieces})
    turn = 0
    for part, following in zip(parts, [*parts[1:], None], strict=True):
        since += part.bars
        sings = part.vocal is not None and part.enter is not None
        if not sings or part.stage != PEAK or len(names) < 2:
            out.append(part)
            continue
        track = desk.tracks[part.vocal]
        first = max(0, part.vocal_bar)
        energy = _mean(track.voice_energy[first : first + part.bars], 0.5)
        answers = []
        for gap in _gaps(track, part, desk.bar_beats, following):
            if since < ANSWER_EVERY_BARS:
                break
            others = [name for name in names if name != part.vocal]
            for step in range(len(others)):
                singer = others[(turn + step) % len(others)]
                found = _answer(desk, part, singer, gap, energy, said)
                if found is not None:
                    answers.append(found)
                    turn += 1
                    since = part.bars - int(gap[1] // desk.bar_beats)
                    break
        out.append(replace(part, answers=tuple(answers)))
    return out


def _teaser(desk, intro, hook):
    beats = desk.bar_beats
    gap = (TEASER_BAR * beats, (intro.bars - 1) * beats)
    return _answer(desk, intro, hook.vocal, gap, hook.energy, set())


def _without_weak_peaks(pieces):
    top = max((piece.level for piece in pieces if piece.peak), default=0.0)
    return [
        replace(piece, peak=piece.peak and piece.level >= top - WEAK_PEAK)
        for piece in pieces
    ]


def _with_an_arc(parts):
    lands = [
        part.stage == PEAK and (before is None or before.stage != PEAK)
        for before, part in zip([None, *parts[:-1]], parts, strict=True)
    ]
    done = np.cumsum(lands) - lands
    most = max(1, sum(lands) - 1)
    return [
        replace(
            part,
            lift=-mashup.ARC_LIFT_DB * (1.0 - min(1.0, float(turn) / most)),
        )
        for part, turn in zip(parts, done, strict=True)
    ]


def compose(tracks, bar_beats=mashup.BAR_BEATS):
    from korshmer.audio_processing import mashup_scenes

    players = [
        number
        for number, track in enumerate(tracks)
        if track.has_music and not track.vocal_only and np.any(track.played)
    ]
    mashup_phrases.rate_energy(tracks)
    pieces = []
    for number, track in enumerate(tracks):
        pieces += mashup_stanzas.stanzas_of(
            track, mashup_phrases.pieces_of(track, number, bar_beats)
        )
    pieces = mashup_stanzas.with_both_kinds(_without_weak_peaks(pieces))
    if not players or not pieces:
        return []
    tune_players(tracks, players)
    desk = Desk(tracks, players, pieces, bar_beats)
    desk.heard = {p: np.zeros(len(tracks[p].played)) for p in players}
    hook = hook_of(desk)
    parts = mashup_scenes.song_of(desk, mashup.MOST_BARS, hook)
    if not parts:
        return []
    parts = with_answers(desk, _with_an_arc(parts))
    teaser = _teaser(desk, parts[0], hook)
    if teaser is not None:
        parts[0] = replace(parts[0], answers=(teaser,))
    return mashup_tension.flowing(parts)
