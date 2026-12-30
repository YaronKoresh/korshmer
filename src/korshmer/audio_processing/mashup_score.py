import itertools
from dataclasses import dataclass, field, replace

import numpy as np

from korshmer.audio_processing import (
    mashup,
    mashup_harmony,
    mashup_phrases,
    mashup_stanzas,
    mashup_tension,
)
from korshmer.audio_processing.mashup import Answer, Part

CALM, RISE, PEAK = (
    mashup_tension.CALM,
    mashup_tension.RISE,
    mashup_tension.PEAK,
)
TARGET = {CALM: 0.2, RISE: 0.55, PEAK: 0.9}
VERSE = "verse"
FORMS = ((VERSE, PEAK), (VERSE, VERSE, PEAK), (VERSE, PEAK, PEAK))
VERSE_ENERGY = 0.35
RISE_BARS = 8
TUNES = range(-mashup.MOST_VOICE_SHIFT, mashup.MOST_VOICE_SHIFT + 1)
FIT_WORTH = 1.2
CLASH_COST = 14.0
MATCH_COST = 2.2
LOUD_OVER_CALM_COST = 1.4
TARGET_COST = 0.9
SAME_SINGER_COST = 0.5
OWN_MUSIC_COST = 0.9
OWN_PLACE_WORTH = 1.0
USED_MUSIC_COST = 0.35
USED_PIECE_COST = 0.7
UNHEARD_WORTH = 1.0
UNHEARD_BARS = 32
LESS_THAN_PROMISED_COST = 3.0
PROMISE_ROOM = 0.15
WEAK_PEAK = 0.3
LONG_HOOK_COST = 0.03
NEW_PLACE_COST = 0.15
PLAY_ON_WORTH = 0.45
NEW_MUSIC_WORTH = 0.5
OVERLAP_COST = 0.3
MOST_OVERLAP_BEATS = mashup_stanzas.MOST_OVERLAP_BEATS
TUNE_COST = 0.1
FAR_KEY_COST = 0.25
MOST_MUSIC_SHIFT = 2
MUSIC_SHIFT_COST = 0.03
SHORT_VOICE_USES = 3
LEAST_CYCLES = 2
SAME_FORM_COST = 0.25
LEAST_ANSWER_FIT = 0.6
HOOK_BARS = 8
ANSWER_REST_BEATS = 3.0
ANSWER_BEATS = (1.0, 7.0)
ANSWER_GAP_BEATS = 0.5
ANSWER_EVERY_BARS = 8
TEASER_BAR = 4


@dataclass
class Choice:
    worth: float
    piece: mashup_stanzas.Stanza
    player: int
    start: int
    tune: int | None


@dataclass
class Fit:
    worth: np.ndarray
    lowest: np.ndarray
    tunes: np.ndarray


@dataclass
class Desk:
    tracks: list
    players: list
    pieces: list
    bar_beats: int
    singers: int
    fits: dict = field(default_factory=dict)
    starts: dict = field(default_factory=dict)
    known: dict = field(default_factory=dict)
    uses: dict = field(default_factory=dict)
    heard: dict = field(default_factory=dict)
    songs: set = field(default_factory=set)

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

    def fit(self, piece, player, starts, tune=None):
        key = (piece, player, len(starts), int(starts[0]), tune)
        if key not in self.known:
            self.known[key] = fit_of(self, piece, player, starts, tune)
        return self.known[key]

    def match(self, piece, player, starts):
        key = ("match", piece, player, len(starts), int(starts[0]))
        if key not in self.known:
            self.known[key] = _match_of(self, piece, player, starts)
        return self.known[key]


def _bar_fits(singer, player):
    if not mashup_harmony.known(singer, player):
        return None
    notes = singer.notes
    out = []
    for tune in TUNES:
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


def _mismatch(desk, piece, player, starts):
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


def _match_of(desk, piece, player, starts):
    at, total = 0, 0.0
    for turn in mashup_stanzas.turns_of(piece):
        total = total + turn.bars * _mismatch(desk, turn, player, starts + at)
        at += turn.bars
    return total / at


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


def _turn_fits(desk, turn, player, starts):
    singer = desk.tracks[turn.vocal]
    table = desk.bars_fit(turn.vocal, player)
    bars = np.arange(turn.first, turn.first + turn.bars)
    inside = np.flatnonzero((bars >= 0) & (bars < len(singer.sung)))
    if table is None or not len(inside):
        plain = _plain_fit(singer, turn, desk.tracks[player], starts)
        return np.tile(plain, (len(TUNES), 1)), False
    rows = bars[inside]
    total = float(singer.notes[rows].sum())
    if total <= 0:
        return np.full((len(TUNES), len(starts)), mashup.GOOD_FIT), False
    columns = starts[:, None] + inside[None, :]
    columns = np.minimum(columns, table.shape[2] - 1)
    found = table[:, rows[None, :], columns].sum(axis=2) / total
    return mashup.GOOD_FIT + found - mashup_harmony.REAL_SONG_FIT, True


def fit_of(desk, piece, player, starts, tune=None):
    turns = mashup_stanzas.steps_of(piece)
    at = 0
    worth, lowest, known = 0.0, np.inf, False
    for turn in turns:
        fits, heard = _turn_fits(desk, turn, player, starts + at)
        worth = worth + turn.bars * _fit_worth(fits)
        lowest = np.minimum(lowest, fits)
        known = known or heard
        at += turn.bars
    worth = worth / at
    if not known:
        own = desk.tracks[piece.vocal].shift if tune is None else tune
        sung = desk.bars_fit(piece.vocal, player) is not None
        tunes = np.full(len(starts), own if sung or tune is not None else None)
        return Fit(worth[0], lowest[0], tunes)
    costs = TUNE_COST * np.abs(np.asarray(TUNES, dtype=np.float64))
    if tune is None:
        best = np.argmax(worth - costs[:, None], axis=0)
    else:
        best = np.full(len(starts), TUNES.index(tune))
    each = np.arange(len(starts))
    return Fit(worth[best, each], lowest[best, each], np.asarray(TUNES)[best])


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


def _overlap(before, piece):
    if before is None or before.leave is None:
        return 0.0
    if _goes_on(before, piece):
        return 0.0
    return max(0.0, before.leave - piece.enter)


def _goes_on(before, piece):
    return (
        before.vocal == piece.vocal
        and before.vocal_bar + before.bars == piece.first
    )


def _piece_worth(desk, piece, target, before, ahead, singer):
    if _overlap(before, piece) > MOST_OVERLAP_BEATS:
        return None
    worth = -TARGET_COST * abs(piece.energy - target)
    worth -= USED_PIECE_COST * desk.uses.get(piece, 0)
    worth -= OVERLAP_COST * _overlap(before, piece)
    worth -= LESS_THAN_PROMISED_COST * max(0.0, ahead - piece.level)
    if piece.vocal not in desk.songs:
        worth += UNHEARD_WORTH
    if singer == piece.vocal and desk.singers > 1:
        worth -= SAME_SINGER_COST
    return worth


def _music_worth(desk, piece, player, starts, target, last, fresh):
    track = desk.tracks[player]
    energy = _windowed(track.music_energy, starts, piece.bars)
    worth = -MATCH_COST * desk.match(piece, player, starts)
    worth -= TARGET_COST * np.abs(energy - target)
    used = desk.heard[player]
    worth -= USED_MUSIC_COST * _windowed(used, starts, piece.bars)
    if player == piece.vocal:
        if len(desk.players) > 1:
            worth -= OWN_MUSIC_COST
        else:
            worth += OWN_PLACE_WORTH * (starts == piece.first)
    if last is not None:
        same = player == last.music
        if fresh:
            worth += NEW_MUSIC_WORTH * (not same)
        else:
            worth += PLAY_ON_WORTH * (
                same & (starts == last.music_bar + last.bars)
            )
            worth -= FAR_KEY_COST * (not same)
    return worth


def _fit_worth(fits):
    short = np.maximum(0.0, mashup.GOOD_FIT - fits)
    return FIT_WORTH * np.minimum(fits, mashup.GOOD_FIT) - CLASH_COST * short


def _best_place(desk, piece, target, last, fresh, tune=None):
    best = None
    for player in desk.players:
        starts = desk.places(player, piece.bars)
        if not len(starts):
            continue
        fit = desk.fit(piece, player, starts, tune)
        found = fit.worth + _music_worth(
            desk, piece, player, starts, target, last, fresh
        )
        at = int(np.argmax(found))
        if best is None or found[at] > best.worth:
            best = Choice(
                float(found[at]),
                piece,
                player,
                int(starts[at]),
                None if fit.tunes[at] is None else int(fit.tunes[at]),
            )
    return best


def _in_chunks(desk, piece, target, last, fresh, tune):
    out = []
    for turn in mashup_stanzas.steps_of(piece):
        chunk = replace(piece, turns=(turn,))
        found = _best_place(
            desk,
            chunk,
            target,
            _placed(out[-1]) if out else last,
            fresh and not out,
            tune,
        )
        if found is None:
            return []
        out.append(found)
    return out


def _placed(choice):
    return Part(
        VERSE,
        choice.piece.bars,
        choice.player,
        choice.start,
        choice.piece.vocal,
        choice.piece.first,
    )


def _worth_of(choices):
    moves = sum(
        not mashup._follows(_placed(a), _placed(b), "music")
        for a, b in zip(choices[:-1], choices[1:], strict=True)
    )
    sizes = [choice.piece.bars for choice in choices]
    found = np.average([choice.worth for choice in choices], weights=sizes)
    return float(found) - NEW_PLACE_COST * moves


def places_for(desk, piece, target, last, fresh):
    whole = _best_place(desk, piece, target, last, fresh)
    options = [] if whole is None else [[whole]]
    if len(mashup_stanzas.steps_of(piece)) > 1:
        options += [
            found
            for tune in TUNES
            for found in [_in_chunks(desk, piece, target, last, fresh, tune)]
            if found
        ]
    return max(options, key=_worth_of, default=[])


def best_choice(desk, stage, last, fresh, bars_left, pieces, ahead=0.0):
    target = TARGET.get(stage, VERSE_ENERGY)
    sings = last is not None and last.vocal is not None
    before = last if sings and last.stage != PEAK else None
    best = None
    for piece in pieces:
        if piece.bars > bars_left:
            continue
        worth = _piece_worth(
            desk, piece, target, before, ahead, last.vocal if sings else None
        )
        if worth is None:
            continue
        found = places_for(desk, piece, target, last, fresh)
        if not found:
            continue
        worth += _worth_of(found)
        if best is None or worth > best[0]:
            best = (worth, piece, found)
    return best


def _mean(values, otherwise):
    return float(np.mean(values)) if len(values) else otherwise


def _stages_in(bars, stage, lands):
    if stage != VERSE:
        return [(bars, stage)]
    if not lands:
        return [(bars, CALM)]
    calm = max(0, bars - RISE_BARS)
    return [(calm, CALM), (bars - calm, RISE)] if calm else [(bars, RISE)]


def _spans(choices):
    for choice in choices:
        at = choice.start
        for turn in mashup_stanzas.spans_of(choice.piece):
            yield choice, turn, at
            at += turn.bars


def _written(desk, choices, stage, owner=None, lands=False):
    bars = sum(choice.piece.bars for choice in choices)
    marks = _stages_in(bars, stage, lands)
    parts = []
    done = 0
    for choice, turn, at in _spans(choices):
        inside = 0
        while inside < turn.bars:
            edges = itertools.accumulate(size for size, _name in marks)
            left, name = next(
                (edge - done, name)
                for edge, (_size, name) in zip(edges, marks, strict=True)
                if edge > done
            )
            size = min(left, turn.bars - inside)
            parts.append(
                Part(
                    "chorus" if name == PEAK else "verse",
                    size,
                    choice.player,
                    at + inside,
                    turn.vocal,
                    turn.first + inside,
                    tune=choice.tune,
                    enter=turn.enter,
                    leave=turn.leave,
                    stage=name,
                )
            )
            inside += size
            done += size
        desk.heard[choice.player][at : at + turn.bars] += 1
    if owner is not None:
        desk.uses[owner] = desk.uses.get(owner, 0) + 1
        desk.songs.add(owner.vocal)
    return parts


def _between(tracks, before, following, apart=False):
    if before is None:
        return []
    made = []
    if before.stage == PEAK:
        made += [
            replace(part, stage=None)
            for part in mashup._release_after(before, tracks)
        ]
    lead = following.music_bar - mashup.BREAK_BARS
    new = following.music != before.music
    if (new or apart or before.stage == PEAK) and mashup.music_holds(
        tracks[following.music], lead, mashup.BREAK_BARS
    ):
        made.append(Part("break", mashup.BREAK_BARS, following.music, lead))
    if not made and (apart or before.stage == PEAK):
        bars = min(mashup.BREAK_BARS, before.bars)
        again = before.music_bar + before.bars - bars
        made.append(Part("break", bars, before.music, again))
    return made


def _bars(parts):
    return sum(part.bars for part in parts)


def _left(desk):
    out = []
    for piece in desk.pieces:
        track = desk.tracks[piece.vocal]
        short = mashup.is_short_voice(track)
        if desk.uses.get(piece, 0) < (SHORT_VOICE_USES if short else 1):
            out.append(piece)
    return out


def _music_left(desk):
    return any(
        np.mean(desk.heard[player] == 0) > 0.5
        for player in desk.players
        if len(desk.heard[player])
    )


def hook_of(desk):
    def worth(piece):
        fits = [
            float(desk.fit(piece, player, starts).lowest.max())
            for player in desk.players
            for starts in [desk.places(player, piece.bars)]
            if len(starts)
        ]
        found = min(max(fits, default=-1.0), mashup.GOOD_FIT)
        long = LONG_HOOK_COST * max(0, piece.bars - HOOK_BARS)
        return found + piece.level - long, -piece.first

    return max(_peaks(desk) or desk.pieces, key=worth)


def _peaks(desk):
    return [piece for piece in desk.pieces if piece.peak]


def _unheard_first(desk, pieces, bars_left):
    unheard = {p.vocal for p in desk.pieces} - desk.songs
    if len(unheard) * UNHEARD_BARS < bars_left:
        return pieces
    return [p for p in pieces if p.vocal in unheard] or pieces


def _pools(desk, wanted, lands, ahead, bars_left):
    waiting = _left(desk)
    if wanted == PEAK:
        peaks = _peaks(desk) or desk.pieces
        strong = [p for p in peaks if p.level >= ahead - PROMISE_ROOM] or peaks
        fresh = [piece for piece in strong if piece in waiting]
        return [_unheard_first(desk, fresh, bars_left), strong, peaks]
    verses = [piece for piece in desk.pieces if not piece.peak]
    verses = [p for p in verses if lands or not p.leads] or (
        verses if lands else []
    )
    fresh = [piece for piece in verses if piece in waiting]
    pools = [_unheard_first(desk, fresh, bars_left)]
    if lands:
        pools += [verses, desk.pieces]
    return pools


def _next(desk, wanted, last, fresh, bars_left, lands, ahead):
    pools = _pools(desk, wanted, lands, ahead, bars_left)
    for before in (last, None) if last is not None else (None,):
        for pool in pools:
            found = best_choice(
                desk, wanted, before, fresh, bars_left, pool, ahead
            )
            if found is not None:
                return found, before is None
    return None, False


def _cycle(desk, form, parts, room):
    made, worths = [], []
    ahead = 0.0
    for place, wanted in enumerate(form):
        last = made[-1] if made else parts[-1] if parts else None
        left = room - _bars(parts) - _bars(made)
        lands = form[place + 1 : place + 2] == (PEAK,)
        found, apart = _next(
            desk, wanted, last, not place or wanted == PEAK, left, lands, ahead
        )
        if found is None:
            return [], -np.inf
        worth, owner, choices = found
        worths.append(worth)
        written = _written(desk, choices, wanted, owner, lands)
        if last is not None and (not place or last.stage == PEAK or apart):
            made += _between(desk.tracks, last, written[0], apart)
        made += written
        ahead = owner.ahead if owner.leads else owner.last
    return made, float(np.mean(worths)) if worths else -np.inf


def _tried(desk):
    return replace(
        desk,
        uses=dict(desk.uses),
        songs=set(desk.songs),
        heard={player: used.copy() for player, used in desk.heard.items()},
    )


def _song(desk, room):
    parts = []
    before = None
    short_only = all(
        mashup.is_short_voice(desk.tracks[piece.vocal]) for piece in desk.pieces
    )
    for number in itertools.count():
        unsaid = _left(desk) or (short_only and _music_left(desk))
        if number >= LEAST_CYCLES and not unsaid:
            return parts
        best = None
        for form in FORMS:
            trial = _tried(desk)
            made, worth = _cycle(trial, form, parts, room)
            worth -= SAME_FORM_COST * (form == before)
            if not made or _bars(parts) + _bars(made) > room:
                continue
            if best is None or worth > best[0]:
                best = (worth, form, made, trial)
        if best is None:
            return parts
        _worth, before, made, trial = best
        desk.uses, desk.songs, desk.heard = trial.uses, trial.songs, trial.heard
        parts += made


def _ending(desk, parts, hook):
    last = parts[-1]
    peak = best_choice(desk, PEAK, last, True, hook.bars, [hook])
    if peak is None:
        peak = best_choice(desk, PEAK, None, True, hook.bars, [hook])
    if peak is None:
        return []
    final = _written(desk, peak[-1], PEAK, hook)
    calm = []
    found = best_choice(desk, CALM, None, False, hook.bars, [hook])
    if found is not None:
        calm = [
            replace(part, kind="bridge", stage=None)
            for part in _written(desk, found[-1], CALM)
        ]
        if hook.leave - hook.enter > MOST_OVERLAP_BEATS:
            calm += _between(desk.tracks, calm[-1], final[0], True)
    lead = [
        replace(part, stage=None)
        for part in mashup._release_after(last, desk.tracks)
    ]
    return [*lead, *calm, *final]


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
        fit = fit_of(desk, piece, part.music, np.asarray([where]))
        if fit.lowest[0] < LEAST_ANSWER_FIT:
            continue
        said.add((singer, first))
        tune = None if fit.tunes[0] is None else int(fit.tunes[0])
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


def compose(tracks, bar_beats=mashup.BAR_BEATS):
    players = [
        number
        for number, track in enumerate(tracks)
        if track.has_music and not track.vocal_only and np.any(track.played)
    ]
    mashup_phrases.rate_energy(tracks)
    longest = max(
        (
            size
            for size in mashup_phrases.SIZES
            if any(len(_places(tracks[p], size)) for p in players)
        ),
        default=0,
    )
    pieces = []
    for number, track in enumerate(tracks):
        pieces += mashup_stanzas.stanzas_of(
            track,
            mashup_phrases.pieces_of(track, number, bar_beats, longest),
        )
    pieces = mashup_stanzas.with_both_kinds(_without_weak_peaks(pieces))
    if not players or not pieces:
        return []
    tune_players(tracks, players)
    desk = Desk(
        tracks, players, pieces, bar_beats, len({p.vocal for p in pieces})
    )
    desk.heard = {p: np.zeros(len(tracks[p].played)) for p in players}
    hook = hook_of(desk)
    room = mashup.MOST_BARS - mashup.INTRO_BARS - mashup.OUTRO_BARS
    spare = 2 * hook.bars + mashup.RELEASE_BARS + mashup.BREAK_BARS
    body = _song(desk, room - spare)
    if not body:
        return []
    body += _ending(desk, body, hook)
    peaks = [n for n, part in enumerate(body) if part.stage == PEAK]
    done = np.searchsorted(peaks, np.arange(len(body)))
    most = max(1, len(peaks) - 1)
    body = [
        replace(
            part,
            lift=-mashup.ARC_LIFT_DB * (1.0 - min(1.0, float(turn) / most)),
        )
        for part, turn in zip(body, done, strict=True)
    ]
    body = with_answers(desk, body)
    head, tail = body[0], body[-1]
    intro = head.music_bar - mashup.INTRO_BARS
    if not mashup.music_holds(tracks[head.music], intro, mashup.INTRO_BARS):
        intro = head.music_bar
    outro = tail.music_bar + tail.bars
    if not mashup.music_holds(tracks[tail.music], outro, mashup.OUTRO_BARS):
        outro = tail.music_bar
    opening = Part(
        "intro", mashup.INTRO_BARS, head.music, intro, lift=head.lift
    )
    teaser = _teaser(desk, opening, hook)
    if teaser is not None:
        opening = replace(opening, answers=(teaser,))
    return mashup_tension.flowing(
        [opening, *body, Part("outro", mashup.OUTRO_BARS, tail.music, outro)]
    )
