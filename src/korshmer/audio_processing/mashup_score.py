import itertools
from dataclasses import dataclass, field, replace

import numpy as np

from korshmer.audio_processing import (
    mashup,
    mashup_harmony,
    mashup_phrases,
    mashup_tension,
)
from korshmer.audio_processing.mashup import Answer, Part

CALM, RISE, PEAK = (
    mashup_tension.CALM,
    mashup_tension.RISE,
    mashup_tension.PEAK,
)
TARGET = {CALM: 0.2, RISE: 0.55, PEAK: 0.9}
TRADE = "trade"
FORMS = ((CALM, RISE, PEAK), (CALM, TRADE, PEAK), (TRADE, PEAK, PEAK))
KIND = {CALM: "verse", RISE: "verse", PEAK: "chorus"}
TUNES = range(-mashup.MOST_VOICE_SHIFT, mashup.MOST_VOICE_SHIFT + 1)
FIT_WORTH = 1.2
CLASH_COST = 4.0
MATCH_COST = 2.2
LOUD_OVER_CALM_COST = 1.4
TARGET_COST = 0.9
SAME_SINGER_COST = 0.5
OWN_MUSIC_COST = 0.9
OWN_PLACE_WORTH = 1.0
USED_MUSIC_COST = 0.35
USED_PIECE_COST = 0.7
UNHEARD_WORTH = 0.5
PLAY_ON_WORTH = 0.45
NEW_MUSIC_WORTH = 0.5
OVERLAP_COST = 0.3
MOST_OVERLAP_BEATS = 1.0
TUNE_COST = 0.1
FAR_KEY_COST = 0.25
MOST_MUSIC_SHIFT = 2
MUSIC_SHIFT_COST = 0.03
SHORT_VOICE_USES = 3
LEAST_CYCLES = 2
MOST_TRADERS = 10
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
    pieces: tuple
    player: int
    start: int
    tunes: tuple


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

    def fit(self, piece, player, starts):
        key = (piece.vocal, piece.first, piece.bars, player, len(starts))
        key = (*key, int(starts[0]))
        if key not in self.known:
            self.known[key] = fit_of(self, piece, player, starts)
        return self.known[key]

    def match(self, piece, player, starts):
        key = ("match", piece.vocal, piece.first, piece.bars, player)
        key = (*key, len(starts), int(starts[0]))
        if key not in self.known:
            self.known[key] = _mismatch(self, piece, player, starts)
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


def _match_of(desk, turns, player, starts):
    at, total = 0, 0.0
    for turn in turns:
        total = total + turn.bars * desk.match(turn, player, starts + at)
        at += turn.bars
    return total / at


def fit_of(desk, piece, player, starts):
    singer = desk.tracks[piece.vocal]
    music = desk.tracks[player]
    table = desk.bars_fit(piece.vocal, player)
    first = max(0, piece.first)
    lead = first - piece.first
    bars = min(piece.bars - lead, len(singer.sung) - first)
    if table is None or bars <= 0:
        found = [
            mashup.harmony(singer, first, music, int(at) + lead, max(1, bars))
            for at in starts
        ]
        return np.asarray(found), np.full(len(starts), None)
    steps = np.arange(bars)
    rows = (first + steps)[None, :]
    columns = starts[:, None] + lead + steps[None, :]
    total = float(singer.notes[first : first + bars].sum())
    if total <= 0:
        own = np.full(len(starts), singer.shift)
        return np.full(len(starts), mashup.GOOD_FIT), own
    found = table[:, rows, columns].sum(axis=2) / total
    costs = TUNE_COST * np.abs(np.asarray(TUNES, dtype=np.float64))
    best = np.argmax(found - costs[:, None], axis=0)
    fits = found[best, np.arange(len(starts))]
    shown = mashup.GOOD_FIT + fits - mashup_harmony.REAL_SONG_FIT
    return shown, np.asarray(TUNES)[best]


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


def _piece_worth(desk, piece, target, before):
    if _overlap(before, piece) > MOST_OVERLAP_BEATS:
        return None
    worth = -TARGET_COST * abs(piece.energy - target)
    worth -= USED_PIECE_COST * desk.uses.get(piece, 0)
    worth -= OVERLAP_COST * _overlap(before, piece)
    if piece.vocal not in desk.songs:
        worth += UNHEARD_WORTH
    if before is not None and before.vocal == piece.vocal and desk.singers > 1:
        worth -= SAME_SINGER_COST
    return worth


def _music_worth(desk, turns, player, starts, target, last, fresh):
    bars = sum(turn.bars for turn in turns)
    track = desk.tracks[player]
    energy = _windowed(track.music_energy, starts, bars)
    worth = -MATCH_COST * _match_of(desk, turns, player, starts)
    worth -= TARGET_COST * np.abs(energy - target)
    used = desk.heard[player]
    worth -= USED_MUSIC_COST * _windowed(used, starts, bars)
    if player in {turn.vocal for turn in turns}:
        if len(desk.players) > 1:
            worth -= OWN_MUSIC_COST
        elif len(turns) == 1:
            worth += OWN_PLACE_WORTH * (starts == turns[0].first)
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


def best_choice(desk, stage, last, fresh, bars_left, pieces=None):
    target = TARGET[stage]
    before = last if last is not None and last.vocal is not None else None
    best = None
    for piece in desk.pieces if pieces is None else pieces:
        if piece.bars > bars_left:
            continue
        worth = _piece_worth(desk, piece, target, before)
        if worth is None:
            continue
        for player in desk.players:
            starts = desk.places(player, piece.bars)
            if not len(starts):
                continue
            fits, tunes = desk.fit(piece, player, starts)
            found = (
                worth
                + _fit_worth(fits)
                + _music_worth(
                    desk, (piece,), player, starts, target, last, fresh
                )
            )
            at = int(np.argmax(found))
            if best is None or found[at] > best.worth:
                best = Choice(
                    float(found[at]),
                    (piece,),
                    player,
                    int(starts[at]),
                    (tunes[at],),
                )
    return best


def _sings(phrases, start, stop):
    sung = sum(max(0.0, min(b, stop) - max(a, start)) for a, b in phrases)
    return sung >= mashup_phrases.LEAST_SUNG * (stop - start)


def halves(desk, piece):
    if piece.middle is None or piece.bars != 2 * mashup_phrases.UNIT_BARS:
        return None
    size = piece.bars // 2
    beats = desk.bar_beats
    middle = (piece.first + size) * beats
    start, stop = piece.first * beats, (piece.first + piece.bars) * beats
    phrases = desk.tracks[piece.vocal].phrases
    if not _sings(phrases, start, middle) or not _sings(phrases, middle, stop):
        return None
    energy = desk.tracks[piece.vocal].voice_energy
    first = max(0, piece.first)
    return (
        replace(
            piece,
            bars=size,
            leave=piece.middle.leave,
            middle=None,
            energy=_mean(energy[first : piece.first + size], piece.energy),
        ),
        replace(
            piece,
            first=piece.first + size,
            bars=size,
            enter=piece.middle.enter,
            middle=None,
            energy=_mean(
                energy[piece.first + size : piece.first + 2 * size],
                piece.energy,
            ),
        ),
    )


def _mean(values, otherwise):
    return float(np.mean(values)) if len(values) else otherwise


def _hands_over(turns):
    return all(
        a.leave - b.enter <= MOST_OVERLAP_BEATS
        for a, b in zip(turns[:-1], turns[1:], strict=True)
    )


def best_trade(desk, last, fresh, bars_left):
    split = {}
    for piece in desk.pieces:
        found = halves(desk, piece)
        if found is not None and desk.uses.get(piece, 0) == 0:
            split[piece] = found
    bars = 4 * mashup_phrases.UNIT_BARS
    if bars > bars_left or len({p.vocal for p in split}) < 2:
        return None
    target = TARGET[RISE]
    before = last if last is not None and last.vocal is not None else None
    best = None
    size = mashup_phrases.UNIT_BARS
    close = sorted(split, key=lambda p: -_piece_worth(desk, p, target, None))
    names = list(dict.fromkeys(piece.vocal for piece in close))
    each = max(1, MOST_TRADERS // len(names))
    close = [
        piece
        for name in names
        for piece in [p for p in close if p.vocal == name][:each]
    ][:MOST_TRADERS]
    for one in close:
        ones = split[one]
        opening = _piece_worth(desk, one, target, before)
        if opening is None:
            continue
        for two in close:
            twos = split[two]
            turns = (ones[0], twos[0], ones[1], twos[1])
            if one.vocal == two.vocal or not _hands_over(turns):
                continue
            worth = opening + _piece_worth(desk, two, target, None)
            for player in desk.players:
                starts = desk.places(player, bars)
                if not len(starts):
                    continue
                fits, tunes = zip(
                    *(
                        desk.fit(turn, player, starts + size * number)
                        for number, turn in enumerate(turns)
                    ),
                    strict=True,
                )
                found = (
                    worth / 2
                    + np.mean([_fit_worth(fit) for fit in fits], axis=0)
                    + _music_worth(
                        desk, turns, player, starts, target, last, fresh
                    )
                )
                at = int(np.argmax(found))
                if best is None or found[at] > best.worth:
                    best = Choice(
                        float(found[at]),
                        turns,
                        player,
                        int(starts[at]),
                        tuple(one_tune[at] for one_tune in tunes),
                    )
                    best_of = (one, two)
    return None if best is None else (best, best_of)


def _written(desk, choice, stage, owners):
    parts = []
    at = choice.start
    for piece, tune in zip(choice.pieces, choice.tunes, strict=True):
        parts.append(
            Part(
                KIND[stage],
                piece.bars,
                choice.player,
                at,
                piece.vocal,
                piece.first,
                tune=None if tune is None else int(tune),
                enter=piece.enter,
                leave=piece.leave,
                stage=stage,
            )
        )
        at += piece.bars
    desk.heard[choice.player][choice.start : at] += 1
    for owner in owners:
        desk.uses[owner] = desk.uses.get(owner, 0) + 1
        desk.songs.add(owner.vocal)
    return parts


def _between(tracks, before, following):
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
    if (new or before.stage == PEAK) and mashup.music_holds(
        tracks[following.music], lead, mashup.BREAK_BARS
    ):
        made.append(Part("break", mashup.BREAK_BARS, following.music, lead))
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
            float(desk.fit(piece, player, starts)[0].max())
            for player in desk.players
            for starts in [desk.places(player, piece.bars)]
            if len(starts)
        ]
        found = min(max(fits, default=-1.0), mashup.GOOD_FIT)
        return found + piece.energy, piece.bars == HOOK_BARS, -piece.first

    return max(desk.pieces, key=worth)


def _wanted(desk, stage):
    waiting = _left(desk)
    if stage == PEAK or not waiting:
        return desk.pieces
    return waiting


def _cycle(desk, form, parts, room):
    made, worths = [], []
    for place, wanted in enumerate(form):
        last = made[-1] if made else parts[-1] if parts else None
        left = room - _bars(parts) - _bars(made)
        fresh = not place or wanted == PEAK
        stage = RISE if wanted == TRADE else wanted
        if wanted == TRADE:
            traded = best_trade(desk, last, fresh, left)
            if traded is None:
                return [], -np.inf
            choice, owners = traded
        else:
            choice = best_choice(
                desk, stage, last, fresh, left, _wanted(desk, stage)
            )
            if choice is None:
                choice = best_choice(desk, stage, last, fresh, left)
            if choice is None:
                continue
            owners = choice.pieces
        worths.append(choice.worth)
        written = _written(desk, choice, stage, owners)
        if not place or (wanted == PEAK and last is not None):
            made += _between(desk.tracks, last, written[0])
        made += written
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
        return []
    final = _written(desk, peak, PEAK, (hook,))
    calm = []
    split = halves(desk, hook)
    quiet = split[0] if split else hook
    found = best_choice(desk, CALM, None, False, quiet.bars, [quiet])
    if found is not None and quiet.leave - hook.enter <= MOST_OVERLAP_BEATS:
        calm = [
            replace(part, kind="bridge", stage=None)
            for part in _written(desk, found, CALM, ())
        ]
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
        fits, tunes = fit_of(desk, piece, part.music, np.asarray([where]))
        if fits[0] < LEAST_ANSWER_FIT:
            continue
        said.add((singer, first))
        tune = None if tunes[0] is None else int(tunes[0])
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
        if not sings or part.stage == CALM or len(names) < 2:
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
        for piece in mashup_phrases.pieces_of(
            track, number, bar_beats, longest
        ):
            first = max(0, piece.first)
            energy = track.voice_energy[first : piece.first + piece.bars]
            heard = energy[energy > 0]
            pieces.append(replace(piece, energy=_mean(heard, 0.0)))
    if not players or not pieces:
        return []
    tune_players(tracks, players)
    desk = Desk(
        tracks, players, pieces, bar_beats, len({p.vocal for p in pieces})
    )
    desk.heard = {p: np.zeros(len(tracks[p].played)) for p in players}
    hook = hook_of(desk)
    room = mashup.MOST_BARS - mashup.INTRO_BARS - mashup.OUTRO_BARS
    body = _song(desk, room - 2 * hook.bars - mashup.RELEASE_BARS)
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
