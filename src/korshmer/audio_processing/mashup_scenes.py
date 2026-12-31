from dataclasses import dataclass, replace

import numpy as np

from korshmer.audio_processing import mashup, mashup_score, mashup_stanzas
from korshmer.audio_processing.mashup import Part
from korshmer.audio_processing.mashup_tension import CALM, PEAK, RISE

UNIT_BARS = mashup.BLOCK_BARS
RISE_BARS = 8
LONGEST_VERSES = 32
MOST_PEAKS = 2
SHORT_SONG_BARS = 16
NEAR_LEVEL = 0.1
PROMISE_ROOM = 0.15
BRIDGE = "bridge"
INTRO, RELEASE, BREAK, OUTRO = "intro", "release", "break", "outro"
TARGET = {
    INTRO: 0.35,
    CALM: 0.35,
    RISE: 0.5,
    PEAK: 0.95,
    RELEASE: 0.7,
    BREAK: 0.4,
    BRIDGE: 0.3,
    OUTRO: 0.5,
}
KINDS = {CALM: "verse", RISE: "verse", PEAK: "chorus"}
INSIDE, STANZA, LANDING = "inside", "stanza", "landing"
JUMP_COST = {INSIDE: 14.0, STANZA: 10.0, LANDING: 2.5}
TARGET_COST = 2.0
MATCH_COST = 2.4
USED_COST = 0.35
OWN_MUSIC_COST = 0.6
OWN_PLACE_WORTH = 1.0
FAR_CLASH = 0.1
FAR_CLASH_COST = 12.0
SURGE_COST = 2.0
SURGE = 0.3
DROP_WORTH = 0.8
WEAK_DROP_COST = 4.0
LEAST_DROP = 0.6
NEW_BED_COST = 1.5
SAME_BED_JUMP_COST = 3.0
LONG_BED_COST = 1.5
LONG_BED_BARS = 56
NEW_BED_WORTH = 0.8
SAME_SINGER_COST = 0.6
TUNE_COST = 0.1
KEY_COST = 0.6


@dataclass(frozen=True)
class Scene:
    vocal: int
    verses: tuple
    peaks: tuple

    @property
    def bars(self):
        return sum(stanza.bars for stanza in (*self.verses, *self.peaks))


@dataclass(frozen=True)
class Step:
    stage: str
    edge: str = INSIDE
    turn: object = None
    bars: int = UNIT_BARS


@dataclass
class Placed:
    worth: float
    tune: int | None
    key: int
    spots: list


def _runs(stanzas):
    current = []
    for number, stanza in enumerate(stanzas):
        current.append(stanza)
        peaks = sum(one.peak for one in current)
        after = stanzas[number + 1 : number + 2]
        more = after and after[0].peak and peaks < MOST_PEAKS
        if stanza.peak and not more:
            yield current
            current = []
    if current:
        yield current


def _with_a_rise(run):
    peaks = [stanza for stanza in run if stanza.peak]
    verses = [stanza for stanza in run if not stanza.peak]
    if not verses and len(peaks) > 1:
        first = peaks[0]
        if first.level <= max(one.level for one in peaks[1:]) + NEAR_LEVEL:
            return [first], peaks[1:]
    return verses, peaks


def _borrowed(desk, verse):
    peaks = [piece for piece in desk.pieces if piece.peak] or desk.pieces
    strong = [
        piece for piece in peaks if piece.level >= verse.ahead - PROMISE_ROOM
    ]

    def worth(piece):
        late = max(0.0, verse.leave - piece.enter)
        return (piece.vocal == verse.vocal, late <= 1.0, piece.level)

    return max(strong or peaks, key=worth)


def scenes_of(desk):
    out = {}
    for piece in desk.pieces:
        out.setdefault(piece.vocal, []).append(piece)
    for vocal, stanzas in out.items():
        short = sum(stanza.bars for stanza in stanzas) <= SHORT_SONG_BARS
        scenes = []
        for run in _runs(stanzas):
            verses, peaks = _with_a_rise(run)
            while sum(verse.bars for verse in verses) > LONGEST_VERSES:
                first, verses = verses[0], verses[1:]
                scenes.append(Scene(vocal, (first,), (_borrowed(desk, first),)))
            if not verses and short:
                verses = peaks[:1]
            if not peaks:
                peaks = [_borrowed(desk, verses[-1])]
            scenes.append(Scene(vocal, tuple(verses), tuple(peaks)))
        out[vocal] = scenes
    return out


def _units(stanzas, stages, landing):
    out = []
    for stanza in stanzas:
        for number, turn in enumerate(_unit_turns(stanza)):
            edge = STANZA if not number else INSIDE
            if landing and not out:
                edge = LANDING
            out.append(Step(CALM, edge, turn, turn.bars))
    done = 0
    total = sum(step.bars for step in out)
    for number, step in enumerate(out):
        stage = next(name for left, name in stages if total - done > left)
        out[number] = replace(step, stage=stage)
        done += step.bars
    return out


def _unit_turns(stanza):
    for turn in stanza.turns:
        for at in range(0, turn.bars, UNIT_BARS):
            yield replace(
                turn,
                first=turn.first + at,
                bars=min(UNIT_BARS, turn.bars - at),
                middle=None,
            )


def _plain(stage, bars, edge=INSIDE):
    count = bars // UNIT_BARS
    return [Step(stage, edge if not n else INSIDE) for n in range(count)]


def _late(before, after):
    goes_on = (
        before.vocal == after.vocal
        and before.first + before.bars == after.first
    )
    return not goes_on and (
        before.leave - after.enter > mashup_stanzas.MOST_OVERLAP_BEATS
    )


def _sung(verses, peaks, stages):
    out = _units(verses, stages, False)
    if out and _late(out[-1].turn, peaks[0].turns[0]):
        out += _plain(BREAK, mashup.BREAK_BARS)
    return out + _units(peaks, ((-1, PEAK),), True)


def steps_of(scene):
    stages = ((RISE_BARS, CALM), (-1, RISE))
    return [
        *_sung(scene.verses, scene.peaks, stages),
        *_plain(RELEASE, mashup.RELEASE_BARS),
    ]


def shorter_steps(scene):
    stages = ((RISE_BARS, CALM), (-1, RISE))
    yield steps_of(scene)
    if len(scene.verses) > 1 or len(scene.peaks) > 1:
        yield steps_of(Scene(scene.vocal, scene.verses[-1:], scene.peaks[:1]))
    if scene.verses:
        yield _sung(scene.verses[-1:], scene.peaks[:1], stages)
    peak = scene.peaks[0]
    short = replace(peak, turns=peak.turns[:1])
    if peak.vocal == scene.vocal:
        yield _sung((), (peak,), stages)
        yield _sung((), (short,), stages)
        return
    verse = scene.verses[-1]
    yield _sung((replace(verse, turns=verse.turns[-1:]),), (short,), stages)


def _fitting(scene, room, share):
    kept = None
    for steps in shorter_steps(scene):
        bars = sum(step.bars for step in steps) + mashup.BREAK_BARS
        if bars <= room:
            kept = steps
            if bars <= share:
                break
    return kept


def ending_of(hook):
    return [
        *_sung((hook,), (hook,), ((-1, BRIDGE),)),
        *_plain(OUTRO, mashup.OUTRO_BARS),
    ]


def _heard(values, starts, bars):
    whole = np.r_[0.0, np.cumsum(values)]
    first = np.clip(starts, 0, len(values))
    last = np.clip(starts + bars, 0, len(values))
    return (whole[last] - whole[first]) / np.maximum(last - first, 1)


def _surge(energy, starts, bars):
    before = _heard(energy, starts - bars, bars)
    grown = _heard(energy, starts, bars) - before
    return np.where(starts >= bars, grown, 0.0)


def _music_worth(desk, step, player, starts):
    energy = desk.tracks[player].music_energy
    own = _heard(energy, starts, step.bars)
    worth = -TARGET_COST * np.abs(own - TARGET[step.stage])
    worth -= USED_COST * _heard(desk.heard[player], starts, step.bars)
    surge = _surge(energy, starts, step.bars)
    if step.stage != PEAK:
        return worth - SURGE_COST * np.maximum(0.0, surge - SURGE)
    if step.edge == LANDING:
        worth += DROP_WORTH * np.clip(surge, 0.0, 1.0)
        worth -= WEAK_DROP_COST * np.maximum(0.0, LEAST_DROP - own)
    return worth


def _worths(desk, step, player):
    starts = desk.places(player, step.bars)
    if not len(starts):
        return starts, None
    worth = _music_worth(desk, step, player, starts)
    tunes = len(mashup_score.MOVES)
    if step.turn is None:
        return starts, np.tile(worth, (tunes, 1))
    fits = desk.fit(step.turn, player, starts)
    worth = worth + mashup_score.fit_worth(fits)
    short = mashup.GOOD_FIT - FAR_CLASH - fits
    worth = worth - FAR_CLASH_COST * np.maximum(0.0, short)
    worth = worth - MATCH_COST * mashup_score.mismatch(
        desk, step.turn, player, starts
    )
    if player == step.turn.vocal:
        if len(desk.players) > 1:
            worth = worth - OWN_MUSIC_COST
        else:
            worth = worth + OWN_PLACE_WORTH * (starts == step.turn.first)
    return starts, worth


def _known(desk, steps):
    return any(
        desk.bars_fit(step.turn.vocal, player) is not None
        for step in steps
        if step.turn is not None
        for player in desk.players
    )


def _split(move):
    tunes = mashup_score.TUNES
    tune = min(max(move, tunes[0]), tunes[-1])
    return tune, tune - move


def _opening(desk, last, player, starts, running):
    out = np.zeros((len(mashup_score.MOVES), len(starts)))
    if not np.any(desk.heard[player]):
        out += NEW_BED_WORTH
    if last is None:
        return out
    if player != last.music:
        return out - NEW_BED_COST
    keys = np.array([_split(move)[1] for move in mashup_score.MOVES])
    goes_on = (keys == last.key)[:, None] & (
        starts == last.music_bar + last.bars
    )
    tired = LONG_BED_COST * max(0.0, running / LONG_BED_BARS - 1.0)
    return out - np.where(goes_on, tired, SAME_BED_JUMP_COST)


def _move_costs(known):
    if not known:
        return np.array(
            [np.inf if move else 0.0 for move in mashup_score.MOVES]
        )
    out = []
    for move in mashup_score.MOVES:
        tune, key = _split(move)
        out.append(TUNE_COST * abs(tune) + KEY_COST * abs(key))
    return np.asarray(out)


def _too_far(desk, player):
    shift = desk.tracks[player].shift
    return np.array(
        [
            abs(shift + _split(move)[1])
            > max(abs(shift), mashup_score.MOST_BED_SHIFT)
            for move in mashup_score.MOVES
        ]
    )


def placed(desk, steps, last=None, running=0):
    tunes = len(mashup_score.MOVES)
    rows = {
        player: len(desk.tracks[player].played) + 1 for player in desk.players
    }
    trail = []
    value = None
    for number, step in enumerate(steps):
        now, came = {}, {}
        if value is not None:
            tops = np.stack(
                [value[player].max(axis=1) for player in desk.players]
            )
            best = tops.max(axis=0) - JUMP_COST[step.edge]
            owner = tops.argmax(axis=0)
        for player in desk.players:
            now[player] = np.full((tunes, rows[player]), -np.inf)
            came[player] = np.full((tunes, rows[player]), -1)
            starts, worth = _worths(desk, step, player)
            if worth is None:
                continue
            worth = worth * step.bars / RISE_BARS
            worth[_too_far(desk, player)] = -np.inf
            if value is None:
                now[player][:, starts] = worth + _opening(
                    desk, last, player, starts, running
                )
                continue
            before = starts - steps[number - 1].bars
            goes_on = np.where(
                before >= 0, value[player][:, np.maximum(before, 0)], -np.inf
            )
            stays = goes_on >= best[:, None]
            now[player][:, starts] = worth + np.maximum(goes_on, best[:, None])
            came[player][:, starts] = np.where(stays, before, -1)
        heads = None
        if value is not None:
            heads = [
                (
                    desk.players[owner[tune]],
                    int(value[desk.players[owner[tune]]][tune].argmax()),
                )
                for tune in range(tunes)
            ]
        trail.append((came, heads))
        value = now
    tops = np.stack([value[player].max(axis=1) for player in desk.players])
    if not np.isfinite(tops).any():
        return None
    known = _known(desk, steps)
    tune = int(np.argmax(tops.max(axis=0) - _move_costs(known)))
    player = desk.players[int(tops[:, tune].argmax())]
    at = int(value[player][tune].argmax())
    spots = []
    for came, heads in reversed(trail):
        spots.append((player, at))
        before = int(came[player][tune, at])
        if before >= 0:
            at = before
        elif heads is not None:
            player, at = heads[tune]
    bars = sum(step.bars for step in steps)
    sung, key = _split(mashup_score.MOVES[tune])
    return Placed(
        float(tops[:, tune].max()) * RISE_BARS / bars,
        sung if known else None,
        key,
        spots[::-1],
    )


def _part(step, spot, tune, key):
    player, at = spot
    kind = KINDS.get(step.stage, step.stage)
    stage = step.stage if step.stage in KINDS else None
    part = Part(kind, step.bars, player, at, stage=stage, key=key)
    turn = step.turn
    if turn is None:
        return part
    return replace(
        part,
        vocal=turn.vocal,
        vocal_bar=turn.first,
        tune=tune,
        enter=turn.enter,
        leave=turn.leave,
    )


def _goes_on(before, part):
    if before is None or not mashup._follows(before, part, "music"):
        return False
    if (before.kind, before.stage) != (part.kind, part.stage):
        return False
    silent = before.vocal is None and part.vocal is None
    return silent or mashup._follows(before, part, "vocal")


def written(desk, steps, found):
    out = []
    for step, spot in zip(steps, found.spots, strict=True):
        part = _part(step, spot, found.tune, found.key)
        player, at = spot
        desk.heard[player][at : at + step.bars] += 1
        if out and _goes_on(out[-1], part):
            out[-1] = replace(
                out[-1], bars=out[-1].bars + part.bars, leave=part.leave
            )
        else:
            out.append(part)
    return out


def _lead_in(desk, last, first):
    if last is None or mashup._follows(last, first, "music"):
        return []
    at = first.music_bar - mashup.BREAK_BARS
    if not mashup.music_holds(desk.tracks[first.music], at, mashup.BREAK_BARS):
        return []
    return [Part(BREAK, mashup.BREAK_BARS, first.music, at, key=first.key)]


def _bed_bars(parts):
    total = 0
    after = None
    for part in reversed(parts):
        if after is not None and not mashup._follows(part, after, "music"):
            break
        total += part.bars
        after = part
    return total


def _bars(parts):
    return sum(part.bars for part in parts)


def add(desk, parts, steps, found):
    last = parts[-1] if parts else None
    made = written(desk, steps, found)
    return [*parts, *_lead_in(desk, last, made[0]), *made]


def _waiting(desk, scenes, sung):
    for vocal, own in scenes.items():
        short = mashup.is_short_voice(desk.tracks[vocal])
        uses = mashup_score.SHORT_VOICE_USES if short else 1
        if sung.get(vocal, 0) < uses * len(own):
            yield vocal


def _music_left(desk):
    return any(
        np.mean(heard == 0) > 0.5 for heard in desk.heard.values() if len(heard)
    )


def song_of(desk, room, hook):
    scenes = scenes_of(desk)
    end = ending_of(hook)
    room -= sum(step.bars for step in end) + mashup.BREAK_BARS
    short_only = all(mashup.is_short_voice(desk.tracks[v]) for v in scenes)
    parts, sung = [], {}
    while True:
        waiting = list(_waiting(desk, scenes, sung))
        if not waiting:
            few = sum(sung.values()) < mashup_score.LEAST_CYCLES
            if not few and not (short_only and _music_left(desk)):
                break
            waiting = list(scenes)
        best = None
        last = parts[-1] if parts else None
        singer = next(
            (part.vocal for part in reversed(parts) if part.vocal is not None),
            None,
        )
        fresh = [vocal for vocal in waiting if not sung.get(vocal)]
        left = room - _bars(parts)
        if not parts:
            left -= mashup.INTRO_BARS
        share = left / len(fresh) if fresh else left
        for vocal in fresh or waiting:
            scene = scenes[vocal][sung.get(vocal, 0) % len(scenes[vocal])]
            steps = _fitting(scene, left, share)
            if steps is None or (
                not fresh and len(steps) < len(steps_of(scene))
            ):
                continue
            if not parts:
                steps = [*_plain(INTRO, mashup.INTRO_BARS), *steps]
            found = placed(desk, steps, last, _bed_bars(parts))
            if found is None:
                continue
            worth = found.worth - SAME_SINGER_COST * (vocal == singer)
            if best is None or worth > best[0]:
                best = (worth, vocal, steps, found)
        if best is None:
            break
        _worth, vocal, steps, found = best
        parts = add(desk, parts, steps, found)
        sung[vocal] = sung.get(vocal, 0) + 1
    if not parts:
        return []
    found = placed(desk, end, parts[-1], _bed_bars(parts))
    return add(desk, parts, end, found) if found is not None else parts
