from dataclasses import dataclass, replace

import numpy as np

NEAR_BARS = 8
SOON_BARS = 4
MOST_GAP_BARS = 2
MOST_OVERLAP_BEATS = 1.0
LONGEST_BARS = 24
USUAL_BARS = 16
SHORTEST_BARS = 8
UP = 0.15
VOICE_UP = 0.2
LEAST_UP = 0.1
MUSIC_UP = 0.25
DOWN = -0.15
VOICE_DOWN = -0.2
NEAR_TOP = 0.1


@dataclass(frozen=True)
class Stanza:
    vocal: int
    turns: tuple
    level: float = 0.5
    ahead: float = 0.0
    leads: bool = False
    peak: bool = False
    energy: float = 0.5
    last: float = 0.5

    @property
    def first(self):
        return self.turns[0].first

    @property
    def bars(self):
        return sum(turn.bars for turn in self.turns)

    @property
    def enter(self):
        return self.turns[0].enter

    @property
    def leave(self):
        return self.turns[-1].leave


def turns_of(piece):
    return piece.turns if isinstance(piece, Stanza) else (piece,)


def steps_of(piece):
    out = []
    for turn in turns_of(piece):
        for at in range(0, turn.bars, NEAR_BARS):
            bars = min(NEAR_BARS, turn.bars - at)
            out.append(replace(turn, first=turn.first + at, bars=bars))
    return tuple(out)


def _heard(values, first, last):
    inside = values[max(0, first) : max(0, last)]
    inside = inside[inside > 0]
    return float(np.mean(inside)) if len(inside) else 0.0


def _end(piece):
    return piece.first + piece.bars


def _change(track, piece, following):
    stop = _end(piece)
    start = max(piece.first, stop - NEAR_BARS)
    after = stop
    sings = following is not None and following.first - stop <= SOON_BARS
    if sings:
        after = following.first
    voice = None
    if sings:
        voice = _heard(track.voice_energy, after, after + NEAR_BARS)
        voice -= _heard(track.voice_energy, start, stop)
    music = None
    if track.has_music:
        music = _heard(track.music_energy, after, after + NEAR_BARS)
        music -= _heard(track.music_energy, start, stop)
    return voice, music


def _goes_up(voice, music):
    if voice is None:
        return music is not None and music >= MUSIC_UP
    both = voice if music is None else (voice + music) / 2
    return both >= UP or (voice >= VOICE_UP and both >= LEAST_UP)


def _goes_down(voice, music):
    if voice is None:
        return False
    both = voice if music is None else (voice + music) / 2
    return both <= DOWN or voice <= VOICE_DOWN


def _apart(before, following):
    gap = following.first - _end(before)
    if gap > MOST_GAP_BARS:
        return True
    return gap > 0 and before.leave - following.enter > MOST_OVERLAP_BEATS


def _level(track, first, last):
    voice = _heard(track.voice_energy, first, last)
    if not track.has_music:
        return voice
    return (voice + _heard(track.music_energy, first, last)) / 2


def _parted(turns):
    turns = list(turns)
    while sum(turn.bars for turn in turns) > LONGEST_BARS:
        ends = np.cumsum([turn.bars for turn in turns])
        left = ends[-1] - ends
        fits = [
            at
            for at in range(len(turns) - 1)
            if ends[at] >= SHORTEST_BARS and left[at] >= SHORTEST_BARS
        ]
        if not fits:
            break
        cut = min(fits, key=lambda at: abs(ends[at] - USUAL_BARS))
        yield tuple(turns[: cut + 1])
        turns = turns[cut + 1 :]
    yield tuple(turns)


def stanzas_of(track, pieces):
    if not pieces:
        return []
    groups, current, lifted = [], [], False
    for piece, following in zip(pieces, [*pieces[1:], None], strict=True):
        current.append(piece)
        change = _change(track, piece, following)
        up = _goes_up(*change)
        if (
            following is not None
            and not up
            and not _goes_down(*change)
            and not _apart(piece, following)
        ):
            continue
        ahead = _end(piece)
        if following is not None and following.first - ahead <= SOON_BARS:
            ahead = following.first
        parts = list(_parted(current))
        for number, turns in enumerate(parts):
            ends = number == len(parts) - 1
            groups.append((turns, up and ends, ahead, lifted))
        current, lifted = [], up and following is not None
    out = []
    for turns, leads, ahead, reached in groups:
        first, last = turns[0].first, _end(turns[-1])
        coming = _level(track, ahead, ahead + NEAR_BARS) if leads else 0.0
        out.append(
            Stanza(
                turns[0].vocal,
                turns,
                _level(track, first, last),
                coming,
                leads,
                reached,
                _heard(track.voice_energy, first, last),
                _heard(track.voice_energy, max(first, last - NEAR_BARS), last),
            )
        )
    top = max((stanza.level for stanza in out), default=0.0)
    return [
        replace(
            stanza,
            peak=not stanza.leads
            and (stanza.peak or stanza.level >= top - NEAR_TOP),
        )
        for stanza in out
    ]


def with_both_kinds(stanzas):
    peaks = [stanza for stanza in stanzas if stanza.peak]
    verses = [stanza for stanza in stanzas if not stanza.peak]
    if len(stanzas) < 2 or (peaks and verses):
        return stanzas
    middle = float(np.median([stanza.level for stanza in stanzas]))
    levels = [stanza.level for stanza in stanzas]
    if max(levels) - min(levels) < NEAR_TOP:
        middle = -1.0 if peaks else max(levels) - NEAR_TOP
    return [
        replace(stanza, peak=stanza.level >= middle, leads=False)
        for stanza in stanzas
    ]


def spans_of(stanza):
    out = []
    for turn in stanza.turns:
        if out and _end(out[-1]) == turn.first:
            out[-1] = replace(
                out[-1], bars=out[-1].bars + turn.bars, leave=turn.leave
            )
        else:
            out.append(replace(turn, middle=None))
    return out
