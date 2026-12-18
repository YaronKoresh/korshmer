import logging
import math
import random
from dataclasses import dataclass, replace

import pretty_midi

from korshmer.constants import NOTE_NAMES, SCALES
from korshmer.key_finding import find_key, midi_notes
from korshmer.midi_generation import song_match
from korshmer.midi_generation.sung_lead import (
    MIN_SUNG_NOTE_S,
    SUNG_LEAD_NAME,
    SUNG_PROGRAM,
)

logger = logging.getLogger(__name__)

REMIX_ROLES = ("drums", "bass", "chords", "pad")
REMIX_LEAD_ROLE = "counter"
LAYER_MODE = "Layer over editor"
DEFAULT_KEY = ("C", "Major")
GOOD_FIT = 0.5
MOST_AVOIDED = 0.15
CHANGE_EVERY = (1, 2, 2)
ROOT_MOVES = {0: 0.3, 1: 0.6, 2: 0.7, 3: 1.0, 4: 1.0, 5: 0.7, 6: 0.6}
NEW_SONG_MODE = "New song"
SPOKEN_ROLES = ("drums", "bass", "chords", "pad", "melody")
HELD_NOTE_S = 0.4
MOST_HELD_SHARE = 0.25
WIDEST_SPOKEN_RANGE = 8
RANGE_EDGES = (0.1, 0.9)


@dataclass(frozen=True)
class RemixHarmony:
    root: str
    scale: str
    bpm: float
    composition: object = None
    options: object = None

    @property
    def key(self):
        return f"{self.root} {self.scale}"

    @property
    def pitches(self):
        tonic = NOTE_NAMES.index(self.root)
        return frozenset((tonic + step) % 12 for step in SCALES[self.scale])


def detected_key(pm):
    notes = midi_notes(pm) if pm is not None else []
    if notes:
        try:
            root_idx, scale = find_key(notes)
            if scale in SCALES:
                return NOTE_NAMES[root_idx], scale
        except Exception as e:
            logger.debug("Key detection fallback: %s", e)
    return DEFAULT_KEY


def remix_options(choice, plan, root, scale, bpm, tracks, grid_offset):
    from korshmer.midi_generation import ComposeOptions

    roles = REMIX_ROLES + (REMIX_LEAD_ROLE,) if choice.lead else REMIX_ROLES
    return ComposeOptions(
        root=root,
        scale=scale,
        bpm=bpm,
        style=choice.style,
        roles=roles,
        mode=LAYER_MODE,
        existing_tracks=tracks,
        grid_offset=grid_offset,
        skip_empty_edges=plan is None,
    )


def _spread(notes, total):
    heard, edges = 0.0, []
    for note in sorted(notes, key=lambda n: n.pitch):
        heard += (note.end - note.start) / total
        if len(edges) < len(RANGE_EDGES) and heard >= RANGE_EDGES[len(edges)]:
            edges.append(note.pitch)
        if len(edges) == 1 and heard >= RANGE_EDGES[1]:
            edges.append(note.pitch)
    return edges[-1] - edges[0] if edges else 0


def is_spoken(existing):
    notes = song_match.find_lead(existing) if existing is not None else []
    total = sum(n.end - n.start for n in notes)
    if total <= 0:
        return False
    held = sum(n.end - n.start for n in notes if n.end - n.start >= HELD_NOTE_S)
    if held / total >= MOST_HELD_SHARE:
        return False
    return _spread(notes, total) <= WIDEST_SPOKEN_RANGE


def spoken_backing(options, existing):
    from korshmer.midi_generation import compose
    from korshmer.midi_generation.composer import _grid_offset

    bar = 240.0 / options.bpm
    offset = _grid_offset(options, existing, options.bpm)
    placed = song_match.shift_song(existing, offset)
    if options.skip_empty_edges:
        first, last = song_match.occupied_bars(placed, options.bpm)
    else:
        first, last = 0, song_match.bar_count(placed, options.bpm)
    extra = tuple(r for r in options.roles if r not in SPOKEN_ROLES)
    composition = compose(
        replace(
            options,
            mode=NEW_SONG_MODE,
            bars=max(1, last - first),
            roles=SPOKEN_ROLES + extra,
            progression=None,
        )
    )
    move = first * bar + offset
    moved = set()
    for inst in (*composition.instruments, *composition.tracks):
        for event in (*inst.notes, *inst.control_changes, *inst.pitch_bends):
            if id(event) in moved:
                continue
            moved.add(id(event))
            if hasattr(event, "time"):
                event.time += move
            else:
                event.start += move
                event.end += move
    composition.start_bar = first
    composition.bar_chords = [None] * first + list(composition.bar_chords)
    composition.grid_offset = offset
    return composition


def compose_backing(options, existing):
    from korshmer.midi_generation import compose

    if is_spoken(existing):
        return spoken_backing(options, existing)
    return compose(options, existing=existing)


def placed_lead(notes, shift, window_start=0.0, window_end=math.inf):
    lead = pretty_midi.Instrument(program=SUNG_PROGRAM, name=SUNG_LEAD_NAME)
    for start, end, pitch, velocity in notes:
        start, end = max(start, window_start), min(end, window_end)
        if end - start < MIN_SUNG_NOTE_S:
            continue
        lead.notes.append(
            pretty_midi.Note(
                int(velocity), int(pitch), start + shift, end + shift
            )
        )
    lead.notes.sort(key=lambda note: (note.start, note.pitch))
    return lead


def with_placed_lead(existing, lead):
    if song_match.has_vocal_lead(existing):
        return existing
    if len(lead.notes) < song_match.LEAD_MIN_NOTES:
        return existing
    existing.instruments.append(lead)
    return existing


def _triad(root, intervals, degree):
    size = len(intervals)
    return [
        (root + intervals[(degree + step) % size]) % 12 for step in (0, 2, 4)
    ]


def _usable_degrees(root, intervals):
    """Major and minor triads of the scale; diminished ones sound unsettled."""
    return [
        degree
        for degree in range(len(intervals))
        if (lambda t: (t[2] - t[0]) % 12 == 7)(_triad(root, intervals, degree))
    ]


def _fit(weights, triad):
    total = sum(weights)
    if total < song_match.MIN_BAR_WEIGHT:
        return None
    held = sum(weights[pc] for pc in triad) / total
    avoided = sum(weights[(pc + 1) % 12] for pc in triad) / total
    return held, avoided


def _pick_chord(weights, group, root, intervals, degrees, before, rng):
    """A chord that holds most of what is sung in every bar it covers;
    None when no chord fits all of them."""
    previous = before[-1] if before else None
    choices = []
    for degree in degrees:
        triad = _triad(root, intervals, degree)
        fits = [_fit(weights[b], triad) for b in group]
        heard = [fit for fit in fits if fit is not None]
        if any(f[0] < GOOD_FIT or f[1] > MOST_AVOIDED for f in heard):
            continue
        move = 1.0 if previous is None else ROOT_MOVES[(degree - previous) % 7]
        held = min((f[0] for f in heard), default=1.0)
        choices.append((degree, move * held**2))
    if not choices:
        if len(group) > 1:
            return None
        best = max(
            degrees,
            key=lambda d: (
                _fit(weights[group[0]], _triad(root, intervals, d)) or (0, 0)
            )[0],
        )
        return best
    return rng.choices([d for d, _w in choices], [w for _d, w in choices])[0]


def fresh_progression(existing, bpm, root, intervals, offset, rng):
    """New chords for the sung melody: each one holds most of what is sung
    over it, picked at random among those that fit, moving by theory."""
    shifted = song_match.shift_song(existing, offset)
    bars = song_match.bar_count(shifted, bpm)
    if not bars:
        return None
    notes = [n for i in shifted.instruments if not i.is_drum for n in i.notes]
    weights, _energy = song_match._bar_weights(notes, [], bars, 240.0 / bpm)
    degrees = _usable_degrees(root, intervals) or [0]
    every = rng.choice(CHANGE_EVERY)
    out = []
    for start in range(0, bars, every):
        group = range(start, min(start + every, bars))
        chosen = _pick_chord(weights, group, root, intervals, degrees, out, rng)
        if chosen is None:
            for b in group:
                out.append(
                    _pick_chord(
                        weights, [b], root, intervals, degrees, out, rng
                    )
                )
            continue
        out.extend([chosen] * len(group))
    return tuple(out)


def plan_harmony(existing, choice, bpm, tracks, grid_offset=None, seed=None):
    """Compose the backing first, from the vocal as it was sung."""
    if existing is None or not song_match.has_vocal_lead(existing):
        return None
    root, scale = detected_key(existing)
    from korshmer.midi_generation.composer import _grid_offset, harmony_scale

    options = remix_options(choice, None, root, scale, bpm, tracks, grid_offset)
    progression = fresh_progression(
        existing,
        bpm,
        NOTE_NAMES.index(root),
        SCALES[harmony_scale(scale)],
        _grid_offset(options, existing, bpm),
        random.Random(seed),
    )
    options = replace(options, progression=progression)
    composition = compose_backing(options, existing)
    if not any(composition.bar_chords):
        return None
    return RemixHarmony(root, scale, float(bpm), composition, options)
