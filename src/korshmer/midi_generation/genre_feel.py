from dataclasses import dataclass, field, replace
from functools import cache

from korshmer.midi_generation.genres import blended, parts

KICK, SIDE_STICK, SNARE, CLAP = 36, 37, 38, 39
HAT, PEDAL_HAT, OPEN_HAT = 42, 44, 46
RIDE, TAMBOURINE, SHAKER = 51, 54, 70
COWBELL = 56
LOW_TOM, MID_TOM, HIGH_TOM = 45, 47, 50


_TRIPLET = 1 / 3
_EVEN = list(range(0, 16, 2))
_SIXTEENTHS = list(range(16))


def _loops(text):
    return tuple(tuple(int(degree) for degree in loop) for loop in text.split())


@dataclass(frozen=True)
class HookStyle:
    rhythms: tuple
    repeat: float
    span: tuple
    leaps: tuple
    gate: float
    register: int
    min_notes: int = 4
    max_notes: int = 8
    shift: float = 0.5
    room: tuple = (-4, 5)


@dataclass(frozen=True)
class GenreFeel:
    grooves: tuple
    swing: float
    progressions: tuple
    bass: tuple
    chord_hits: tuple
    hook: HookStyle
    seventh: float
    minor_progressions: tuple = ()
    power_chords: bool = False
    drum_vel: float = 1.0
    ghosts: dict = field(default_factory=dict)
    fill: str = "snare"
    fills: tuple = ()
    crash: bool = False
    bass_gate: float = 0.9
    chord_gate: float = 0.9
    strum: float = 0.0
    voicing: str = "close"
    stab: bool = False
    riff: bool = False
    arp_rates: tuple = ("1/8", "1/16")
    accents: dict = field(default_factory=dict)
    hat_rolls: tuple = ()
    roll_chance: float = 0.0
    bass_floor: int = 33
    bass_on_kicks: bool = False
    bass_jump: float = 0.0
    home_modes: tuple = ()
    phrases: dict = field(default_factory=dict)
    lead_snaps_inside: bool = False
    chord_spans: tuple = (1,)
    hook_holds: bool = False
    chops: tuple = ()
    chop_programs: tuple = ()
    colours: tuple = ("triad",)


FEELS = {
    "Pop": GenreFeel(
        chord_spans=(1, 1, 1, 2),
        grooves=(
            {
                KICK: [0, 8, 10],
                SNARE: [4, 12],
                CLAP: [4, 12],
                HAT: [0, 2, 4, 6, 8, 10, 12],
                OPEN_HAT: [14],
            },
            {
                KICK: [0, 6, 8, 11],
                SNARE: [4, 12],
                CLAP: [4, 12],
                HAT: _SIXTEENTHS,
            },
            {
                KICK: [0, 8],
                CLAP: [4, 12],
                HAT: [2, 6, 10, 14],
                SHAKER: _SIXTEENTHS,
            },
            {KICK: [0, 3, 8, 10], SNARE: [4, 12], HAT: _EVEN},
            {KICK: [0, 7, 8], SNARE: [4, 12], CLAP: [12], HAT: _SIXTEENTHS},
            {
                KICK: [0, 8, 14],
                CLAP: [4, 12],
                HAT: _EVEN,
                TAMBOURINE: [2, 6, 10, 14],
            },
            {KICK: [0, 5, 8, 11], SNARE: [4, 12], HAT: _EVEN, OPEN_HAT: [6]},
        ),
        swing=0.0,
        progressions=(
            (0, 4, 5, 3),
            (0, 5, 3, 4),
            (0, 3, 5, 4),
            (0, 2, 5, 3),
            (3, 4, 0, 5),
            (0, 1, 3, 4),
            (5, 4, 0, 3),
            (0, 3, 1, 4),
            (0, 4, 1, 3),
        ),
        minor_progressions=(
            (0, 5, 2, 6),
            (0, 6, 5, 6),
            (0, 3, 6, 2),
            (0, 5, 6, 4),
            (0, 2, 6, 3),
            (5, 6, 2, 0),
            (0, 3, 5, 2),
            (3, 5, 6, 0),
            (0, 6, 2, 5),
        ),
        bass=("eighths", "syncopated", "eighths", "octaves", "push"),
        chord_hits=(
            [0.0, 0.5],
            [0.0, 0.375, 0.5],
            [0.0, 0.25, 0.5, 0.75],
            [0.0, 0.5, 0.75],
            [0.0, 0.25, 0.625],
            [0.0, 0.375, 0.75],
        ),
        hook=HookStyle(
            rhythms=(
                ((0, 3), (3, 3), (6, 2), (8, 3), (11, 3)),
                ((0, 2), (2, 2), (4, 2), (6, 2), (8, 4), (12, 2), (14, 2)),
                ((2, 2), (4, 2), (6, 2), (8, 3), (11, 2), (13, 3)),
                ((0, 4), (4, 2), (6, 2), (8, 3), (11, 5)),
                ((0, 2), (3, 1), (4, 2), (8, 2), (11, 1), (12, 4)),
                ((0, 3), (3, 3), (6, 3), (9, 3), (12, 4)),
                ((0, 2), (2, 2), (4, 4), (8, 2), (10, 2), (12, 4)),
                ((0, 3), (3, 1), (4, 4), (8, 3), (11, 1), (12, 4)),
                ((2, 2), (4, 4), (8, 2), (10, 2), (12, 2), (14, 2)),
                ((0, 4), (4, 4), (8, 2), (10, 2), (12, 4)),
                (
                    (0, 2),
                    (2, 1),
                    (3, 3),
                    (6, 2),
                    (8, 2),
                    (10, 1),
                    (11, 3),
                    (14, 2),
                ),
                ((0, 6), (6, 2), (8, 6), (14, 2)),
            ),
            repeat=0.2,
            span=(3, 6),
            leaps=(3, 4),
            gate=0.88,
            register=74,
        ),
        arp_rates=("1/8", "1/16"),
        seventh=0.15,
        colours=("triad", "triad", "add9", "sus4", "sus2", "seventh"),
        fills=("snare", "push", "roll"),
        fill="snare",
        crash=True,
        bass_gate=0.85,
        chord_gate=0.85,
        strum=0.008,
    ),
    "Rock": GenreFeel(
        chord_spans=(1, 1, 2),
        grooves=(
            {KICK: [0, 8, 10], SNARE: [4, 12], HAT: _EVEN},
            {
                KICK: [0, 2, 8, 10],
                SNARE: [4, 12],
                OPEN_HAT: [6, 14],
                HAT: [0, 2, 4, 8, 10, 12],
            },
            {KICK: [0, 6, 8], SNARE: [4, 12], RIDE: _EVEN},
            {KICK: [0, 8], SNARE: [4, 12], HAT: _EVEN, OPEN_HAT: [14]},
            {KICK: [0, 3, 8, 11], SNARE: [4, 12], HAT: _EVEN},
            {KICK: [0, 6, 8, 14], SNARE: [4, 12], RIDE: _EVEN},
            {KICK: [0, 7, 8, 10], SNARE: [4, 12], OPEN_HAT: [0, 4, 8, 12]},
        ),
        swing=0.0,
        progressions=(
            (0, 3, 4, 3),
            (0, 3, 0, 4),
            (0, 4, 3, 4),
            (0, 0, 3, 4),
            (0, 3, 4, 0),
            (3, 0, 4, 3),
            (0, 5, 4, 0),
            (0, 4, 3, 0),
            (0, 3, 3, 4),
        ),
        minor_progressions=(
            (0, 5, 6, 0),
            (0, 3, 4, 0),
            (0, 6, 3, 0),
            (0, 6, 5, 0),
            (0, 3, 6, 0),
            (0, 6, 0, 5),
            (0, 5, 3, 0),
            (0, 6, 4, 0),
            (0, 4, 6, 0),
            (0, 2, 5, 6),
            (0, 2, 3, 6),
            (0, 6, 5, 4),
            (0, 3, 6, 5),
        ),
        bass=("driving", "driving", "syncopated", "gallop", "chug"),
        chord_hits=(
            [0.0, 0.5],
            [0.0, 0.25, 0.5, 0.75],
            [0.0, 0.375, 0.5, 0.75],
            [0.0, 0.375, 0.5],
            [0.0, 0.5, 0.75],
            [0.0, 0.25, 0.5, 0.625, 0.75],
        ),
        hook=HookStyle(
            rhythms=(
                ((0, 2), (2, 2), (4, 2), (6, 2), (8, 2), (10, 2), (12, 4)),
                ((0, 3), (3, 3), (6, 2), (8, 4), (12, 4)),
                ((0, 2), (3, 1), (4, 2), (8, 2), (11, 1), (12, 4)),
                ((0, 4), (4, 2), (6, 2), (8, 4), (12, 2), (14, 2)),
                ((0, 2), (2, 2), (5, 2), (8, 2), (10, 2), (13, 3)),
                ((0, 2), (2, 2), (4, 4), (8, 2), (10, 2), (12, 2), (14, 2)),
                ((0, 3), (3, 3), (6, 2), (8, 2), (10, 2), (12, 4)),
                ((0, 6), (6, 2), (8, 4), (12, 4)),
                ((0, 2), (2, 2), (4, 2), (6, 2), (8, 4), (12, 4)),
                ((2, 2), (4, 2), (6, 2), (8, 4), (12, 2), (14, 2)),
                ((0, 4), (4, 2), (6, 2), (8, 2), (10, 2), (12, 4)),
            ),
            repeat=0.35,
            span=(3, 5),
            leaps=(3, 4),
            gate=0.78,
            register=71,
            min_notes=5,
        ),
        arp_rates=("1/8", "1/8"),
        seventh=0.0,
        colours=("triad", "triad", "sus4", "add9", "sus2"),
        power_chords=True,
        drum_vel=1.08,
        fills=("toms", "toms_down"),
        fill="toms",
        crash=True,
        bass_gate=0.6,
        chord_gate=0.95,
        stab=True,
        riff=True,
    ),
    "Hip-Hop": GenreFeel(
        chord_spans=(1, 2, 2),
        grooves=(
            {KICK: [0, 7, 10], SNARE: [4, 12], HAT: _EVEN},
            {
                KICK: [0, 3, 10],
                SNARE: [4, 12],
                HAT: _SIXTEENTHS,
                OPEN_HAT: [14],
            },
            {KICK: [0, 6, 11], SNARE: [8], CLAP: [8], HAT: _SIXTEENTHS},
            {KICK: [0, 10], SNARE: [4, 12], HAT: _EVEN, OPEN_HAT: [6]},
            {KICK: [0, 7, 8], SNARE: [4, 12], HAT: _EVEN},
            {KICK: [0, 5, 10], SNARE: [4, 12], CLAP: [12], HAT: _SIXTEENTHS},
            {
                KICK: [0, 3, 7, 10],
                SNARE: [4, 12],
                HAT: [0, 2, 4, 6, 8, 10, 12],
                OPEN_HAT: [14],
            },
        ),
        swing=0.35,
        progressions=(
            (5, 4, 5, 3),
            (5, 3, 4, 5),
            (3, 4, 2, 5),
            (5, 3, 5, 0),
            (5, 5, 2, 3),
            (3, 5, 2, 5),
            (5, 2, 3, 5),
            (2, 5, 3, 5),
            (5, 3, 5, 5),
        ),
        minor_progressions=(
            (0, 0, 5, 6),
            (0, 5, 0, 3),
            (0, 2, 3, 6),
            (0, 3, 0, 5),
            (0, 6, 3, 5),
            (0, 0, 2, 6),
            (0, 4, 5, 0),
            (0, 5, 2, 3),
            (0, 5, 3, 2),
        ),
        bass=("808", "808", "stutter", "drop"),
        chord_hits=(
            [0.0],
            [0.0, 0.625],
            [0.0, 0.375],
            [0.0, 0.5],
            [0.0, 0.75],
        ),
        hook=HookStyle(
            rhythms=(
                ((0, 2), (3, 1), (6, 2), (9, 1), (10, 2), (13, 3)),
                ((1, 2), (3, 2), (6, 1), (7, 2), (11, 2), (14, 2)),
                ((0, 1), (3, 2), (5, 1), (7, 3), (11, 1), (13, 3)),
                ((2, 1), (3, 2), (6, 2), (9, 2), (11, 1), (14, 2)),
                ((0, 2), (3, 2), (6, 3), (10, 2), (13, 3)),
                ((2, 3), (6, 2), (8, 4), (14, 2)),
                ((0, 6), (6, 2), (8, 2), (12, 4)),
                ((0, 2), (2, 1), (4, 3), (8, 2), (10, 1), (12, 3)),
                ((0, 3), (4, 2), (7, 3), (11, 2), (14, 2)),
                ((0, 3), (3, 3), (6, 2), (8, 4), (13, 3)),
                ((0, 2), (2, 2), (5, 3), (8, 2), (10, 2), (13, 3)),
                ((1, 2), (3, 3), (6, 2), (8, 3), (12, 4)),
                ((0, 4), (6, 2), (8, 2), (10, 2), (14, 2)),
                ((0, 2), (3, 3), (8, 2), (11, 3), (14, 2)),
                (
                    (0, 1),
                    (1, 1),
                    (2, 2),
                    (6, 2),
                    (8, 1),
                    (9, 1),
                    (10, 2),
                    (14, 2),
                ),
            ),
            repeat=0.35,
            span=(2, 4),
            leaps=(3,),
            gate=0.62,
            register=70,
        ),
        arp_rates=("1/8", "1/16"),
        seventh=0.4,
        colours=("seventh", "seventh", "ninth", "add9", "triad"),
        ghosts={SNARE: [7, 15]},
        fills=("hats", "snare", "triplets", "push"),
        fill="hats",
        bass_gate=0.97,
        chord_gate=0.95,
        strum=0.018,
        voicing="open",
    ),
    "Lo-Fi": GenreFeel(
        chord_spans=(1, 1, 2),
        grooves=(
            {
                KICK: [0, 7, 10],
                SIDE_STICK: [4, 12],
                SHAKER: _EVEN,
            },
            {
                KICK: [0, 3, 10],
                SIDE_STICK: [4, 12],
                HAT: [2, 6, 10, 14],
                SHAKER: [1, 5, 9, 13],
            },
            {
                KICK: [0, 10],
                SIDE_STICK: [4, 12],
                SHAKER: _EVEN,
                TAMBOURINE: [4, 12],
            },
            {KICK: [0, 5, 10], SIDE_STICK: [4, 12], HAT: _EVEN},
            {KICK: [0, 8, 11], SIDE_STICK: [4, 12], SHAKER: _EVEN, HAT: [14]},
            {
                KICK: [0, 6, 10],
                SIDE_STICK: [4, 12],
                TAMBOURINE: [2, 6, 10, 14],
                SHAKER: [0, 4, 8, 12],
            },
            {KICK: [0, 7], SIDE_STICK: [4, 12], SHAKER: _SIXTEENTHS},
        ),
        swing=0.5,
        progressions=(
            (1, 4, 0, 5),
            (3, 2, 1, 0),
            (0, 2, 3, 2),
            (1, 4, 2, 5),
            (3, 1, 2, 5),
            (0, 5, 1, 3),
            (3, 2, 0, 4),
            (1, 2, 0, 5),
            (5, 1, 4, 2),
        ),
        minor_progressions=(
            (3, 6, 2, 5),
            (1, 4, 0, 5),
            (0, 2, 3, 6),
            (3, 1, 4, 5),
            (5, 3, 4, 1),
            (3, 0, 4, 6),
            (0, 4, 3, 2),
            (5, 2, 4, 1),
            (3, 6, 4, 0),
        ),
        bass=("sparse", "walking", "sparse", "lazy", "two"),
        chord_hits=(
            [0.0],
            [0.0, 0.5],
            [0.0, 0.625],
            [0.0, 0.375],
            [0.0, 0.75],
        ),
        hook=HookStyle(
            rhythms=(
                ((0, 4), (5, 3), (8, 4), (13, 3)),
                ((2, 3), (6, 3), (10, 3), (14, 2)),
                ((0, 3), (3, 2), (6, 4), (11, 5)),
                ((0, 2), (2, 2), (4, 6), (10, 2), (12, 4)),
                ((3, 3), (6, 2), (8, 6), (14, 2)),
                ((0, 6), (6, 2), (8, 4), (12, 4)),
                ((2, 4), (6, 2), (8, 6), (14, 2)),
                ((0, 3), (4, 4), (8, 3), (12, 4)),
                ((0, 4), (4, 2), (6, 6), (12, 4)),
                ((1, 3), (4, 4), (9, 3), (12, 4)),
                ((0, 2), (3, 3), (6, 4), (10, 2), (13, 3)),
            ),
            repeat=0.15,
            span=(3, 5),
            leaps=(3, 4),
            gate=0.97,
            register=70,
        ),
        arp_rates=("1/8 Triplet", "1/8"),
        seventh=0.85,
        colours=("seventh", "ninth", "ninth", "thirteenth", "add9"),
        drum_vel=0.85,
        ghosts={SIDE_STICK: [7, 15]},
        fills=("none", "rim"),
        fill="none",
        bass_gate=0.95,
        chord_gate=1.0,
        strum=0.024,
        voicing="open",
    ),
    "Jazz": GenreFeel(
        chord_spans=(1, 1, 1, 2),
        grooves=(
            {KICK: [0, 10], RIDE: [0, 4, 6, 8, 12, 14], PEDAL_HAT: [4, 12]},
            {
                KICK: [0],
                RIDE: [0, 4, 6, 8, 12, 14],
                SIDE_STICK: [7, 15],
                PEDAL_HAT: [4, 12],
            },
            {
                KICK: [0, 11],
                RIDE: [0, 4, 6, 8, 12, 14],
                PEDAL_HAT: [4, 12],
                SNARE: [10],
            },
            {KICK: [0, 8], RIDE: [0, 4, 6, 8, 12, 14], PEDAL_HAT: [4, 12]},
            {
                KICK: [0, 6],
                RIDE: [0, 4, 6, 8, 12, 14],
                PEDAL_HAT: [4, 12],
                SIDE_STICK: [10],
            },
            {
                KICK: [0],
                RIDE: [0, 4, 8, 10, 12, 14],
                PEDAL_HAT: [4, 12],
                SNARE: [6],
            },
            {
                KICK: [0, 14],
                RIDE: [0, 4, 6, 8, 12],
                PEDAL_HAT: [4, 12],
                SIDE_STICK: [14],
            },
        ),
        swing=0.8,
        progressions=(
            (1, 4, 0, 0),
            (0, 5, 1, 4),
            (2, 5, 1, 4),
            (1, 4, 0, 3),
            (0, 2, 1, 4),
            (3, 2, 1, 4),
            (0, 3, 2, 5),
            (5, 1, 4, 0),
            (1, 4, 5, 0),
        ),
        minor_progressions=(
            (1, 4, 0, 0),
            (1, 4, 0, 5),
            (0, 5, 1, 4),
            (0, 3, 1, 4),
            (1, 4, 0, 3),
            (5, 1, 4, 0),
            (3, 1, 4, 0),
            (0, 2, 1, 4),
            (3, 6, 1, 4),
        ),
        bass=("walking", "walking", "sparse", "two", "walking"),
        chord_hits=(
            [0.0, 0.625],
            [0.0, 0.375],
            [0.25, 0.75],
            [0.0, 0.5],
            [0.0, 0.375, 0.75],
            [0.125, 0.625],
        ),
        hook=HookStyle(
            rhythms=(
                ((0, 3), (3, 3), (7, 1), (8, 3), (11, 2), (14, 2)),
                ((2, 2), (5, 3), (8, 1), (10, 3), (13, 3)),
                ((0, 2), (3, 1), (5, 3), (9, 2), (11, 3), (15, 1)),
                ((1, 2), (3, 3), (7, 2), (10, 1), (11, 3), (14, 2)),
                ((2, 2), (4, 2), (6, 2), (8, 2), (10, 3), (13, 3)),
                ((0, 2), (2, 2), (4, 2), (6, 2), (8, 2), (10, 2), (12, 4)),
                ((4, 2), (6, 2), (8, 4), (14, 2)),
                ((0, 3), (3, 1), (4, 2), (6, 2), (8, 4)),
                ((1, 2), (3, 2), (6, 2), (8, 3), (11, 2), (13, 3)),
                ((0, 2), (2, 2), (4, 2), (6, 3), (10, 2), (12, 2), (14, 2)),
                ((2, 2), (4, 2), (6, 2), (8, 2), (10, 2), (12, 4)),
                ((0, 3), (3, 3), (6, 2), (8, 2), (10, 2), (12, 2), (14, 2)),
                ((0, 4), (6, 2), (8, 2), (10, 2), (12, 2), (14, 2)),
                ((1, 1), (2, 2), (4, 2), (6, 2), (9, 3), (12, 4)),
                ((0, 2), (2, 2), (4, 4), (10, 2), (12, 2), (14, 2)),
            ),
            repeat=0.05,
            span=(4, 7),
            leaps=(3, 4),
            gate=0.74,
            register=71,
        ),
        arp_rates=("1/8 Triplet", "1/8 Triplet"),
        seventh=1.0,
        colours=("ninth", "ninth", "thirteenth", "seventh"),
        drum_vel=0.8,
        ghosts={SNARE: [7, 10, 15]},
        fills=("none", "rim"),
        fill="none",
        bass_gate=0.95,
        chord_gate=0.55,
        strum=0.014,
        voicing="shell",
    ),
    "EDM": GenreFeel(
        chord_spans=(1, 1, 2),
        grooves=(
            {KICK: [0, 4, 8, 12], CLAP: [4, 12], OPEN_HAT: [2, 6, 10, 14]},
            {
                KICK: [0, 4, 8, 12],
                CLAP: [4, 12],
                OPEN_HAT: [2, 6, 10, 14],
                HAT: list(range(1, 16, 2)),
            },
            {
                KICK: [0, 4, 8, 12],
                SNARE: [12],
                CLAP: [4],
                HAT: _SIXTEENTHS,
                TAMBOURINE: [4, 12],
            },
            {KICK: [0, 4, 8, 12], CLAP: [4, 12], HAT: _SIXTEENTHS},
            {
                KICK: [0, 4, 8, 12],
                SNARE: [4, 12],
                OPEN_HAT: [2, 6, 10, 14],
                SHAKER: _SIXTEENTHS,
            },
            {
                KICK: [0, 4, 8, 12],
                CLAP: [4, 12],
                OPEN_HAT: [2, 6, 10, 14],
                HAT: [0, 3, 6, 9, 12, 15],
            },
            {
                KICK: [0, 4, 8, 12],
                CLAP: [4, 12],
                OPEN_HAT: [2, 6, 10, 14],
                TAMBOURINE: [4, 12],
                SHAKER: _EVEN,
            },
        ),
        swing=0.0,
        progressions=(
            (5, 3, 0, 4),
            (3, 0, 4, 5),
            (0, 2, 3, 4),
            (5, 0, 4, 3),
            (3, 5, 0, 4),
            (0, 5, 2, 3),
            (5, 4, 3, 0),
            (3, 4, 5, 0),
            (5, 0, 3, 4),
        ),
        minor_progressions=(
            (0, 6, 5, 4),
            (5, 6, 0, 0),
            (0, 2, 6, 5),
            (0, 5, 6, 6),
            (5, 6, 0, 5),
            (0, 3, 5, 6),
            (3, 0, 5, 6),
            (0, 5, 4, 6),
            (5, 0, 6, 3),
        ),
        bass=("offbeat", "pump", "offbeat", "skip", "bounce"),
        chord_hits=(
            [0.0, 0.25, 0.5, 0.75],
            [0.0, 0.375, 0.5, 0.875],
            [0.0, 0.5],
            [0.0, 0.375, 0.75],
            [0.125, 0.375, 0.625, 0.875],
            [0.0, 0.1875, 0.375, 0.5, 0.75],
        ),
        hook=HookStyle(
            rhythms=(
                (
                    (0, 2),
                    (2, 2),
                    (4, 2),
                    (6, 2),
                    (8, 2),
                    (10, 2),
                    (12, 2),
                    (14, 2),
                ),
                ((0, 1), (3, 1), (6, 1), (8, 1), (10, 1), (12, 2)),
                ((0, 3), (3, 3), (6, 2), (8, 3), (11, 3), (14, 2)),
                ((2, 2), (6, 2), (10, 2), (14, 2)),
                ((0, 2), (2, 2), (4, 1), (5, 1), (6, 2), (8, 4)),
                (
                    (0, 2),
                    (2, 1),
                    (3, 2),
                    (6, 2),
                    (8, 2),
                    (10, 1),
                    (11, 2),
                    (14, 2),
                ),
                ((0, 3), (3, 3), (6, 3), (9, 3), (12, 2), (14, 2)),
                ((0, 1), (2, 1), (4, 1), (6, 1), (8, 2), (10, 2), (12, 4)),
                ((0, 4), (4, 2), (6, 2), (8, 2), (10, 2), (12, 2), (14, 2)),
                ((0, 2), (3, 2), (6, 2), (8, 2), (11, 2), (14, 2)),
                ((0, 2), (4, 2), (6, 2), (8, 2), (12, 2), (14, 2)),
            ),
            repeat=0.45,
            span=(2, 5),
            leaps=(3, 4),
            gate=0.5,
            register=77,
        ),
        arp_rates=("1/16", "1/16"),
        seventh=0.2,
        colours=("add9", "sus2", "triad", "triad", "sus4", "ninth"),
        drum_vel=1.05,
        fills=("roll", "snare", "push"),
        fill="roll",
        crash=True,
        bass_gate=0.45,
        chord_gate=0.4,
        voicing="stack",
        stab=True,
    ),
    "Phonk": GenreFeel(
        chord_spans=(1, 2, 2),
        grooves=(
            {
                KICK: [0, 6, 10],
                CLAP: [8],
                HAT: [0, 2, 4, 6, 8, 10, 12],
                OPEN_HAT: [14],
            },
            {
                KICK: [0, 3, 10],
                CLAP: [8],
                SNARE: [8],
                HAT: _EVEN,
            },
            {
                KICK: [0, 7, 11],
                CLAP: [8],
                HAT: [0, 2, 3, 4, 6, 8, 10, 11, 12, 14],
                OPEN_HAT: [6],
            },
            {KICK: [0, 6, 12], CLAP: [8], HAT: _EVEN},
            {KICK: [0, 10, 14], CLAP: [8], HAT: _EVEN, OPEN_HAT: [4]},
            {KICK: [0, 3, 11], CLAP: [8], SNARE: [8], HAT: _EVEN},
            {KICK: [0, 7, 10], CLAP: [8], HAT: [0, 2, 4, 6, 7, 8, 10, 12, 14]},
        ),
        swing=0.0,
        progressions=(
            (0, 0, 5, 6),
            (0, 0, 0, 5),
            (0, 5, 0, 6),
            (0, 0, 6, 5),
            (0, 0, 0, 6),
            (0, 0, 5, 3),
            (0, 0, 3, 5),
            (0, 0, 6, 3),
        ),
        minor_progressions=(
            (0, 0, 5, 6),
            (0, 0, 0, 5),
            (0, 0, 3, 0),
            (0, 5, 0, 6),
            (0, 0, 6, 5),
            (0, 0, 0, 6),
            (0, 0, 5, 3),
            (0, 0, 3, 5),
            (0, 0, 6, 3),
            (0, 0, 3, 6),
            (0, 6, 0, 3),
            (0, 3, 0, 6),
            (0, 6, 0, 5),
            (0, 5, 3, 6),
            (0, 6, 5, 3),
            (0, 5, 6, 3),
        ),
        bass=("sub",),
        chord_hits=(
            [0.0],
            [0.0],
            [0.0, 0.75],
            [0.0, 0.625],
            [0.0, 0.5],
        ),
        hook=HookStyle(
            rhythms=(
                (
                    (0, 1),
                    (1, 1),
                    (2, 1),
                    (3, 1),
                    (8, 1),
                    (9, 1),
                    (10, 1),
                    (11, 1),
                ),
                (
                    (4, 1),
                    (5, 1),
                    (6, 1),
                    (7, 1),
                    (12, 1),
                    (13, 1),
                    (14, 1),
                    (15, 1),
                ),
                (
                    (0, 2),
                    (2, 2),
                    (5, 1),
                    (7, 1),
                    (8, 2),
                    (10, 2),
                    (13, 1),
                    (15, 1),
                ),
                (
                    (0, 1),
                    (3, 1),
                    (5, 1),
                    (7, 1),
                    (9, 1),
                    (12, 1),
                    (14, 1),
                    (15, 1),
                ),
                (
                    (0, 1),
                    (1, 1),
                    (6, 1),
                    (7, 1),
                    (8, 1),
                    (9, 1),
                    (14, 1),
                    (15, 1),
                ),
                ((2, 1), (3, 1), (5, 1), (8, 1), (10, 1), (11, 1), (13, 1)),
                (
                    (0, 1),
                    (1, 1),
                    (3, 2),
                    (6, 1),
                    (7, 1),
                    (8, 2),
                    (11, 1),
                    (14, 2),
                ),
                (
                    (0, 1),
                    (2, 1),
                    (4, 1),
                    (5, 1),
                    (7, 1),
                    (9, 1),
                    (10, 1),
                    (13, 1),
                ),
                (
                    (1, 1),
                    (2, 1),
                    (4, 1),
                    (6, 1),
                    (9, 1),
                    (10, 1),
                    (12, 1),
                    (15, 1),
                ),
                (
                    (0, 1),
                    (1, 1),
                    (3, 1),
                    (4, 2),
                    (8, 1),
                    (9, 1),
                    (11, 1),
                    (12, 2),
                ),
                (
                    (0, 1),
                    (2, 1),
                    (3, 1),
                    (5, 1),
                    (8, 1),
                    (9, 1),
                    (11, 1),
                    (13, 1),
                ),
                (
                    (0, 1),
                    (1, 1),
                    (2, 1),
                    (5, 1),
                    (6, 1),
                    (9, 1),
                    (12, 1),
                    (13, 1),
                ),
                (
                    (0, 1),
                    (2, 1),
                    (3, 1),
                    (6, 1),
                    (8, 1),
                    (10, 1),
                    (11, 1),
                    (14, 1),
                ),
                ((0, 2), (3, 2), (6, 2), (8, 2), (11, 2), (14, 1), (15, 1)),
                (
                    (0, 1),
                    (2, 1),
                    (4, 1),
                    (6, 1),
                    (7, 1),
                    (10, 1),
                    (12, 1),
                    (15, 1),
                ),
                (
                    (0, 1),
                    (3, 1),
                    (4, 1),
                    (7, 1),
                    (8, 1),
                    (11, 1),
                    (12, 1),
                    (14, 1),
                ),
                (
                    (0, 1),
                    (1, 1),
                    (3, 1),
                    (6, 1),
                    (8, 1),
                    (9, 1),
                    (11, 1),
                    (14, 1),
                ),
                (
                    (0, 1),
                    (2, 1),
                    (3, 1),
                    (5, 1),
                    (8, 1),
                    (10, 1),
                    (11, 1),
                    (13, 1),
                ),
                (
                    (0, 1),
                    (3, 1),
                    (6, 1),
                    (8, 1),
                    (9, 1),
                    (11, 1),
                    (14, 1),
                    (15, 1),
                ),
                (
                    (0, 2),
                    (2, 1),
                    (3, 1),
                    (6, 2),
                    (8, 2),
                    (10, 1),
                    (11, 1),
                    (14, 2),
                ),
                (
                    (0, 1),
                    (1, 1),
                    (4, 1),
                    (6, 1),
                    (8, 1),
                    (9, 1),
                    (12, 1),
                    (14, 1),
                ),
                (
                    (0, 1),
                    (2, 1),
                    (5, 1),
                    (6, 1),
                    (8, 1),
                    (10, 1),
                    (13, 1),
                    (14, 1),
                ),
            ),
            repeat=0.3,
            span=(3, 5),
            leaps=(2, 3, 4),
            gate=0.8,
            register=64,
            min_notes=6,
            room=(-2, 3),
        ),
        arp_rates=("1/8", "1/8"),
        seventh=0.0,
        colours=("triad", "seventh", "add9"),
        power_chords=True,
        drum_vel=1.12,
        fills=("hats", "triplets"),
        fill="hats",
        crash=True,
        bass_gate=0.97,
        chord_gate=0.95,
        accents={KICK: 112, CLAP: 108, SNARE: 104},
        hat_rolls=(
            (14, 2, 4),
            (6, 2, 4),
            (12, 2, 3),
            (10, 2, 3),
            (12, 4, 6),
            (4, 2, 3),
        ),
        roll_chance=0.6,
        bass_floor=32,
        bass_on_kicks=True,
        bass_jump=0.3,
        home_modes=("Minor", "Phrygian"),
        lead_snaps_inside=True,
        hook_holds=True,
        chops=(
            ((12, 1), (13, 1), (14, 2)),
            ((10, 1), (11, 1), (12, 1), (14, 2)),
            ((8, 1), (9, 1), (12, 1), (13, 1)),
            ((6, 1), (7, 1), (14, 1), (15, 1)),
            ((4, 1), (5, 1), (6, 2), (12, 1), (13, 1)),
            ((2, 2), (6, 2), (10, 2)),
            ((5, 1), (7, 2), (13, 1), (15, 1)),
        ),
        chop_programs=(85, 54),
        phrases={
            "chorus": (
                ("hook", "answer", "hook", "vary"),
                ("hook", "answer", "lift", "vary"),
            ),
            "verse": (
                ("hook", "hook", "answer", "vary"),
                ("hook", "skeleton", "hook", "answer"),
            ),
            "intro": (
                ("hook", "hook", "hook", "vary"),
                ("hook", "hook", "answer", "vary"),
            ),
            "outro": (
                ("hook", "answer", "hook", "vary"),
                ("hook", "hook", "hook", "vary"),
            ),
        },
    ),
}
FEELS["Phonk"] = replace(
    FEELS["Phonk"],
    grooves=(
        *FEELS["Phonk"].grooves,
        {KICK: [0, 10], CLAP: [8], HAT: _SIXTEENTHS, OPEN_HAT: [6, 14]},
        {KICK: [0, 3, 11], CLAP: [8], HAT: [0, 3, 6, 9, 12, 15]},
        {KICK: [0, 7, 14], CLAP: [8], HAT: _EVEN, SIDE_STICK: [13]},
        {KICK: [0, 2, 10], CLAP: [8], HAT: [2, 6, 10, 14], SHAKER: _EVEN},
        {KICK: [0, 6, 14], CLAP: [8], HAT: [0, 4, 6, 8, 12, 14], COWBELL: [11]},
        {KICK: [0, 11], CLAP: [8], HAT: [0, 2, 3, 4, 6, 8, 10, 11, 12, 14]},
    ),
)
FEELS["Phonk/Memphis"] = replace(
    FEELS["Phonk"],
    progressions=_loops("0010 0410 0051 0510 0004"),
    minor_progressions=(
        (0, 0, 3, 4),
        (0, 3, 0, 4),
        (0, 4, 3, 0),
        (0, 0, 4, 5),
        (0, 5, 3, 4),
        (0, 3, 4, 0),
        (0, 0, 1, 0),
        (0, 1, 0, 4),
    ),
    grooves=tuple(
        {**groove, COWBELL: steps}
        for groove in FEELS["Phonk"].grooves
        for steps in ([6, 14], [3, 11], [10])
    ),
    roll_chance=0.35,
    hook=replace(
        FEELS["Phonk"].hook,
        rhythms=(
            ((0, 2), (3, 1), (4, 2), (6, 2), (8, 2), (11, 1), (12, 2), (14, 2)),
            ((0, 3), (3, 1), (4, 2), (8, 3), (11, 1), (12, 4)),
            ((0, 2), (2, 2), (4, 1), (5, 3), (8, 2), (10, 2), (12, 1), (13, 3)),
            ((0, 1), (1, 2), (3, 1), (4, 4), (8, 1), (9, 2), (11, 1), (12, 4)),
            ((0, 4), (4, 2), (6, 1), (7, 1), (8, 4), (12, 2), (14, 2)),
            ((0, 2), (3, 3), (6, 2), (8, 2), (11, 3), (14, 2)),
            ((0, 2), (2, 1), (3, 3), (6, 2), (8, 2), (11, 3), (14, 2)),
            ((1, 2), (3, 1), (4, 4), (9, 2), (11, 1), (12, 4)),
        ),
        repeat=0.35,
        gate=0.92,
        register=64,
        min_notes=5,
    ),
    chop_programs=(54, 85, 53),
)
FEELS["Phonk/House"] = replace(
    FEELS["Phonk"],
    grooves=(
        {KICK: [0, 4, 8, 12], CLAP: [4, 12], HAT: [2, 6, 10, 14]},
        {
            KICK: [0, 4, 8, 12],
            CLAP: [4, 12],
            HAT: _SIXTEENTHS,
            OPEN_HAT: [2, 6, 10, 14],
        },
        {
            KICK: [0, 4, 8, 12],
            SNARE: [4, 12],
            HAT: [2, 6, 10, 14],
            SHAKER: _SIXTEENTHS,
        },
        {KICK: [0, 4, 8, 11, 12], CLAP: [4, 12], HAT: [2, 6, 10, 14]},
        {
            KICK: [0, 4, 8, 12],
            CLAP: [4, 12],
            HAT: _EVEN,
            COWBELL: [3, 7, 11, 15],
        },
    ),
    progressions=(
        (0, 0, 5, 5),
        (0, 6, 0, 6),
        (0, 0, 6, 6),
        (0, 5, 0, 3),
        (0, 3, 3, 5),
        (0, 6, 6, 5),
        (0, 0, 3, 3),
        (0, 5, 5, 6),
    ),
    minor_progressions=(
        (0, 0, 5, 5),
        (0, 6, 0, 6),
        (0, 0, 6, 6),
        (0, 5, 0, 3),
        (0, 3, 3, 5),
        (0, 6, 6, 5),
        (0, 0, 3, 3),
        (0, 5, 5, 6),
    ),
    bass=("offbeat",),
    bass_on_kicks=False,
    roll_chance=0.15,
    hook=replace(
        FEELS["Phonk"].hook,
        rhythms=(
            (
                (2, 1),
                (3, 1),
                (6, 1),
                (7, 1),
                (10, 1),
                (11, 1),
                (14, 1),
                (15, 1),
            ),
            ((0, 1), (2, 1), (6, 1), (8, 1), (10, 1), (14, 1)),
            ((2, 2), (6, 2), (9, 1), (10, 2), (14, 2)),
            ((0, 1), (3, 1), (6, 1), (10, 1), (11, 1), (14, 1)),
            ((2, 1), (4, 1), (6, 1), (10, 1), (12, 1), (14, 1), (15, 1)),
            ((1, 1), (2, 1), (5, 1), (6, 1), (9, 1), (10, 1), (13, 1), (14, 1)),
        ),
        gate=0.7,
        min_notes=5,
    ),
    chop_programs=(85,),
)


FEELS["Pop/Synth"] = replace(
    FEELS["Pop"],
    grooves=(
        {KICK: [0, 4, 8, 12], SNARE: [4, 12], HAT: _SIXTEENTHS},
        {KICK: [0, 8, 10], CLAP: [4, 12], HAT: _EVEN, OPEN_HAT: [6, 14]},
        {KICK: [0, 3, 8, 11], SNARE: [4, 12], CLAP: [4, 12], HAT: _EVEN},
        {KICK: [0, 4, 8, 12], CLAP: [4, 12], HAT: [2, 6, 10, 14]},
    ),
    progressions=_loops("0545 3054 0435 5045 1543"),
    minor_progressions=_loops("0562 0550 0652 6002 2656"),
    bass=("eighths", "octaves", "pump", "eighths"),
    hook=replace(
        FEELS["Pop"].hook,
        rhythms=(
            *FEELS["Pop"].hook.rhythms,
            ((0, 2), (2, 2), (4, 2), (6, 2), (8, 2), (10, 2), (12, 4)),
            ((0, 1), (2, 1), (4, 2), (8, 1), (10, 1), (12, 4)),
        ),
        repeat=0.3,
        gate=0.75,
        register=76,
    ),
    colours=("triad", "add9", "sus2", "sus4"),
    chord_gate=0.6,
    strum=0.0,
    voicing="stack",
    stab=True,
)
FEELS["Pop/Acoustic"] = replace(
    FEELS["Pop"],
    grooves=(
        {KICK: [0, 8], SIDE_STICK: [4, 12], SHAKER: _SIXTEENTHS},
        {KICK: [0, 7, 8], SNARE: [4, 12], TAMBOURINE: _EVEN},
        {
            KICK: [0, 10],
            SIDE_STICK: [4, 12],
            HAT: _EVEN,
            SHAKER: [2, 6, 10, 14],
        },
        {KICK: [0, 6, 8], SNARE: [12], TAMBOURINE: [4, 12], SHAKER: _EVEN},
    ),
    progressions=_loops("0310 3040 0143 0405 4310"),
    minor_progressions=_loops("0646 0264 0524 2604 6546"),
    bass=("two", "lazy", "eighths", "two"),
    colours=("triad", "triad", "sus2", "add9", "sus4"),
    drum_vel=0.85,
    fills=("rim", "none", "snare"),
    fill="rim",
    crash=False,
    chord_gate=0.95,
    strum=0.03,
    voicing="open",
)
FEELS["Rock/Punk"] = replace(
    FEELS["Rock"],
    grooves=(
        {KICK: _EVEN, SNARE: [4, 12], HAT: _EVEN},
        {KICK: [0, 4, 8, 12], SNARE: [2, 6, 10, 14], HAT: _EVEN},
        {KICK: [0, 6, 8, 10], SNARE: [4, 12], RIDE: _EVEN},
        {KICK: [0, 2, 8, 10], SNARE: [4, 12], HAT: _SIXTEENTHS},
    ),
    progressions=_loops("0433 4534 3531 0533 3530"),
    minor_progressions=_loops("0636 6236 6036 3656 0353"),
    bass=("driving", "driving", "chug"),
    hook=replace(
        FEELS["Rock"].hook,
        rhythms=(
            ((0, 2), (2, 2), (4, 2), (6, 2), (8, 4), (12, 4)),
            ((0, 4), (4, 2), (6, 2), (8, 4), (12, 2), (14, 2)),
            ((0, 2), (2, 2), (4, 4), (8, 2), (10, 2), (12, 4)),
            ((0, 3), (3, 3), (6, 2), (8, 3), (11, 3), (14, 2)),
        ),
        repeat=0.45,
        register=74,
    ),
    drum_vel=1.12,
    fills=("roll", "toms"),
    fill="roll",
    bass_gate=0.5,
)
FEELS["Rock/Blues"] = replace(
    FEELS["Rock"],
    grooves=(
        {KICK: [0, 8], SNARE: [4, 12], RIDE: _EVEN},
        {KICK: [0, 6, 8], SNARE: [4, 12], HAT: _EVEN, PEDAL_HAT: [4, 12]},
        {KICK: [0, 10], SNARE: [4, 12], HAT: [0, 2, 4, 6, 8, 10, 12, 14, 15]},
    ),
    swing=0.6,
    progressions=_loops("0003 3100 4300 0403 3403"),
    minor_progressions=_loops("0030 3233 0443 4330 0433"),
    bass=("walking", "two", "walking"),
    hook=replace(FEELS["Rock"].hook, repeat=0.25, leaps=(3, 4, 5)),
    seventh=0.7,
    colours=("seventh", "seventh", "ninth", "triad"),
    power_chords=False,
    drum_vel=0.95,
    fills=("rim", "toms"),
    fill="rim",
    bass_gate=0.85,
    chord_gate=0.7,
    strum=0.012,
    riff=False,
)
FEELS["Hip-Hop/Boom Bap"] = replace(
    FEELS["Hip-Hop"],
    grooves=(
        {KICK: [0, 7, 10], SNARE: [4, 12], HAT: _EVEN},
        {KICK: [0, 3, 10], SNARE: [4, 12], HAT: _EVEN, OPEN_HAT: [14]},
        {KICK: [0, 6, 9], SNARE: [4, 12], HAT: [0, 2, 4, 6, 8, 10, 11, 12, 14]},
        {KICK: [0, 10, 11], SNARE: [4, 12], RIDE: _EVEN},
    ),
    swing=0.45,
    progressions=_loops("5051 5115 5511 1035 1001"),
    minor_progressions=_loops("0505 0533 0500 5220 5060"),
    bass=("sparse", "lazy", "syncopated"),
    drum_vel=1.0,
    fills=("snare", "none"),
    fill="snare",
    bass_gate=0.8,
)
FEELS["Hip-Hop/Trap"] = replace(
    FEELS["Hip-Hop"],
    grooves=(
        {KICK: [0, 11], CLAP: [8], HAT: _EVEN},
        {KICK: [0, 3, 10], CLAP: [8], HAT: _SIXTEENTHS},
        {KICK: [0, 6, 14], SNARE: [8], CLAP: [8], HAT: _EVEN, OPEN_HAT: [12]},
        {KICK: [0, 7, 10, 13], CLAP: [8], HAT: _EVEN},
    ),
    swing=0.0,
    progressions=_loops("5052 2552 5454 5225 2115"),
    minor_progressions=_loops("0565 0660 0562 6605 0535"),
    bass=("808", "808", "drop", "stutter"),
    hat_rolls=((14, 1, 3), (6, 1, 3), (12, 2, 4), (10, 1, 2)),
    roll_chance=0.5,
    accents={KICK: 110, CLAP: 106},
    fills=("hats", "triplets"),
    drum_vel=1.08,
    bass_on_kicks=True,
)
FEELS["Lo-Fi/Jazzhop"] = replace(
    FEELS["Lo-Fi"],
    grooves=(
        {KICK: [0, 7, 10], SNARE: [4, 12], HAT: _EVEN, RIDE: [2, 10]},
        {KICK: [0, 9], SIDE_STICK: [4, 12], RIDE: _EVEN},
        {KICK: [0, 6, 10], SNARE: [4, 12], PEDAL_HAT: _EVEN},
    ),
    swing=0.6,
    progressions=_loops("1415 2415 4151 2515 1115"),
    minor_progressions=_loops("3624 1453 3612 5314 1463"),
    bass=("walking", "sparse", "walking", "two"),
    seventh=1.0,
    colours=("ninth", "ninth", "thirteenth", "seventh"),
    voicing="shell",
)
FEELS["Lo-Fi/Ambient"] = replace(
    FEELS["Lo-Fi"],
    grooves=(
        {KICK: [0], SIDE_STICK: [12], SHAKER: _EVEN},
        {KICK: [0, 10], SIDE_STICK: [8]},
        {KICK: [0, 8], SHAKER: [2, 6, 10, 14], TAMBOURINE: [12]},
    ),
    swing=0.3,
    progressions=_loops("0313 1303 1505 3141 3131"),
    minor_progressions=_loops("2020 0220 5252 2525 0522"),
    bass=("sparse", "two", "sparse"),
    chord_spans=(2, 2, 1),
    drum_vel=0.7,
)
FEELS["Jazz/Bossa"] = replace(
    FEELS["Jazz"],
    grooves=(
        {KICK: [0, 6, 8, 14], SIDE_STICK: [0, 6, 12], SHAKER: _SIXTEENTHS},
        {KICK: [0, 6, 8, 14], SIDE_STICK: [3, 6, 10, 12], HAT: _EVEN},
        {KICK: [0, 6, 8, 14], SIDE_STICK: [0, 3, 6, 10, 12], SHAKER: _EVEN},
    ),
    swing=0.0,
    progressions=_loops("1404 0141 1540 1541 1011"),
    minor_progressions=_loops("1241 4214 0414 4610 4334"),
    bass=("two", "two", "sparse"),
    hook=replace(
        FEELS["Jazz"].hook,
        rhythms=(
            ((0, 3), (3, 3), (6, 2), (8, 3), (11, 5)),
            ((0, 2), (3, 3), (6, 4), (10, 2), (12, 4)),
            ((2, 2), (4, 2), (6, 3), (10, 2), (12, 4)),
            ((0, 4), (6, 2), (8, 3), (11, 3), (14, 2)),
        ),
    ),
    drum_vel=0.75,
    chord_gate=0.75,
    strum=0.02,
)
FEELS["Jazz/Swing"] = replace(
    FEELS["Jazz"],
    grooves=(
        {KICK: [0, 8], PEDAL_HAT: [4, 12], RIDE: [0, 4, 6, 8, 12, 14]},
        {KICK: [0, 4, 8, 12], SNARE: [14], RIDE: [0, 4, 6, 8, 12, 14]},
        {KICK: [0, 8], SNARE: [6], PEDAL_HAT: [4, 12], RIDE: _EVEN},
    ),
    progressions=_loops("0525 0422 1150 5250 1250"),
    minor_progressions=_loops("1214 1104 4041 1204 1114"),
    bass=("walking",),
    drum_vel=0.9,
    stab=True,
    chord_gate=0.4,
)
FEELS["EDM/House"] = replace(
    FEELS["EDM"],
    grooves=(
        {KICK: [0, 4, 8, 12], CLAP: [4, 12], OPEN_HAT: [2, 6, 10, 14]},
        {
            KICK: [0, 4, 8, 12],
            CLAP: [4, 12],
            HAT: _SIXTEENTHS,
            OPEN_HAT: [2, 6, 10, 14],
        },
        {KICK: [0, 4, 8, 12], SNARE: [4, 12], SHAKER: _SIXTEENTHS},
    ),
    progressions=_loops("0151 5101 1110 0145 1035"),
    minor_progressions=_loops("0626 0662 0362 6065 6060"),
    bass=("offbeat", "offbeat", "bounce"),
    colours=("seventh", "ninth", "add9", "triad"),
    seventh=0.5,
    voicing="open",
)
FEELS["EDM/Trance"] = replace(
    FEELS["EDM"],
    grooves=(
        {
            KICK: [0, 4, 8, 12],
            CLAP: [4, 12],
            OPEN_HAT: [2, 6, 10, 14],
            HAT: _SIXTEENTHS,
        },
        {KICK: [0, 4, 8, 12], SNARE: [4, 12], OPEN_HAT: [2, 6, 10, 14]},
        {KICK: [0, 4, 8, 12], CLAP: [12], HAT: _EVEN, RIDE: [2, 6, 10, 14]},
    ),
    progressions=_loops("5340 5350 4553 5040 0345"),
    minor_progressions=_loops("5360 3650 5066 3660 6230"),
    bass=("pump", "skip", "pump"),
    hook=replace(
        FEELS["EDM"].hook,
        rhythms=(
            *FEELS["EDM"].hook.rhythms,
            ((0, 2), (2, 2), (4, 2), (6, 2), (8, 2), (10, 2), (12, 2), (14, 2)),
            ((0, 3), (3, 3), (6, 2), (8, 3), (11, 3), (14, 2)),
        ),
        repeat=0.25,
        span=(4, 7),
    ),
    colours=("sus2", "add9", "triad", "sus4"),
    chord_spans=(2, 2, 1),
)
FEELS["Pop/Dance"] = replace(
    FEELS["Pop"],
    grooves=(
        {KICK: [0, 4, 8, 12], CLAP: [4, 12], OPEN_HAT: [2, 6, 10, 14]},
        {
            KICK: [0, 4, 8, 12],
            SNARE: [4, 12],
            HAT: _SIXTEENTHS,
            TAMBOURINE: [4, 12],
        },
        {KICK: [0, 4, 8, 12], CLAP: [4, 12], HAT: _EVEN, SHAKER: _SIXTEENTHS},
    ),
    progressions=_loops("0415 1045 5034 1445 4500"),
    minor_progressions=_loops("0625 5036 2566 2630 2650"),
    bass=("octaves", "offbeat", "bounce", "octaves"),
    hook=replace(FEELS["Pop"].hook, repeat=0.3, gate=0.7, register=76),
    chord_gate=0.5,
    stab=True,
    voicing="stack",
    strum=0.0,
)
FEELS["Pop/Ballad"] = replace(
    FEELS["Pop"],
    grooves=(
        {KICK: [0, 10], SIDE_STICK: [8], HAT: _EVEN},
        {KICK: [0, 6], SNARE: [8], HAT: [0, 4, 8, 12]},
        {KICK: [0], SNARE: [8], RIDE: _EVEN},
    ),
    progressions=_loops("0513 0115 5135 5145 0153"),
    minor_progressions=_loops("0532 2056 0325 0565 2553"),
    bass=("two", "sparse", "lazy"),
    hook=replace(
        FEELS["Pop"].hook,
        rhythms=(
            ((0, 3), (3, 1), (4, 4), (8, 3), (11, 1), (12, 4)),
            ((0, 2), (2, 2), (4, 4), (8, 2), (10, 2), (12, 4)),
            ((0, 4), (4, 2), (6, 2), (8, 4), (12, 2), (14, 2)),
            ((2, 2), (4, 3), (7, 1), (8, 2), (10, 6)),
            ((0, 3), (3, 3), (6, 2), (8, 6), (14, 2)),
        ),
        min_notes=5,
        leaps=(3, 4, 5),
        register=72,
    ),
    colours=("add9", "triad", "sus4", "seventh"),
    seventh=0.3,
    drum_vel=0.8,
    fills=("none", "rim"),
    fill="none",
    crash=False,
    chord_spans=(2, 2, 1),
    chord_gate=1.0,
    strum=0.035,
    voicing="open",
)
FEELS["Rock/Indie"] = replace(
    FEELS["Rock"],
    grooves=(
        {KICK: [0, 6, 8], SNARE: [4, 12], HAT: _SIXTEENTHS},
        {KICK: [0, 3, 8, 10], SNARE: [4, 12], TAMBOURINE: _EVEN},
        {KICK: [0, 8, 9], SNARE: [4, 12], RIDE: _EVEN, OPEN_HAT: [14]},
    ),
    progressions=_loops("3014 1035 1034 1434 1045"),
    minor_progressions=_loops("0346 0345 0446 6340 6620"),
    bass=("eighths", "syncopated", "octaves"),
    colours=("add9", "sus2", "triad", "sus4"),
    power_chords=False,
    drum_vel=1.0,
    bass_gate=0.75,
    chord_gate=0.8,
    strum=0.02,
)
FEELS["Rock/Metal"] = replace(
    FEELS["Rock"],
    grooves=(
        {KICK: _SIXTEENTHS, SNARE: [4, 12], HAT: _EVEN},
        {KICK: [0, 1, 2, 3, 8, 9, 10, 11], SNARE: [4, 12], RIDE: _EVEN},
        {KICK: [0, 3, 6, 8, 11, 14], SNARE: [4, 12], HAT: [0, 4, 8, 12]},
    ),
    progressions=_loops("0011 1100 1004 0143 0115"),
    minor_progressions=_loops("0311 0110 1120 0101 1001"),
    bass=("gallop", "chug", "gallop"),
    hook=replace(FEELS["Rock"].hook, repeat=0.4, leaps=(3, 4)),
    drum_vel=1.15,
    fills=("toms_down", "roll"),
    fill="toms_down",
    bass_gate=0.45,
    home_modes=("Minor", "Phrygian"),
)
FEELS["Hip-Hop/Drill"] = replace(
    FEELS["Hip-Hop"],
    grooves=(
        {KICK: [0, 7, 11], SNARE: [6, 14], HAT: [0, 3, 6, 8, 11, 14]},
        {KICK: [0, 10, 13], SNARE: [6, 14], HAT: [0, 2, 3, 6, 8, 10, 11, 14]},
        {KICK: [0, 3, 11], CLAP: [6, 14], HAT: [0, 3, 6, 9, 12, 14]},
    ),
    swing=0.0,
    progressions=_loops("2025 5052 2225 2211 2045"),
    minor_progressions=_loops("0151 0153 1605 5516 1501"),
    bass=("808", "drop", "808"),
    hat_rolls=((14, 2, 3), (6, 2, 3), (10, 1, 3)),
    roll_chance=0.45,
    bass_on_kicks=True,
    bass_jump=0.4,
    home_modes=("Minor", "Phrygian"),
    drum_vel=1.08,
)
FEELS["Hip-Hop/G-Funk"] = replace(
    FEELS["Hip-Hop"],
    grooves=(
        {KICK: [0, 6, 10], CLAP: [4, 12], HAT: _EVEN, OPEN_HAT: [14]},
        {KICK: [0, 3, 8, 10], SNARE: [4, 12], HAT: _SIXTEENTHS},
        {KICK: [0, 10], CLAP: [4, 12], SHAKER: _EVEN, TAMBOURINE: [4, 12]},
    ),
    swing=0.3,
    progressions=_loops("1040 1044 1314 0440 4310"),
    minor_progressions=_loops("3230 3360 3300 3353 3003"),
    bass=("syncopated", "bounce", "lazy"),
    hook=replace(FEELS["Hip-Hop"].hook, leaps=(3, 4, 5), register=76),
    seventh=0.7,
    colours=("seventh", "ninth", "ninth"),
)
FEELS["Lo-Fi/Bedroom"] = replace(
    FEELS["Lo-Fi"],
    grooves=(
        {KICK: [0, 8, 10], SNARE: [4, 12], HAT: _EVEN},
        {KICK: [0, 7], SNARE: [4, 12], TAMBOURINE: [2, 6, 10, 14]},
        {KICK: [0, 10], SIDE_STICK: [4, 12], SHAKER: _SIXTEENTHS},
    ),
    swing=0.2,
    progressions=_loops("0323 2330 2540 2234 3500"),
    minor_progressions=_loops("2532 2322 2552 5322 3025"),
    bass=("two", "eighths", "lazy"),
    colours=("add9", "seventh", "sus2", "triad"),
    seventh=0.5,
    strum=0.03,
)
FEELS["Lo-Fi/Vapor"] = replace(
    FEELS["Lo-Fi"],
    grooves=(
        {KICK: [0, 8], CLAP: [4, 12], HAT: _EVEN},
        {KICK: [0, 6, 8], SNARE: [4, 12], OPEN_HAT: [2, 6, 10, 14]},
        {KICK: [0, 4, 8, 12], CLAP: [4, 12], SHAKER: _EVEN},
    ),
    swing=0.15,
    progressions=_loops("3141 3344 1314 1514 3311"),
    minor_progressions=_loops("3424 4245 3344 3303 4342"),
    bass=("octaves", "two", "eighths"),
    hook=replace(FEELS["Lo-Fi"].hook, repeat=0.25, gate=0.9),
    voicing="stack",
)
FEELS["Jazz/Fusion"] = replace(
    FEELS["Jazz"],
    grooves=(
        {KICK: [0, 6, 10], SNARE: [4, 12], HAT: _SIXTEENTHS},
        {KICK: [0, 3, 8, 11], SNARE: [4, 12], RIDE: _EVEN, PEDAL_HAT: [4, 12]},
        {KICK: [0, 7, 10], SNARE: [4, 9, 12], HAT: _EVEN},
    ),
    swing=0.15,
    progressions=_loops("0202 0332 2200 0520 2212"),
    minor_progressions=_loops("1231 3013 3131 1313 1133"),
    bass=("syncopated", "push", "walking"),
    hook=replace(FEELS["Jazz"].hook, repeat=0.15, leaps=(3, 4, 5)),
    drum_vel=0.95,
    chord_gate=0.6,
    voicing="open",
)
FEELS["Jazz/Ballad"] = replace(
    FEELS["Jazz"],
    grooves=(
        {KICK: [0], SIDE_STICK: [8], RIDE: _EVEN},
        {KICK: [0, 10], PEDAL_HAT: [4, 12], RIDE: [0, 4, 8, 12]},
        {KICK: [0], SNARE: [12], RIDE: [0, 4, 6, 8, 12, 14]},
    ),
    swing=0.6,
    progressions=_loops("0254 0203 5435 4025 0240"),
    minor_progressions=_loops("1425 4651 4251 4611 5542"),
    bass=("two", "sparse"),
    hook=replace(FEELS["Jazz"].hook, min_notes=4, max_notes=6),
    drum_vel=0.65,
    chord_spans=(2, 2, 1),
    chord_gate=1.0,
)
FEELS["EDM/Dubstep"] = replace(
    FEELS["EDM"],
    grooves=(
        {KICK: [0, 10], SNARE: [8], HAT: _EVEN},
        {KICK: [0, 3], SNARE: [8], CLAP: [8], HAT: [2, 6, 10, 14]},
        {KICK: [0, 14], SNARE: [8], HAT: _SIXTEENTHS},
    ),
    progressions=_loops("5545 4433 5535 5455 4551"),
    minor_progressions=_loops("0060 6000 6365 6650 6602"),
    bass=("stutter", "drop", "sub"),
    hat_rolls=((12, 2, 4), (14, 2, 3)),
    roll_chance=0.3,
    drum_vel=1.12,
    home_modes=("Minor", "Phrygian"),
)
FEELS["EDM/Future Bass"] = replace(
    FEELS["EDM"],
    grooves=(
        {KICK: [0, 7, 10], SNARE: [8], HAT: _EVEN},
        {KICK: [0, 10], CLAP: [8], HAT: [2, 6, 10, 14], SHAKER: _SIXTEENTHS},
        {KICK: [0, 6, 10], SNARE: [8], CLAP: [8], OPEN_HAT: [14]},
    ),
    progressions=_loops("3402 3043 3454 2403 4021"),
    minor_progressions=_loops("5632 3056 6325 5223 5652"),
    bass=("drop", "808", "sub"),
    colours=("ninth", "add9", "seventh", "sus2"),
    seventh=0.6,
    chord_gate=0.55,
    voicing="open",
)
FEELS["EDM/Techno"] = replace(
    FEELS["EDM"],
    grooves=(
        {KICK: [0, 4, 8, 12], HAT: [2, 6, 10, 14], RIDE: _EVEN},
        {KICK: [0, 4, 8, 12], CLAP: [12], HAT: _SIXTEENTHS},
        {
            KICK: [0, 4, 8, 12],
            SNARE: [4, 12],
            OPEN_HAT: [2, 6, 10, 14],
            SHAKER: _EVEN,
        },
    ),
    progressions=_loops("0104 0301 0044 4000 0341"),
    minor_progressions=_loops("0303 3203 0200 3000 0336"),
    bass=("pump", "offbeat", "skip"),
    hook=replace(FEELS["EDM"].hook, span=(3, 5), repeat=0.5),
    colours=("triad", "sus2", "sus4"),
    chord_gate=0.3,
)
FEELS["Phonk/Drift"] = replace(
    FEELS["Phonk"],
    grooves=(
        {KICK: [0, 10], CLAP: [8], HAT: _SIXTEENTHS, COWBELL: [3, 11]},
        {KICK: [0, 3, 10], CLAP: [8], HAT: _EVEN, OPEN_HAT: [14]},
        {KICK: [0, 6, 10], CLAP: [8], HAT: _SIXTEENTHS},
    ),
    progressions=_loops("0550 5010 5500 0530 0100"),
    minor_progressions=_loops("0024 0043 2004 0023 0406"),
    hook=replace(
        FEELS["Phonk"].hook,
        rhythms=(
            ((0, 2), (3, 1), (4, 2), (8, 2), (10, 2), (12, 4)),
            ((0, 2), (2, 2), (4, 2), (6, 2), (8, 2), (11, 1), (12, 4)),
            ((0, 3), (3, 1), (4, 2), (6, 2), (8, 3), (11, 1), (12, 4)),
            ((0, 2), (2, 2), (5, 1), (6, 2), (8, 2), (10, 2), (14, 2)),
        ),
        repeat=0.25,
        span=(3, 5),
        leaps=(3, 4),
        room=(-3, 4),
        min_notes=5,
    ),
    roll_chance=0.7,
)
FEELS["Phonk/Brazilian"] = replace(
    FEELS["Phonk"],
    grooves=(
        {KICK: [0, 3, 8, 11], CLAP: [6, 14], HAT: _EVEN},
        {KICK: [0, 3, 6, 10], SNARE: [8], CLAP: [8, 14], HAT: [2, 6, 10, 14]},
        {KICK: [0, 3, 7, 10], CLAP: [4, 12], COWBELL: [2, 6, 10, 14]},
    ),
    progressions=_loops("0004 0100 0450 0440 4003"),
    minor_progressions=_loops("0004 4300 4600 0440 0420"),
    bass=("stutter", "sub"),
    hook=replace(
        FEELS["Phonk"].hook,
        rhythms=(
            ((0, 1), (3, 1), (6, 1), (8, 1), (10, 1), (11, 1), (14, 2)),
            ((0, 2), (3, 2), (6, 2), (8, 2), (11, 2), (14, 2)),
            ((0, 1), (1, 1), (3, 1), (6, 2), (8, 1), (9, 1), (11, 1), (14, 2)),
        ),
        repeat=0.3,
        span=(3, 5),
        min_notes=6,
    ),
    roll_chance=0.3,
)
FEELS["Phonk/Wave"] = replace(
    FEELS["Phonk"],
    grooves=(
        {KICK: [0, 10], CLAP: [8], HAT: _EVEN, OPEN_HAT: [14]},
        {KICK: [0, 7], SNARE: [8], HAT: [0, 4, 8, 12], SHAKER: _EVEN},
        {KICK: [0, 11], CLAP: [8], HAT: [2, 6, 10, 14]},
    ),
    progressions=_loops("0023 0230 0042 2001 0303"),
    minor_progressions=_loops("0025 0602 0020 2005 0056"),
    hook=replace(
        FEELS["Phonk"].hook,
        rhythms=(
            ((0, 4), (4, 2), (6, 2), (8, 6), (14, 2)),
            ((0, 2), (2, 2), (4, 4), (8, 4), (12, 4)),
            ((0, 3), (3, 3), (6, 2), (8, 3), (11, 5)),
            ((2, 2), (4, 4), (8, 2), (10, 2), (12, 4)),
        ),
        repeat=0.15,
        span=(4, 7),
        leaps=(3, 4, 5),
        room=(-4, 5),
        min_notes=4,
        register=65,
    ),
    power_chords=False,
    colours=("seventh", "add9", "ninth"),
    seventh=0.6,
    drum_vel=0.95,
    roll_chance=0.3,
    chord_gate=1.0,
)
DEFAULT_FEEL = "Pop"
HOME_CHORD = 0
DEPARTING_KINDS = ("bridge", "break")
OPENING_KIND = "intro"
OPENS_AT_HOME = 0.4
HOOK_KIND = "chorus"
HOOK_BARS = 3


@cache
def _blend_feel(names):
    lead, *others = (FEELS[name] for name in names)
    rhythms = [
        rhythm
        for other in others
        for rhythm in other.hook.rhythms
        if lead.hook.min_notes <= len(rhythm) <= lead.hook.max_notes
    ]
    return replace(
        lead,
        grooves=blended(lead.grooves, (o.grooves for o in others)),
        progressions=blended(
            lead.progressions, (o.progressions for o in others)
        ),
        minor_progressions=blended(
            lead.minor_progressions or lead.progressions,
            (o.minor_progressions or o.progressions for o in others),
        ),
        bass=blended(lead.bass, (o.bass for o in others)),
        chord_hits=blended(lead.chord_hits, (o.chord_hits for o in others)),
        fills=blended(lead.fills, (o.fills for o in others)),
        hat_rolls=blended(lead.hat_rolls, (o.hat_rolls for o in others)),
        hook=replace(lead.hook, rhythms=blended(lead.hook.rhythms, (rhythms,))),
    )


def feel_for(style):
    if style in FEELS:
        return FEELS[style]
    names = tuple(name for name in parts(style) if name in FEELS)
    if not names:
        return FEELS[DEFAULT_FEEL]
    if len(names) == 1:
        return FEELS[names[0]]
    return _blend_feel(names)


def groove_for(rng, style):
    pattern = rng.choice(feel_for(style).grooves)
    return {pitch: list(steps) for pitch, steps in pattern.items()}


def progression_for(rng, style, kind, minor=False):
    feel = feel_for(style)
    pool = (feel.minor_progressions if minor else ()) or feel.progressions
    if feel.hook_holds and kind == HOOK_KIND:
        pool = [p for p in pool if len(set(p)) < len(p)] or pool
    chords = list(rng.choice(pool))
    if kind in ("bridge", "break"):
        shift = rng.choice((1, 2))
        chords = chords[shift:] + chords[:shift]
    return chords


def _turned(chords, turn):
    return chords[turn:] + chords[:turn]


def _kept(turns, chords, fits):
    return [t for t in turns if fits(_turned(chords, t))] or turns


def lay_out(rng, style, kind, chords, anchored=False):
    feel = feel_for(style)
    chords = list(chords)
    turns = list(range(len(chords)))
    span = 1 if kind == HOOK_KIND else rng.choice(feel.chord_spans)
    if kind in DEPARTING_KINDS:
        turns = _kept(turns, chords, lambda c: c[0] != HOME_CHORD)
    if feel.hook_holds and kind == HOOK_KIND:
        turns = _kept(turns, chords, _held)
    opening = kind == OPENING_KIND and rng.random() < OPENS_AT_HOME
    turn = turns[0] if anchored or opening else rng.choice(turns)
    return settle(style, kind, _turned(chords, turn)), span


def _held(chords):
    return len(set(chords[:HOOK_BARS])) < HOOK_BARS


def settle(style, kind, chords):
    chords = list(chords)
    if kind in DEPARTING_KINDS and chords[0] == HOME_CHORD:
        away = [t for t, chord in enumerate(chords) if chord != HOME_CHORD]
        chords = _turned(chords, away[0]) if away else chords
    if kind == HOOK_KIND and feel_for(style).hook_holds and not _held(chords):
        chords[1] = chords[0]
    return chords


def spread(chords, span):
    return [chord for chord in chords for _ in range(span)]


def apply_swing(instruments, bpm, swing):
    if swing <= 0:
        return
    beat = 60.0 / bpm
    eps = beat * 0.04
    for inst in instruments:
        for note in inst.notes:
            pos = (note.start / beat) % 1.0
            if abs(pos - 0.5) * beat < eps:
                shift = swing * _TRIPLET * beat
            elif min(abs(pos - 0.25), abs(pos - 0.75)) * beat < eps:
                shift = swing * _TRIPLET * beat / 2
            else:
                continue
            note.start += shift
            note.end += shift


def apply_strum(inst, strum):
    if strum <= 0:
        return
    groups = {}
    for note in inst.notes:
        groups.setdefault(round(note.start, 3), []).append(note)
    for notes in groups.values():
        for index, note in enumerate(sorted(notes, key=lambda n: n.pitch)):
            shift = min(index * strum, (note.end - note.start) / 2)
            note.start += shift
