from dataclasses import dataclass, field
from functools import cache

DEFAULT_GENRE = "Pop"
BLEND_JOIN = " + "
FLAVOR_JOIN = "/"

PITCHED_ROLES = (
    "melody",
    "chords",
    "bass",
    "pad",
    "arp",
    "pluck",
    "counter",
)


KIT_STANDARD = 0
KIT_ROOM = 8
KIT_POWER = 16
KIT_ELECTRONIC = 24
KIT_808 = 25
KIT_DANCE = 26
KIT_JAZZ = 32
KIT_BRUSH = 40
KNOWN_KITS = (
    KIT_STANDARD,
    KIT_ROOM,
    KIT_POWER,
    KIT_ELECTRONIC,
    KIT_808,
    KIT_DANCE,
    KIT_JAZZ,
    KIT_BRUSH,
)


CHIPTUNE_PROGRAMS = (80, 81)


@dataclass(frozen=True)
class GenreProfile:
    name: str
    programs: dict
    kit: int
    texture_long: dict
    texture_short: dict
    extras: dict = field(default_factory=dict)
    kits: tuple = ()


def _p(name, programs, kit, texture_long, texture_short, kits=()):
    return GenreProfile(
        name, programs, kit, texture_long, texture_short, kits=kits
    )


GENRES = {
    "Pop": _p(
        "Pop",
        {
            "melody": (
                0,
                4,
                11,
                27,
                25,
                5,
                73,
                22,
                1,
                56,
                65,
                71,
                79,
                82,
                85,
                78,
            ),
            "chords": (0, 4, 25, 27, 5, 24, 1, 2, 6, 16, 46),
            "bass": (33, 34, 35, 38, 32, 36, 39),
            "pad": (89, 88, 50, 49, 48, 52, 53, 91, 92, 94),
            "arp": (46, 12, 24, 8, 108, 10, 13, 45, 11),
            "pluck": (24, 45, 12, 46, 108, 25, 105, 107, 10, 114),
            "counter": (40, 73, 41, 71, 68, 56, 42, 60, 69, 74),
        },
        KIT_STANDARD,
        {
            "Violin": 40,
            "Cello": 42,
            "String Ensemble": 48,
            "Slow Strings": 49,
            "Synth Strings": 50,
            "Choir Aahs": 52,
            "Warm Pad": 89,
        },
        {
            "Acoustic Piano": 0,
            "Electric Piano": 4,
            "Steel Guitar": 25,
            "Nylon Guitar": 24,
            "Marimba": 12,
            "Harp": 46,
            "Vibraphone": 11,
            "Pizzicato Strings": 45,
            "Kalimba": 108,
        },
        (KIT_ROOM, KIT_POWER),
    ),
    "Rock": _p(
        "Rock",
        {
            "melody": (29, 30, 27, 28, 18, 25, 31, 26, 22, 56, 65, 64),
            "chords": (29, 30, 27, 25, 18, 16, 17, 19, 24, 3, 2),
            "bass": (34, 33, 35, 32, 36, 37),
            "pad": (18, 16, 17, 48, 49, 61, 50, 62, 20),
            "arp": (27, 25, 28, 24, 26, 31, 3),
            "pluck": (28, 29, 25, 27, 24, 105, 31),
            "counter": (18, 16, 40, 61, 42, 57, 60, 66, 22, 109),
        },
        KIT_POWER,
        {
            "Rock Organ": 18,
            "Tonewheel Organ": 16,
            "String Ensemble": 48,
            "Slow Strings": 49,
            "Violin": 40,
            "Cello": 42,
            "Brass Section": 61,
            "Applause": 126,
        },
        {
            "Steel Guitar": 25,
            "Clean Guitar": 27,
            "Muted Guitar": 28,
            "Overdrive Guitar": 29,
            "Acoustic Piano": 0,
            "Honky-Tonk Piano": 3,
            "Clavinet": 7,
            "Guitar Fret Noise": 120,
        },
        (KIT_STANDARD, KIT_ROOM),
    ),
    "Hip-Hop": _p(
        "Hip-Hop",
        {
            "melody": (
                4,
                5,
                11,
                8,
                14,
                9,
                73,
                75,
                0,
                72,
                76,
                79,
                85,
                12,
                10,
                104,
                111,
            ),
            "chords": (4, 5, 2, 0, 11, 48, 7, 16, 89, 90),
            "bass": (38, 39, 33, 34, 35, 36),
            "pad": (89, 94, 91, 99, 92, 52, 88, 95, 53, 50),
            "arp": (8, 9, 10, 108, 11, 12, 13, 14, 98),
            "pluck": (9, 10, 112, 108, 45, 46, 107, 24, 106),
            "counter": (53, 54, 41, 73, 52, 40, 42, 66, 71, 75),
        },
        KIT_808,
        {
            "Warm Pad": 89,
            "Halo Pad": 94,
            "Space Voice": 91,
            "Synth Strings": 50,
            "Choir Aahs": 52,
            "Voice Oohs": 53,
            "Bowed Glass": 92,
            "Atmosphere": 99,
        },
        {
            "Electric Piano": 4,
            "FM Electric Piano": 5,
            "Vibraphone": 11,
            "Music Box": 10,
            "Celeste": 8,
            "Kalimba": 108,
            "Glockenspiel": 9,
            "Clavinet": 7,
            "Telephone": 124,
        },
        (KIT_ELECTRONIC, KIT_ROOM),
    ),
    "Lo-Fi": _p(
        "Lo-Fi",
        {
            "melody": (4, 5, 11, 24, 0, 8, 73, 10, 75, 26, 108, 1, 79, 71, 77),
            "chords": (4, 2, 0, 24, 5, 11, 3, 26, 16, 7),
            "bass": (35, 33, 32, 34, 43, 36),
            "pad": (88, 89, 49, 52, 92, 53, 48, 94, 95, 91),
            "arp": (46, 10, 24, 8, 108, 11, 12, 13, 107),
            "pluck": (24, 10, 11, 46, 108, 25, 45, 105, 107, 112, 15),
            "counter": (11, 71, 53, 73, 65, 66, 69, 74, 41, 42),
        },
        KIT_ROOM,
        {
            "Warm Pad": 89,
            "Fantasia": 88,
            "Slow Strings": 49,
            "Voice Oohs": 53,
            "Viola": 41,
            "Cello": 42,
            "Seashore": 122,
            "Bird Tweet": 123,
        },
        {
            "Electric Piano": 4,
            "Nylon Guitar": 24,
            "Vibraphone": 11,
            "Music Box": 10,
            "Kalimba": 108,
            "Harp": 46,
            "Acoustic Piano": 0,
            "Celeste": 8,
        },
        (KIT_BRUSH, KIT_STANDARD),
    ),
    "Jazz": _p(
        "Jazz",
        {
            "melody": (
                65,
                66,
                56,
                59,
                11,
                26,
                71,
                64,
                67,
                68,
                57,
                60,
                73,
                0,
                22,
            ),
            "chords": (0, 26, 4, 11, 5, 1, 2, 16, 17, 7),
            "bass": (32, 33, 35, 43, 34),
            "pad": (49, 89, 52, 48, 60, 61, 53, 44, 50, 62),
            "arp": (11, 26, 0, 46, 12, 8, 13, 1),
            "pluck": (26, 28, 11, 45, 24, 46, 12, 105),
            "counter": (71, 73, 66, 59, 56, 65, 57, 58, 64, 69, 70, 110),
        },
        KIT_JAZZ,
        {
            "Slow Strings": 49,
            "Cello": 42,
            "Viola": 41,
            "Clarinet": 71,
            "Flute": 73,
            "Voice Oohs": 53,
            "French Horns": 60,
        },
        {
            "Acoustic Piano": 0,
            "Jazz Guitar": 26,
            "Vibraphone": 11,
            "Marimba": 12,
            "Muted Trumpet": 59,
            "Harp": 46,
            "Pizzicato Strings": 45,
            "Electric Piano": 4,
        },
        (KIT_BRUSH, KIT_ROOM),
    ),
    "EDM": _p(
        "EDM",
        {
            "melody": (81, 80, 87, 62, 90, 84, 82, 83, 85, 86, 63, 98),
            "chords": (62, 81, 90, 86, 50, 88, 63, 95, 51, 55),
            "bass": (38, 39, 34, 36, 81, 33),
            "pad": (89, 95, 91, 94, 50, 88, 92, 93, 96, 97, 99, 101),
            "arp": (98, 100, 9, 112, 84, 80, 81, 83, 13, 103),
            "pluck": (80, 83, 98, 45, 84, 13, 112, 108),
            "counter": (81, 54, 84, 85, 82, 86, 91, 102),
        },
        KIT_DANCE,
        {
            "Warm Pad": 89,
            "Halo Pad": 94,
            "Sweep Pad": 95,
            "Space Voice": 91,
            "Synth Strings": 50,
            "Saw Lead": 81,
            "Polysynth": 90,
            "Choir Aahs": 52,
            "Reverse Cymbal": 119,
            "Helicopter": 125,
        },
        {
            "Square Lead": 80,
            "Chiffer Lead": 83,
            "Crystal": 98,
            "Brightness": 100,
            "Glockenspiel": 9,
            "Marimba": 12,
            "Electric Piano": 4,
            "Synth Brass": 62,
        },
        (KIT_ELECTRONIC, KIT_808),
    ),
    "Phonk": _p(
        "Phonk",
        {
            "melody": (113,),
            "chords": (19, 52, 48, 0, 49, 20, 16, 17, 21, 23, 44, 42),
            "bass": (87,),
            "pad": (91, 53, 94, 92, 95, 52, 96, 97, 102, 103, 89),
            "arp": (115, 113, 117, 47, 118, 116),
            "pluck": (115, 113, 117, 45, 116, 118, 28, 106, 107),
            "counter": (53, 54, 52, 85, 91, 102),
        },
        KIT_808,
        {
            "Space Voice": 91,
            "Halo Pad": 94,
            "Choir Aahs": 52,
            "Voice Oohs": 53,
            "Synth Voice": 54,
            "Church Organ": 19,
            "Slow Strings": 49,
            "Breath Noise": 121,
        },
        {
            "Agogo": 113,
            "Woodblock": 115,
            "Melodic Tom": 117,
            "Synth Drum": 118,
            "Timpani": 47,
            "Pizzicato Strings": 45,
            "Muted Guitar": 28,
            "Gunshot": 127,
        },
        (KIT_ELECTRONIC, KIT_DANCE),
    ),
}


GENRES["Phonk/Memphis"] = _p(
    "Phonk/Memphis",
    {
        **GENRES["Phonk"].programs,
        "melody": (0, 1, 19, 14, 20, 21),
        "chords": (48, 49, 52, 19, 42, 44, 20),
        "arp": (113, 115, 117),
        "pluck": (113, 117, 45),
    },
    KIT_808,
    GENRES["Phonk"].texture_long,
    GENRES["Phonk"].texture_short,
    kits=GENRES["Phonk"].kits,
)
GENRES["Phonk/House"] = _p(
    "Phonk/House",
    {
        **GENRES["Phonk"].programs,
        "chords": (90, 89, 50, 19),
        "pad": (89, 91, 95, 50),
    },
    KIT_808,
    GENRES["Phonk"].texture_long,
    GENRES["Phonk"].texture_short,
    kits=(KIT_DANCE, KIT_ELECTRONIC),
)


def _flavor(name, kit, kits, **programs):
    base = GENRES[name.split(FLAVOR_JOIN)[0]]
    GENRES[name] = _p(
        name,
        {**base.programs, **programs},
        kit,
        base.texture_long,
        base.texture_short,
        kits=kits,
    )


_flavor(
    "Pop/Synth",
    KIT_ELECTRONIC,
    (KIT_DANCE, KIT_STANDARD),
    melody=(87, 84, 62, 90, 82, 4),
    chords=(90, 62, 50, 88, 5, 4),
    bass=(38, 39, 87, 34, 33),
    pad=(88, 89, 90, 95, 91, 50),
    arp=(98, 84, 9, 5),
)
_flavor(
    "Pop/Acoustic",
    KIT_ROOM,
    (KIT_BRUSH, KIT_STANDARD),
    melody=(73, 24, 25, 0, 71, 40, 46, 22, 75),
    chords=(25, 24, 0, 46, 1, 105),
    bass=(32, 33, 35, 43, 34),
    pad=(48, 49, 52, 53, 42, 41),
    arp=(24, 25, 46, 12, 108, 107),
    pluck=(24, 25, 46, 45, 105, 107, 110),
)
_flavor(
    "Rock/Punk",
    KIT_POWER,
    (KIT_STANDARD, KIT_ROOM),
    melody=(30, 29, 27, 31, 18, 62),
    chords=(30, 29, 31, 27, 18),
    bass=(34, 33, 35, 36, 37),
)
_flavor(
    "Rock/Blues",
    KIT_ROOM,
    (KIT_STANDARD, KIT_BRUSH),
    melody=(26, 27, 22, 65, 66, 29, 16),
    chords=(16, 17, 18, 0, 3, 26, 27),
    bass=(32, 33, 34, 35, 43),
    counter=(22, 65, 66, 56, 61, 16),
)
_flavor(
    "Hip-Hop/Boom Bap",
    KIT_STANDARD,
    (KIT_ROOM, KIT_BRUSH),
    melody=(0, 48, 61, 56, 57, 11, 4, 71, 66),
    chords=(0, 4, 48, 61, 19, 11, 2),
    bass=(32, 33, 35, 43, 34),
    pad=(48, 49, 61, 52, 89, 53),
    counter=(56, 57, 61, 65, 66, 71, 60),
)
_flavor(
    "Hip-Hop/Trap",
    KIT_808,
    (KIT_ELECTRONIC, KIT_DANCE),
    melody=(9, 10, 14, 73, 108, 112, 11, 8, 79),
    chords=(89, 90, 4, 52, 48, 11),
    bass=(38, 39, 87, 34),
    pad=(89, 94, 91, 52, 53, 99),
)
_flavor(
    "Lo-Fi/Jazzhop",
    KIT_BRUSH,
    (KIT_JAZZ, KIT_ROOM),
    melody=(4, 66, 65, 11, 56, 59, 73, 26),
    chords=(4, 5, 26, 0, 11, 16),
    bass=(32, 35, 33, 43, 34),
    counter=(66, 65, 59, 71, 73, 11),
)
_flavor(
    "Lo-Fi/Ambient",
    KIT_ROOM,
    (KIT_BRUSH, KIT_ELECTRONIC),
    melody=(108, 46, 10, 8, 11, 79, 75, 92),
    chords=(88, 89, 92, 4, 46, 94),
    bass=(38, 35, 32, 39, 43),
    pad=(88, 89, 92, 94, 95, 91, 99, 101),
    arp=(46, 108, 10, 8, 11, 112),
)
_flavor(
    "Jazz/Bossa",
    KIT_BRUSH,
    (KIT_JAZZ, KIT_ROOM),
    melody=(73, 24, 65, 11, 66, 22, 71, 0),
    chords=(24, 0, 4, 11, 26),
    bass=(32, 33, 35, 43, 34),
    pad=(48, 49, 52, 53, 73, 89),
    pluck=(24, 25, 46, 11, 12, 45),
)
_flavor(
    "Jazz/Swing",
    KIT_JAZZ,
    (KIT_BRUSH, KIT_ROOM),
    melody=(56, 57, 65, 66, 71, 61, 64, 59),
    chords=(61, 57, 0, 26, 16, 62),
    bass=(32, 33, 35, 43, 34),
    counter=(60, 57, 58, 64, 67, 61, 65),
)
_flavor(
    "EDM/House",
    KIT_DANCE,
    (KIT_ELECTRONIC, KIT_808),
    melody=(0, 4, 81, 90, 87, 62, 5),
    chords=(0, 4, 90, 16, 5, 62),
    bass=(38, 39, 33, 34, 87),
    pad=(89, 90, 95, 50, 52, 91),
)
_flavor(
    "EDM/Trance",
    KIT_DANCE,
    (KIT_ELECTRONIC, KIT_808),
    melody=(81, 80, 84, 90, 62, 86, 82),
    chords=(90, 81, 50, 62, 95, 51),
    bass=(38, 39, 81, 87, 34),
    pad=(95, 89, 94, 50, 91, 92, 101),
    arp=(81, 80, 98, 84, 100, 9),
)
_flavor(
    "Pop/Dance",
    KIT_DANCE,
    (KIT_ELECTRONIC, KIT_STANDARD),
    melody=(4, 0, 62, 56, 87, 85),
    chords=(0, 4, 90, 62, 61, 16),
    bass=(38, 39, 34, 36, 33),
    pad=(50, 48, 89, 90, 95),
    arp=(98, 12, 9, 46),
)
_flavor(
    "Pop/Ballad",
    KIT_ROOM,
    (KIT_BRUSH, KIT_STANDARD),
    melody=(0, 40, 73, 48, 71, 68, 1, 52),
    chords=(0, 1, 2, 48, 49, 46, 25),
    bass=(32, 33, 35, 43, 42),
    pad=(48, 49, 50, 52, 53, 89, 42),
    counter=(40, 42, 41, 71, 73, 68, 60),
)
_flavor(
    "Rock/Indie",
    KIT_ROOM,
    (KIT_STANDARD, KIT_POWER),
    melody=(27, 26, 28, 25, 18, 73, 4),
    chords=(27, 26, 25, 24, 4, 18, 2),
    bass=(33, 34, 35, 32, 36),
    arp=(27, 26, 25, 12, 11, 46, 9),
)
_flavor(
    "Rock/Metal",
    KIT_POWER,
    (KIT_STANDARD, KIT_ROOM),
    melody=(30, 29, 31, 84, 18),
    chords=(30, 29, 31, 48, 19, 52),
    bass=(34, 33, 35, 37, 36),
    pad=(48, 49, 52, 19, 50, 61),
    counter=(48, 52, 61, 19, 57, 60),
)
_flavor(
    "Hip-Hop/Drill",
    KIT_808,
    (KIT_ELECTRONIC, KIT_STANDARD),
    melody=(48, 49, 0, 11, 9, 14, 52, 71, 45),
    chords=(48, 49, 0, 52, 19, 11),
    bass=(38, 39, 87, 34),
    pad=(48, 49, 52, 53, 89, 91),
)
_flavor(
    "Hip-Hop/G-Funk",
    KIT_STANDARD,
    (KIT_808, KIT_ELECTRONIC),
    melody=(84, 79, 4, 7, 16, 22),
    chords=(4, 5, 16, 7, 90, 61),
    bass=(38, 39, 36, 37, 33),
    pad=(89, 90, 50, 52, 61, 53),
    counter=(79, 22, 61, 53, 85),
)
_flavor(
    "Lo-Fi/Bedroom",
    KIT_ROOM,
    (KIT_STANDARD, KIT_BRUSH),
    melody=(27, 26, 24, 25, 4, 73, 108, 11),
    chords=(27, 25, 24, 26, 4, 5),
    bass=(33, 35, 34, 32, 36),
    arp=(27, 25, 24, 46, 108, 11),
)
_flavor(
    "Lo-Fi/Vapor",
    KIT_ELECTRONIC,
    (KIT_DANCE, KIT_ROOM),
    melody=(4, 5, 89, 90, 82, 66, 11, 98),
    chords=(4, 5, 88, 89, 90, 16),
    bass=(38, 36, 37, 33, 35),
    pad=(88, 89, 90, 91, 94, 95, 99),
)
_flavor(
    "Jazz/Fusion",
    KIT_ROOM,
    (KIT_STANDARD, KIT_JAZZ),
    melody=(4, 5, 66, 56, 27, 62, 85),
    chords=(4, 5, 16, 90, 27, 62),
    bass=(36, 37, 33, 34, 35),
    pad=(89, 90, 50, 61, 62, 52),
)
_flavor(
    "Jazz/Ballad",
    KIT_BRUSH,
    (KIT_JAZZ, KIT_ROOM),
    melody=(0, 66, 65, 59, 73, 71, 11, 40),
    chords=(0, 1, 4, 11, 26, 48),
    bass=(32, 33, 35, 43, 42),
    pad=(48, 49, 52, 53, 60, 89),
    counter=(42, 40, 41, 71, 73, 60, 69),
)
_flavor(
    "EDM/Dubstep",
    KIT_ELECTRONIC,
    (KIT_808, KIT_DANCE),
    melody=(81, 87, 84, 86, 62, 63, 30),
    chords=(81, 62, 63, 90, 50, 30),
    bass=(38, 39, 87, 81, 84),
    pad=(95, 91, 94, 101, 103, 99),
)
_flavor(
    "EDM/Future Bass",
    KIT_ELECTRONIC,
    (KIT_808, KIT_DANCE),
    melody=(81, 80, 98, 9, 8, 54, 85, 90),
    chords=(90, 81, 62, 50, 88, 54),
    bass=(38, 39, 87, 34, 81),
    pad=(89, 90, 91, 94, 95, 54, 53),
    arp=(98, 9, 8, 80, 81, 112),
)
_flavor(
    "EDM/Techno",
    KIT_DANCE,
    (KIT_ELECTRONIC, KIT_808),
    melody=(81, 80, 87, 84, 83, 98, 63),
    chords=(81, 62, 63, 50, 90, 95),
    bass=(38, 39, 87, 34, 36),
    pad=(95, 96, 97, 99, 101, 103, 89),
    arp=(80, 81, 83, 84, 98, 100),
)
_flavor(
    "Phonk/Drift",
    KIT_808,
    (KIT_ELECTRONIC, KIT_DANCE),
    melody=(113, 113, 114, 112, 115, 9),
    arp=(113, 114, 115, 112, 117),
    pluck=(113, 114, 115, 112, 116, 45),
)
_flavor(
    "Phonk/Brazilian",
    KIT_808,
    (KIT_DANCE, KIT_ELECTRONIC),
    melody=(113, 114, 85, 54, 115),
    chords=(19, 52, 54, 85, 48, 90),
    pad=(54, 53, 85, 91, 52, 95),
    counter=(54, 85, 53, 52, 91, 102),
)
_flavor(
    "Phonk/Wave",
    KIT_808,
    (KIT_ELECTRONIC, KIT_ROOM),
    melody=(82, 87, 85, 54, 90, 113),
    chords=(89, 90, 52, 19, 50, 95),
    pad=(89, 90, 91, 94, 95, 52, 99),
    counter=(54, 85, 53, 91, 82, 102),
)
FLAVORS = {
    "Pop": ("Pop", "Pop/Synth", "Pop/Acoustic", "Pop/Dance", "Pop/Ballad"),
    "Rock": ("Rock", "Rock/Punk", "Rock/Blues", "Rock/Indie", "Rock/Metal"),
    "Hip-Hop": (
        "Hip-Hop",
        "Hip-Hop/Boom Bap",
        "Hip-Hop/Trap",
        "Hip-Hop/Drill",
        "Hip-Hop/G-Funk",
    ),
    "Lo-Fi": (
        "Lo-Fi",
        "Lo-Fi/Jazzhop",
        "Lo-Fi/Ambient",
        "Lo-Fi/Bedroom",
        "Lo-Fi/Vapor",
    ),
    "Jazz": ("Jazz", "Jazz/Bossa", "Jazz/Swing", "Jazz/Fusion", "Jazz/Ballad"),
    "EDM": (
        "EDM",
        "EDM/House",
        "EDM/Trance",
        "EDM/Dubstep",
        "EDM/Future Bass",
        "EDM/Techno",
    ),
    "Phonk": (
        "Phonk",
        "Phonk",
        "Phonk/Memphis",
        "Phonk/House",
        "Phonk/Drift",
        "Phonk/Brazilian",
        "Phonk/Wave",
    ),
}


def parts(style):
    return tuple(style.split(BLEND_JOIN)) if style else (style,)


def primary(style):
    return parts(style)[0].split(FLAVOR_JOIN)[0]


def flavored(style, rng):
    lead, *others = parts(style)
    choices = FLAVORS.get(lead)
    if not choices:
        return style
    return blend_name((rng.choice(choices), *others))


def blend_name(styles):
    return BLEND_JOIN.join(styles)


def blended(lead, others):
    lead = tuple(lead)
    extra = []
    for pool in others:
        for item in pool:
            if item not in lead and item not in extra:
                extra.append(item)
    return lead + lead + tuple(extra) if extra else lead


@cache
def _blend_profile(names):
    lead, *others = (GENRES[name] for name in names)
    programs = {
        role: blended(lead.programs[role], (o.programs[role] for o in others))
        for role in lead.programs
    }
    kits = []
    for kit in (*lead.kits, *(k for o in others for k in (o.kit, *o.kits))):
        if kit != lead.kit and kit not in kits:
            kits.append(kit)
    return _p(
        blend_name(names),
        programs,
        lead.kit,
        lead.texture_long,
        lead.texture_short,
        kits=tuple(kits),
    )


def profile_for(style):
    if style in GENRES:
        return GENRES[style]
    names = tuple(name for name in parts(style) if name in GENRES)
    if not names:
        return GENRES[DEFAULT_GENRE]
    if len(names) == 1:
        return GENRES[names[0]]
    return _blend_profile(names)
