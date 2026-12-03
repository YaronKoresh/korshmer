import os
import struct
from functools import lru_cache

from korshmer.constants import NOTE_NAMES, SF3_PATH
from korshmer.utils.track_layout import DRUMS_NAME, PROGRAM_NAMES

FULL_RANGE = (0, 127)
FULL_KEYS = frozenset(range(128))
DRUM_BANK = 128

KEY_RANGE = 43
INSTRUMENT = 41
SAMPLE = 53
ROOT_KEY = 58
SAMPLE_HEADER = 46
STRETCH = 7
MULTI_SAMPLED = 3


def _hydra(path):
    chunks = {}
    with open(path, "rb") as fh:
        if fh.read(4) != b"RIFF":
            return chunks
        fh.seek(12)
        while True:
            head = fh.read(8)
            if len(head) < 8:
                return chunks
            cid, size = struct.unpack("<4sI", head)
            if cid != b"LIST":
                fh.seek(size + (size & 1), 1)
                continue
            kind = fh.read(4)
            end = fh.tell() + size - 4
            if kind != b"pdta":
                fh.seek(end + (size & 1))
                continue
            while fh.tell() < end:
                sub, sub_size = struct.unpack("<4sI", fh.read(8))
                chunks[sub] = fh.read(sub_size + (sub_size & 1))[:sub_size]
            return chunks


def _zones(bags, gens, first, last):
    for bag in range(first, last):
        start = struct.unpack_from("<H", bags, bag * 4)[0]
        stop = struct.unpack_from("<H", bags, (bag + 1) * 4)[0]
        keys, target, root = None, None, None
        for index in range(start, stop):
            oper, low, high = struct.unpack_from("<HBB", gens, index * 4)
            if oper == KEY_RANGE:
                keys = (low, high)
            elif oper == ROOT_KEY:
                root = low
            elif oper in (INSTRUMENT, SAMPLE):
                target = low | (high << 8)
        yield keys, target, root


def _meet(a, b):
    low, high = max(a[0], b[0]), min(a[1], b[1])
    return (low, high) if low <= high else None


def _sample_root(headers, sample):
    offset = sample * SAMPLE_HEADER + 40
    if offset + 1 > len(headers):
        return None
    root = headers[offset]
    return root if root <= 127 else None


def _instrument_spans(hydra):
    inst_first = [
        struct.unpack_from("<H", hydra[b"inst"], i * 22 + 20)[0]
        for i in range(len(hydra[b"inst"]) // 22)
    ]
    headers = hydra.get(b"shdr", b"")
    inst_spans = {}
    for number in range(len(inst_first) - 1):
        general, general_root, spans = (0, 127), None, []
        zones = _zones(
            hydra[b"ibag"],
            hydra[b"igen"],
            inst_first[number],
            inst_first[number + 1],
        )
        for keys, sample, root in zones:
            if sample is None:
                general = keys or general
                general_root = root if root is not None else general_root
                continue
            if root is None:
                root = general_root
            if root is None:
                root = _sample_root(headers, sample)
            spans.append((keys or general, root))
        inst_spans[number] = spans
    return inst_spans


def _heard_keys(spans):
    roots = sorted({root for _span, root in spans if root is not None})
    if len(roots) < MULTI_SAMPLED:
        low, high = 0, 127
    else:
        low, high = roots[0] - STRETCH, roots[-1] + STRETCH
    keys = set()
    for (first, last), _root in spans:
        keys.update(range(max(first, low), min(last, high) + 1))
    return frozenset(keys)


def read_keys(path):
    hydra = _hydra(path)
    need = (b"phdr", b"pbag", b"pgen", b"inst", b"ibag", b"igen")
    if any(name not in hydra for name in need):
        return {}
    inst_spans = _instrument_spans(hydra)
    found = {}
    headers = hydra[b"phdr"]
    for number in range(len(headers) // 38 - 1):
        program, bank, first = struct.unpack_from(
            "<HHH", headers, number * 38 + 20
        )
        last = struct.unpack_from("<H", headers, (number + 1) * 38 + 24)[0]
        general, spans = (0, 127), []
        for keys, instrument, _root in _zones(
            hydra[b"pbag"], hydra[b"pgen"], first, last
        ):
            if instrument is None:
                general = keys or general
                continue
            for span, root in inst_spans.get(instrument, ()):
                met = _meet(keys or general, span)
                if met:
                    spans.append((met, root))
        if bank == DRUM_BANK:
            keys = frozenset(
                key for (lo, hi), _root in spans for key in range(lo, hi + 1)
            )
        else:
            keys = _heard_keys(spans)
        if keys:
            found[(bank, program)] = keys
    return found


def read_ranges(path):
    return {
        place: (min(keys), max(keys)) for place, keys in read_keys(path).items()
    }


@lru_cache(maxsize=4)
def _cached_keys(path, _stamp):
    try:
        return read_keys(path)
    except (OSError, struct.error, IndexError):
        return {}


def soundfont_keys(path=None):
    path = str(path or SF3_PATH)
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        return {}
    return _cached_keys(path, stamp)


def soundfont_ranges(path=None):
    return {
        place: (min(keys), max(keys))
        for place, keys in soundfont_keys(path).items()
    }


def playable_keys(program, is_drum=False, path=None):
    found = soundfont_keys(path)
    if is_drum:
        keys = found.get((DRUM_BANK, int(program)))
        return keys or found.get((DRUM_BANK, 0), FULL_KEYS)
    return found.get((0, int(program)), FULL_KEYS)


def playable_range(program, is_drum=False, path=None):
    keys = playable_keys(program, is_drum, path)
    return (min(keys), max(keys))


def fit_pitch(pitch, keys):
    pitch = int(pitch)
    if not keys or pitch in keys:
        return pitch
    same = [key for key in keys if (key - pitch) % 12 == 0]
    pool = same or keys
    return min(pool, key=lambda key: (abs(key - pitch), key))


OCTAVE_SHIFTS = (0, -12, 12, -24, 24, -36, 36)
FAMILY_SIZE = 8
SAME_ONSET = 4


def best_shift(pitches, keys):
    best, chosen = -1, 0
    for shift in OCTAVE_SHIFTS:
        heard = sum(1 for pitch in pitches if pitch + shift in keys)
        if heard > best:
            best, chosen = heard, shift
    return chosen


def playing_sibling(inst, choices, taken=(), path=None):
    pitches = {note.pitch for note in inst.notes}
    family = int(inst.program) // FAMILY_SIZE
    ranked = sorted(
        (int(p) for p in set(choices) - set(taken) - {inst.program}),
        key=lambda p: (p // FAMILY_SIZE != family, abs(p - inst.program), p),
    )
    for program in ranked:
        if pitches <= playable_keys(program, False, path):
            return program
    return None


def _drop_repeats(inst):
    kept = {}
    for note in inst.notes:
        place = (round(note.start, SAME_ONSET), note.pitch)
        held = kept.get(place)
        if held is None or (note.end, note.velocity) > (
            held.end,
            held.velocity,
        ):
            kept[place] = note
    if len(kept) < len(inst.notes):
        inst.notes = sorted(kept.values(), key=lambda n: (n.start, n.pitch))


def fit_instrument(inst, path=None, choices=(), taken=()):
    if inst.is_drum or not inst.notes:
        return 0
    keys = playable_keys(inst.program, False, path)
    if all(note.pitch in keys for note in inst.notes):
        return 0
    sibling = playing_sibling(inst, choices, taken, path)
    if sibling is not None:
        inst.program = sibling
        return 0
    before = {id(note): note.pitch for note in inst.notes}
    stacks = {}
    for note in inst.notes:
        stacks.setdefault(round(note.start, SAME_ONSET), []).append(note)
    for stack in stacks.values():
        if all(note.pitch in keys for note in stack):
            continue
        shift = best_shift([note.pitch for note in stack], keys)
        for note in stack:
            note.pitch = fit_pitch(note.pitch + shift, keys)
    moved = sum(1 for note in inst.notes if note.pitch != before[id(note)])
    _drop_repeats(inst)
    return moved


def key_name(pitch):
    return f"{NOTE_NAMES[int(pitch) % 12]}{int(pitch) // 12 - 1}"


def range_text(keys):
    return f"{key_name(keys[0])} to {key_name(keys[1])}"


def instrument_label(track):
    if track.is_drum:
        return DRUMS_NAME
    return PROGRAM_NAMES[int(track.program) % len(PROGRAM_NAMES)]
