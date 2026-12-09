import copy

import numpy as np
import pretty_midi

from korshmer.midi.section_dynamics import loud_level, loudness_curve

VELOCITY_DB = 29.0
HEARD_VELOCITY = 76
TOP_VELOCITY = 127
TOP_SHARE = 90
MOST_BELOW_DB = 6.0
QUIET_PART_DB = 15.0
SMALLEST_SHIFT_DB = 0.5
BALANCE_PASSES = 2
LISTEN_S = 30.0
LISTEN_STEP_S = 2.0


def velocity_gain_db(before, after):
    return VELOCITY_DB * float(np.log10(after / before))


def rendered_level(audio, sample_rate):
    if audio is None or not len(audio):
        return None
    times, level = loudness_curve(audio, sample_rate)
    if not len(times) or not np.isfinite(level).all():
        return None
    return loud_level(level)


def level_shifts(rendered_db, stem_db, ranges):
    known = [
        index
        for index, (now, want) in enumerate(
            zip(rendered_db, stem_db, strict=True)
        )
        if now is not None and want is not None
    ]
    shifts = [0.0] * len(rendered_db)
    if not known:
        return shifts
    loudest_wanted = max(stem_db[index] for index in known)
    known = [
        index
        for index in known
        if stem_db[index] >= loudest_wanted - QUIET_PART_DB
    ]
    if len(known) < 2:
        return shifts
    loudest_now = max(rendered_db[index] for index in known)
    need = {}
    for index in known:
        wanted = max(stem_db[index] - loudest_wanted, -MOST_BELOW_DB)
        need[index] = wanted - (rendered_db[index] - loudest_now)
    lowest = max(need[index] - ranges[index][1] for index in known)
    highest = min(need[index] - ranges[index][0] for index in known)
    common = min(lowest, highest)
    for index in known:
        shifts[index] = need[index] - common
    return shifts


def velocity_range(velocities, floor=HEARD_VELOCITY):
    if not len(velocities):
        return 0.0, 0.0
    low = float(np.percentile(velocities, 100 - TOP_SHARE))
    high = float(np.percentile(velocities, TOP_SHARE))
    return (
        min(0.0, velocity_gain_db(max(1.0, low), floor)),
        max(0.0, velocity_gain_db(max(1.0, high), TOP_VELOCITY)),
    )


def shift_velocities(instrument, shift_db, floor=HEARD_VELOCITY):
    if abs(shift_db) < SMALLEST_SHIFT_DB:
        return 0
    factor = 10 ** (shift_db / VELOCITY_DB)
    changed = 0
    for note in instrument.notes:
        velocity = int(
            np.clip(round(note.velocity * factor), floor, TOP_VELOCITY)
        )
        if velocity != note.velocity:
            note.velocity = velocity
            changed += 1
    return changed


def fullest_window(instruments, length=LISTEN_S, step=LISTEN_STEP_S):
    starts = [
        np.sort([note.start for note in inst.notes]) for inst in instruments
    ]
    ends = [note.end for inst in instruments for note in inst.notes]
    if not ends or max(ends) <= length:
        return 0.0
    windows = np.arange(0.0, max(ends) - length + step, step)
    counts = np.array(
        [
            np.searchsorted(times, windows + length)
            - np.searchsorted(times, windows)
            for times in starts
        ]
    )
    parts = (counts > 0).sum(axis=0)
    best = np.lexsort((-windows, counts.sum(axis=0), parts))[-1]
    return float(windows[best])


def excerpt(instrument, start, length=LISTEN_S):
    part = copy.copy(instrument)
    part.notes = [
        pretty_midi.Note(
            note.velocity,
            note.pitch,
            note.start - start,
            min(note.end, start + length) - start,
        )
        for note in instrument.notes
        if start <= note.start < start + length
    ]
    part.pitch_bends = []
    latest = {}
    for change in sorted(instrument.control_changes, key=lambda c: c.time):
        if change.time <= start:
            latest[change.number] = change.value
    part.control_changes = [
        pretty_midi.ControlChange(number, value, 0.0)
        for number, value in latest.items()
    ]
    return part


def _together(pieces):
    pieces = [
        np.asarray(piece, dtype=np.float32)
        for piece in pieces
        if piece is not None and len(piece)
    ]
    if not pieces:
        return None
    longest = max(len(piece) for piece in pieces)
    total = np.zeros((longest,) + pieces[0].shape[1:], np.float32)
    for piece in pieces:
        total[: len(piece)] += piece
    return total


def balance_heard_levels(parts, render, sample_rate, passes=BALANCE_PASSES):
    instruments = [inst for inst, _stem, _stem_db in parts]
    stems = list(dict.fromkeys(stem for _inst, stem, _stem_db in parts))
    members = {
        stem: [index for index, part in enumerate(parts) if part[1] == stem]
        for stem in stems
    }
    stem_db = [parts[members[stem][0]][2] for stem in stems]
    moved = set()
    start = fullest_window(instruments)
    for _ in range(passes):
        rendered = render([excerpt(inst, start) for inst in instruments])
        if rendered is None:
            break
        rendered_db = [
            rendered_level(
                _together([rendered[index] for index in members[stem]]),
                sample_rate,
            )
            for stem in stems
        ]
        ranges = [
            velocity_range(
                [
                    note.velocity
                    for index in members[stem]
                    for note in instruments[index].notes
                ]
            )
            for stem in stems
        ]
        shifts = level_shifts(rendered_db, stem_db, ranges)
        changed = False
        for stem, shift in zip(stems, shifts, strict=True):
            for index in members[stem]:
                if shift_velocities(instruments[index], shift):
                    moved.add(index)
                    changed = True
        if not changed:
            break
    return sum(len(instruments[index].notes) for index in moved)
