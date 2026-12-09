import math
from dataclasses import dataclass, replace

import numpy as np
import pretty_midi

from korshmer.constants import SCALES
from korshmer.key_finding import MAJOR_MINOR, find_key, key_fit, note_chroma

MAJOR_STEPS = (0, 2, 4, 5, 7, 9, 11)
MINOR_STEPS = (0, 2, 3, 5, 7, 8, 10)

HARMONIC_OFFSETS = (12, 19, 24)
ONSET_WINDOW = 0.08
OVERLAP_SHARE = 0.6
BLEED_SHARE = 0.5
BLEED_RATIO = 0.9
BLEED_DB = 15.0
MODEL_RATE = 22050
MODEL_HOP = 256
MODEL_WINDOW_FRAMES = (MODEL_RATE // MODEL_HOP) * 2
MODEL_WINDOW_SAMPLES = MODEL_RATE * 2 - MODEL_HOP
MODEL_OVERLAP_FRAMES = 30
MODEL_FRAMES_PER_WINDOW = MODEL_WINDOW_FRAMES - MODEL_OVERLAP_FRAMES
MODEL_WINDOW_HOP_SAMPLES = (
    MODEL_WINDOW_SAMPLES - MODEL_OVERLAP_FRAMES * MODEL_HOP
)

PITCH_RANGES = {
    "bass": (24, 72),
    "vocals": (36, 96),
    "guitar": (36, 96),
    "piano": (21, 108),
}


@dataclass(frozen=True)
class CleanupOptions:
    enabled: bool = True
    merge_reattacks: bool = False
    reattack_gap: float = 0.06
    reattack_ratio: float = 0.9
    merge_runs: bool = True
    run_gap: float = 0.12
    run_touch: float = 0.02
    run_min: int = 3
    run_velocity_rise: float = 1.2
    run_onset_window: float = 0.05
    remove_ghosts: bool | None = None
    ghost_ratio: float = 0.75
    ghost_offsets: tuple = HARMONIC_OFFSETS
    remove_sub_octaves: bool = True
    sub_octave_ratio: float = 0.85
    remove_neighbours: bool = False
    neighbour_ratio: float = 0.6
    velocity_floor: float = 0.0
    snap_to_key: bool = False
    min_key_confidence: float = 0.8
    keep_strong_share: float = 0.9
    keep_long_seconds: float = 0.6
    min_note: float = 0.06
    polyphony_cap: int = 0
    fix_octave_jumps: bool = False
    jump_window: int = 5
    pitch_range: tuple = ()
    close_gaps: float = 0.0
    quantize_division: int = 16
    quantize_tolerance: float = 0.06
    quantize_confidence: float = 0.75
    quantize_ends: bool = True
    smooth_velocity: float = 0.0


def options_for_cleanup(stem_name, base=None):
    base = base or CleanupOptions()
    lower = stem_name.lower()
    for key in ("bass", "vocal", "guitar", "piano"):
        if key in lower:
            name = "vocals" if key == "vocal" else key
            changes = {"pitch_range": PITCH_RANGES[name]}
            if name == "bass":
                changes["remove_sub_octaves"] = False
                if base.remove_ghosts is None:
                    changes["remove_ghosts"] = True
            if name in ("bass", "vocals"):
                changes["merge_runs"] = False
            return replace(base, **changes)
    return base


def _all_notes(midi):
    return [
        n for inst in midi.instruments if not inst.is_drum for n in inst.notes
    ]


def key_profile(notes):
    return note_chroma(notes)


def estimate_key_confidence(notes):
    notes = list(notes)
    profile = key_profile(notes)
    if profile.sum() <= 0 or np.std(profile) == 0:
        return 0, "Major", 0.0
    root, name = find_key(notes, MAJOR_MINOR)
    return root, name, key_fit(profile, root, name)


def estimate_key(notes):
    root, mode, _ = estimate_key_confidence(notes)
    return root, mode


def _scale_classes(root, mode):
    if mode in SCALES:
        steps = SCALES[mode]
    else:
        steps = MAJOR_STEPS if mode == "Major" else MINOR_STEPS
    return {(root + s) % 12 for s in steps}


def _by_pitch(notes):
    out = {}
    for n in notes:
        out.setdefault(n.pitch, []).append(n)
    return out


def _covered_by(note, by_pitch, offsets, ratio):
    for offset in offsets:
        for other in by_pitch.get(note.pitch - offset, ()):
            if other is note or abs(other.start - note.start) > ONSET_WINDOW:
                continue
            overlap = min(note.end, other.end) - max(note.start, other.start)
            shorter = min(note.end - note.start, other.end - other.start)
            if (
                shorter > 0
                and overlap >= OVERLAP_SHARE * shorter
                and note.velocity < ratio * other.velocity
            ):
                return True
    return False


def _drop_covered(midi, offsets, ratio):
    by_pitch = _by_pitch(_all_notes(midi))
    removed = 0
    for inst in midi.instruments:
        if inst.is_drum:
            continue
        kept = [
            n
            for n in inst.notes
            if not _covered_by(n, by_pitch, offsets, ratio)
        ]
        removed += len(inst.notes) - len(kept)
        inst.notes = kept
    return removed


def remove_ghost_notes(midi, ratio=0.75, offsets=HARMONIC_OFFSETS):
    return _drop_covered(midi, offsets, ratio)


def remove_sub_octave_notes(midi, ratio=0.75):
    return _drop_covered(midi, (-12,), ratio)


def remove_neighbour_notes(midi, ratio=0.6):
    return _drop_covered(midi, (1, -1), ratio)


def drop_quiet_notes(midi, share):
    notes = _all_notes(midi)
    if share <= 0 or not notes:
        return 0
    floor = share * float(np.median([n.velocity for n in notes]))
    removed = 0
    for inst in midi.instruments:
        if inst.is_drum:
            continue
        kept = [n for n in inst.notes if n.velocity >= floor]
        removed += len(inst.notes) - len(kept)
        inst.notes = kept
    return removed


def snap_weak_notes(midi, allowed, options):
    notes = _all_notes(midi)
    if not notes:
        return 0
    median_velocity = float(np.median([n.velocity for n in notes]))
    weight = np.zeros(12)
    for n in notes:
        weight[n.pitch % 12] += n.end - n.start
    moved = 0
    for n in notes:
        if (n.pitch % 12) in allowed:
            continue
        strong = n.velocity >= options.keep_strong_share * median_velocity
        long = n.end - n.start >= options.keep_long_seconds
        if strong and long:
            continue
        best = None
        for distance in (1, 2):
            candidates = [
                p
                for p in (n.pitch - distance, n.pitch + distance)
                if 0 <= p <= 127 and (p % 12) in allowed
            ]
            if candidates:
                best = max(candidates, key=lambda p: weight[p % 12])
                break
        if best is not None:
            n.pitch = best
            moved += 1
    return moved


def merge_fragments(inst, gap, min_note, ratio=None):
    merged = []
    last_by_pitch = {}
    for n in sorted(inst.notes, key=lambda n: (n.pitch, n.start)):
        last = last_by_pitch.get(n.pitch)
        if last is not None:
            distance = n.start - last.end
            join = distance < 0 or (
                distance < gap
                and (ratio is None or n.velocity <= ratio * last.velocity)
            )
            if join:
                last.end = max(last.end, n.end)
                last.velocity = max(last.velocity, n.velocity)
                continue
        last_by_pitch[n.pitch] = n
        merged.append(n)
    before = len(inst.notes)
    inst.notes = sorted(
        (n for n in merged if n.end - n.start >= min_note),
        key=lambda n: (n.start, n.pitch),
    )
    return before - len(inst.notes)


def merge_note_runs(
    inst, gap, min_run, rise, touch=0.02, onsets=None, window=0.05
):
    if min_run < 2:
        return 0
    attacks = np.sort(np.asarray([] if onsets is None else onsets, float))

    def attack_between(a, b):
        index = np.searchsorted(attacks, a.end - window, side="left")
        return index < len(attacks) and attacks[index] <= b.start + window

    by_pitch = {}
    for n in sorted(inst.notes, key=lambda n: n.start):
        by_pitch.setdefault(n.pitch, []).append(n)
    drop = set()
    for notes in by_pitch.values():
        run = [notes[0]]
        for n in notes[1:] + [None]:
            if (
                n is not None
                and touch <= n.start - run[-1].end < gap
                and n.velocity <= rise * run[-1].velocity
                and not attack_between(run[-1], n)
            ):
                run.append(n)
                continue
            if len(run) >= min_run:
                head = run[0]
                head.end = max(r.end for r in run)
                head.velocity = max(r.velocity for r in run)
                drop.update(id(r) for r in run[1:])
            run = [n]
    inst.notes = [n for n in inst.notes if id(n) not in drop]
    return len(drop)


def split_notes_at_onsets(midi, onset_times, min_part=0.08, gap=0.0):
    cuts = np.sort(np.asarray(onset_times, dtype=float))
    added = 0
    for inst in midi.instruments:
        if inst.is_drum:
            continue
        notes = []
        for n in inst.notes:
            lo = np.searchsorted(cuts, n.start + min_part, side="left")
            hi = np.searchsorted(cuts, n.end - min_part, side="right")
            points = [n.start, *cuts[lo:hi].tolist(), n.end]
            for index, (a, b) in enumerate(
                zip(points, points[1:], strict=False)
            ):
                end = b - gap if index < len(points) - 2 else b
                notes.append(pretty_midi.Note(n.velocity, n.pitch, a, end))
            added += len(points) - 2
        inst.notes = sorted(notes, key=lambda x: (x.start, x.pitch))
    return added


def drop_notes_outside_regions(midi, regions, margin=0.25):
    spans = []
    for a, b in sorted(
        (float(a) - margin, float(b) + margin) for a, b in regions
    ):
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    removed = 0
    for inst in midi.instruments:
        kept = []
        for n in inst.notes:
            span = next((s for s in spans if s[0] <= n.start <= s[1]), None)
            if span is None:
                removed += 1
                continue
            n.end = max(min(n.end, span[1]), n.start + 0.01)
            kept.append(n)
        inst.notes = kept
    return removed


def _closing_entry(timeline, time):
    return min(
        timeline,
        key=lambda entry: max(entry[0] - time, time - entry[1], 0.0),
    )


def _closed_time(entry, time):
    begin, end, position = entry
    return min(max(time, begin), end) - begin + position


def remove_cut_gaps(midi, timeline, min_length=0.01):
    timeline = [tuple(float(edge) for edge in entry) for entry in timeline]
    if not timeline:
        return midi
    for inst in midi.instruments:
        kept = []
        for note in inst.notes:
            entry = _closing_entry(timeline, note.start)
            note.start = _closed_time(entry, note.start)
            note.end = max(
                _closed_time(entry, note.end), note.start + min_length
            )
            kept.append(note)
        inst.notes = sorted(kept, key=lambda n: n.start)
        for events in (inst.control_changes, inst.pitch_bends):
            for event in events:
                event.time = _closed_time(
                    _closing_entry(timeline, event.time), event.time
                )
    return midi


def clamp_pitch_range(inst, low, high):
    before = len(inst.notes)
    inst.notes = [n for n in inst.notes if low <= n.pitch <= high]
    return before - len(inst.notes)


def correct_octave_jumps(inst, window=5):
    notes = sorted(inst.notes, key=lambda n: n.start)
    pitches = [n.pitch for n in notes]
    moved = 0
    half = max(1, window // 2)
    for i, n in enumerate(notes):
        around = pitches[max(0, i - half) : i] + pitches[i + 1 : i + 1 + half]
        if len(around) < 2:
            continue
        median = float(np.median(around))
        shift = int(round((median - n.pitch) / 12.0)) * 12
        if shift and abs(n.pitch - median) >= 12:
            new = n.pitch + shift
            if 0 <= new <= 127:
                n.pitch = new
                pitches[i] = new
                moved += 1
    return moved


def cap_polyphony(inst, cap):
    if cap <= 0:
        return 0
    notes = sorted(inst.notes, key=lambda n: (n.start, -n.velocity))
    kept = []
    active = []
    for n in notes:
        active = [a for a in active if a.end > n.start]
        if len(active) < cap:
            active.append(n)
            kept.append(n)
            continue
        weakest = min(active, key=lambda a: a.velocity)
        if n.velocity > weakest.velocity:
            weakest.end = max(weakest.start, n.start)
            active.remove(weakest)
            active.append(n)
            kept.append(n)
    removed = len(inst.notes) - len(kept)
    inst.notes = sorted(
        (n for n in kept if n.end > n.start), key=lambda n: (n.start, n.pitch)
    )
    return removed


def close_note_gaps(inst, max_gap):
    if max_gap <= 0:
        return 0
    notes = sorted(inst.notes, key=lambda n: n.start)
    changed = 0
    for a, b in zip(notes, notes[1:], strict=False):
        if 0 < b.start - a.end <= max_gap:
            a.end = b.start
            changed += 1
    return changed


def grid_confidence(times, step):
    if len(times) < 4 or step <= 0:
        return 0.0, 0.0
    angles = 2 * np.pi * (np.asarray(times) % step) / step
    vector = np.mean(np.exp(1j * angles))
    phase = (np.angle(vector) % (2 * np.pi)) / (2 * np.pi) * step
    return float(phase), float(np.abs(vector))


def quantize_light(midi, tempo, division, tolerance, confidence, ends=True):
    notes = _all_notes(midi)
    if division <= 0 or tempo <= 0 or not notes:
        return 0
    step = (60.0 / tempo) * 4.0 / division
    tolerance = min(tolerance, 0.45 * step)
    phase, strength = grid_confidence([n.start for n in notes], step)
    if strength < confidence:
        return 0

    def snap(t):
        nearest = round((t - phase) / step) * step + phase
        return nearest if abs(nearest - t) <= tolerance else t

    def snap_end(t):
        before = math.floor((t - phase) / step + 1e-6) * step + phase
        return before if t - before <= tolerance else t

    moved = 0
    for n in notes:
        start = snap(n.start)
        end = snap_end(n.end) if ends else n.end
        if end <= start:
            end = n.end
        if start != n.start or end != n.end:
            moved += 1
        n.start, n.end = max(0.0, start), max(0.0, end)
    return moved


def smooth_note_velocity(inst, strength):
    strength = float(np.clip(strength, 0.0, 1.0))
    notes = sorted(inst.notes, key=lambda n: n.start)
    if strength == 0 or len(notes) < 3:
        return 0
    velocities = np.array([n.velocity for n in notes], dtype=float)
    for i, n in enumerate(notes):
        lo, hi = max(0, i - 2), min(len(notes), i + 3)
        local = float(np.median(velocities[lo:hi]))
        n.velocity = int(
            np.clip(
                round((1 - strength) * velocities[i] + strength * local), 1, 127
            )
        )
    return len(notes)


def _sounds_with(other, note, tolerance):
    if abs(other.start - note.start) <= tolerance:
        return True
    shared = min(note.end, other.end) - max(note.start, other.start)
    return shared >= OVERLAP_SHARE * (note.end - note.start)


def merge_note_variants(midis, tolerance=0.08, need=2, *, keep_seconds=0.4):
    first = midis[0]
    tempi = first.get_tempo_changes()[1]
    result = pretty_midi.PrettyMIDI(
        initial_tempo=float(tempi[0]) if len(tempi) else 120.0
    )
    others = [_by_pitch(_all_notes(other)) for other in midis[1:]]
    velocities = [n.velocity for n in _all_notes(first)]
    median = float(np.median(velocities)) if velocities else 0.0

    def keeps(n):
        votes = 1 + sum(
            any(_sounds_with(m, n, tolerance) for m in table.get(n.pitch, ()))
            for table in others
        )
        if votes >= need:
            return True
        if keep_seconds is None:
            return False
        return n.end - n.start >= keep_seconds or n.velocity >= median

    for inst in first.instruments:
        copy = _copy_instrument(inst)
        if not inst.is_drum:
            copy.notes = [
                pretty_midi.Note(n.velocity, n.pitch, n.start, n.end)
                for n in inst.notes
                if keeps(n)
            ]
        result.instruments.append(copy)
    return result


def clean_transcription(midi, key=None, options=None, onsets=None):
    options = options or CleanupOptions()
    tempi = midi.get_tempo_changes()[1]
    tempo = float(tempi[0]) if len(tempi) else 120.0
    result = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    result.instruments = [_copy_instrument(inst) for inst in midi.instruments]
    report = {}
    if not options.enabled or not _all_notes(result):
        return result, report
    steps = []
    if options.merge_reattacks:
        steps.append(("fragments_merged", _merge_all, (options,)))
    if options.merge_runs:
        steps.append(("runs_merged", _merge_runs, (options, onsets)))
    if options.remove_ghosts:
        steps.append(
            (
                "ghosts_removed",
                lambda m, o: remove_ghost_notes(
                    m, o.ghost_ratio, o.ghost_offsets
                ),
                (options,),
            )
        )
    if options.remove_sub_octaves:
        steps.append(
            (
                "sub_octaves_removed",
                lambda m, o: remove_sub_octave_notes(m, o.sub_octave_ratio),
                (options,),
            )
        )
    if options.remove_neighbours:
        steps.append(
            (
                "neighbours_removed",
                lambda m, o: remove_neighbour_notes(m, o.neighbour_ratio),
                (options,),
            )
        )
    if options.velocity_floor > 0:
        steps.append(
            (
                "quiet_removed",
                lambda m, o: drop_quiet_notes(m, o.velocity_floor),
                (options,),
            )
        )
    for label, func, args in steps:
        report[label] = func(result, *args)
    if options.pitch_range:
        low, high = options.pitch_range
        report["out_of_range"] = sum(
            clamp_pitch_range(i, low, high)
            for i in result.instruments
            if not i.is_drum
        )
    if options.fix_octave_jumps:
        report["octave_jumps"] = sum(
            correct_octave_jumps(i, options.jump_window)
            for i in result.instruments
            if not i.is_drum
        )
    if options.snap_to_key:
        notes = _all_notes(result)
        if key is not None:
            root, mode, confidence = key[0], key[1], 1.0
        else:
            root, mode, confidence = estimate_key_confidence(notes)
        report["key"] = (root, mode)
        report["key_confidence"] = confidence
        if confidence >= options.min_key_confidence:
            report["notes_snapped"] = snap_weak_notes(
                result, _scale_classes(root, mode), options
            )
    if options.polyphony_cap > 0:
        report["polyphony_trimmed"] = sum(
            cap_polyphony(i, options.polyphony_cap)
            for i in result.instruments
            if not i.is_drum
        )
    if options.close_gaps > 0:
        report["gaps_closed"] = sum(
            close_note_gaps(i, options.close_gaps)
            for i in result.instruments
            if not i.is_drum
        )
    if options.quantize_division > 0:
        report["quantized"] = quantize_light(
            result,
            tempo,
            options.quantize_division,
            options.quantize_tolerance,
            options.quantize_confidence,
            options.quantize_ends,
        )
    if options.smooth_velocity > 0:
        for i in result.instruments:
            if not i.is_drum:
                smooth_note_velocity(i, options.smooth_velocity)
    for inst in result.instruments:
        if not inst.is_drum:
            inst.notes = [
                n for n in inst.notes if n.end - n.start >= options.min_note
            ]
    return result, report


def _merge_all(midi, options):
    return sum(
        merge_fragments(
            inst, options.reattack_gap, options.min_note, options.reattack_ratio
        )
        for inst in midi.instruments
        if not inst.is_drum
    )


def _merge_runs(midi, options, onsets):
    return sum(
        merge_note_runs(
            inst,
            options.run_gap,
            options.run_min,
            options.run_velocity_rise,
            options.run_touch,
            onsets,
            options.run_onset_window,
        )
        for inst in midi.instruments
        if not inst.is_drum
    )


def _copy_instrument(inst):
    out = pretty_midi.Instrument(
        program=inst.program, is_drum=inst.is_drum, name=inst.name
    )
    out.notes = [
        pretty_midi.Note(n.velocity, n.pitch, n.start, n.end)
        for n in inst.notes
    ]
    out.pitch_bends = list(inst.pitch_bends)
    out.control_changes = list(inst.control_changes)
    return out


def _heard_db(heard, pitch, start, end):
    if heard is None:
        return None
    level, frames_per_second = heard
    row = pitch - PITCH_FLUX_LOWEST
    if not 0 <= row < level.shape[0]:
        return None
    first = max(0, int(start * frames_per_second))
    last = max(first + 1, int(end * frames_per_second))
    part = level[row, first:last]
    return float(part.mean()) if part.size else None


def _bleed_pair(note, other, levels, stem, other_stem, ratio, gap_db):
    start, end = other.start, min(note.end, other.end)
    if levels is not None:
        mine = _heard_db(levels[stem], note.pitch, start, end)
        theirs = _heard_db(levels[other_stem], other.pitch, start, end)
        if mine is not None and theirs is not None:
            soft, loud_db, soft_db = (
                (note, theirs, mine) if mine < theirs else (other, mine, theirs)
            )
            return soft if soft_db <= loud_db - gap_db else None
    loud, soft = sorted(
        (note, other),
        key=lambda n: (n.velocity, n.end - n.start),
        reverse=True,
    )
    return soft if soft.velocity <= ratio * loud.velocity else None


def drop_stem_bleed(
    stems, share=BLEED_SHARE, ratio=BLEED_RATIO, levels=None, gap_db=BLEED_DB
):
    entries = sorted(
        (
            (note, index, inst)
            for index, instruments in enumerate(stems)
            for inst in instruments
            if not inst.is_drum
            for note in inst.notes
        ),
        key=lambda e: (e[0].pitch, e[0].start),
    )
    quiet = set()
    for i, (note, stem, _) in enumerate(entries):
        for other, other_stem, _ in entries[i + 1 :]:
            if other.pitch != note.pitch or other.start >= note.end:
                break
            if other_stem == stem:
                continue
            soft = _bleed_pair(
                note, other, levels, stem, other_stem, ratio, gap_db
            )
            if soft is None:
                continue
            overlap = min(note.end, other.end) - other.start
            if overlap >= share * (soft.end - soft.start):
                quiet.add(id(soft))
    if not quiet:
        return 0
    for _, _, inst in entries:
        if any(id(n) in quiet for n in inst.notes):
            inst.notes = [n for n in inst.notes if id(n) not in quiet]
    return len(quiet)


def merge_cross_track_handoffs(instruments, gap=0.04, max_piece=0.6):
    melodic = [inst for inst in instruments if not inst.is_drum]
    by_pitch = {}
    for index, inst in enumerate(melodic):
        for note in inst.notes:
            by_pitch.setdefault(note.pitch, []).append((note, index))
    removed = {index: set() for index in range(len(melodic))}
    folded = 0
    for entries in by_pitch.values():
        entries.sort(key=lambda e: (e[0].start, e[0].end))
        chain = [entries[0]] if entries else []
        chains = []
        for entry in entries[1:]:
            last = max(chain, key=lambda e: e[0].end)
            if -gap <= entry[0].start - last[0].end <= gap:
                chain.append(entry)
            else:
                chains.append(chain)
                chain = [entry]
        if chain:
            chains.append(chain)
        for chain in chains:
            if len({index for _, index in chain}) < 2:
                continue
            share = {}
            for note, index in chain:
                share[index] = share.get(index, 0.0) + note.end - note.start
            owner = max(share, key=share.get)
            pieces = [e for e in chain if e[1] != owner]
            if any(n.end - n.start > max_piece for n, _ in pieces):
                continue
            keep = min(
                (n for n, i in chain if i == owner), key=lambda n: n.start
            )
            keep.start = min(n.start for n, _ in chain)
            keep.end = max(n.end for n, _ in chain)
            keep.velocity = max(n.velocity for n, _ in chain)
            for note, index in chain:
                if note is not keep:
                    removed[index].add(id(note))
                    folded += 1 if index != owner else 0
    for index, inst in enumerate(melodic):
        if removed[index]:
            inst.notes = [n for n in inst.notes if id(n) not in removed[index]]
    return folded


PITCH_FLUX_HOP = 256
PITCH_FLUX_LOWEST = 24
PITCH_FLUX_BINS = 96
PITCH_FLUX_PARTIALS = (0, 12, 19)
REATTACK_MIN_RISE_DB = 2.0
REATTACK_BEFORE_S = (0.1, 0.02)
REATTACK_AFTER_S = 0.08
ADOPT_APART_S = 0.1
ADOPT_WITHIN_DB = 10.0
ADOPT_FLOOR_DB = -30.0
RING_DROP_DB = 9.0
RING_MAX_EXTRA_S = 2.0
RING_MIN_EXTRA_S = 0.05
RING_GAP_S = 0.02
MODEL_LOWEST_PITCH = 21
FRAGMENT_GAP_S = 0.05
FRAGMENT_ATTACK_WINDOW_S = 0.035
FRAGMENT_ONSET_WINDOW_S = 0.05
FRAGMENT_ATTACK_RATIO = 3.0
BASS_FRAGMENT_ATTACK_RATIO = 4.0
OCTAVE_RESTORE_ACTIVATION = 0.25
OCTAVE_RESTORE_CHORD_S = 0.05
OCTAVE_RESTORE_TRIM_S = 0.05
OCTAVE_RESTORE_SHARE = 0.5
OCTAVE_RESTORE_VELOCITY = 0.85


def pitch_band_level(audio, sample_rate, ref=np.max):
    import librosa

    y = np.asarray(audio, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=int(np.argmin(y.shape)))
    spectrum = np.abs(
        librosa.cqt(
            y,
            sr=sample_rate,
            hop_length=PITCH_FLUX_HOP,
            fmin=librosa.midi_to_hz(PITCH_FLUX_LOWEST),
            n_bins=PITCH_FLUX_BINS,
            bins_per_octave=12,
        )
    )
    level = librosa.amplitude_to_db(spectrum, ref=ref)
    return level, sample_rate / PITCH_FLUX_HOP


def _apart(note, others):
    return all(
        note.start >= other.end + ADOPT_APART_S
        or other.start >= note.end + ADOPT_APART_S
        for other in others
    )


def _heard_in(note, level, frames_per_second):
    row = note.pitch - PITCH_FLUX_LOWEST
    first = int(note.start * frames_per_second)
    last = max(first + 1, int(note.end * frames_per_second))
    span = level[:, first:last]
    if not 0 <= row < level.shape[0] or span.size == 0:
        return False
    loudest = float(span.max(axis=0).mean())
    own = float(span[row].mean())
    return own >= ADOPT_FLOOR_DB and own >= loudest - ADOPT_WITHIN_DB


def adopt_heard_notes(midi, variants, level, frames_per_second):
    pitched = [inst for inst in midi.instruments if not inst.is_drum]
    if not pitched:
        return 0
    known = _by_pitch(_all_notes(midi))
    adopted = []
    for other in variants:
        for note in sorted(_all_notes(other), key=lambda n: n.start):
            if not _apart(note, known.get(note.pitch, ())):
                continue
            if not _heard_in(note, level, frames_per_second):
                continue
            copy = pretty_midi.Note(
                note.velocity, note.pitch, note.start, note.end
            )
            adopted.append(copy)
            known.setdefault(note.pitch, []).append(copy)
    pitched[0].notes.extend(adopted)
    pitched[0].notes.sort(key=lambda n: (n.start, n.pitch))
    return len(adopted)


def _struck_at(seconds, attack_times, attack_strength, onsets, ratio):
    lo = np.searchsorted(attack_times, seconds - FRAGMENT_ATTACK_WINDOW_S)
    hi = np.searchsorted(
        attack_times, seconds + FRAGMENT_ATTACK_WINDOW_S, side="right"
    )
    if hi > lo and float(attack_strength[lo:hi].max()) >= ratio:
        return True
    index = np.searchsorted(onsets, seconds - FRAGMENT_ONSET_WINDOW_S)
    return bool(
        index < len(onsets)
        and onsets[index] <= seconds + FRAGMENT_ONSET_WINDOW_S
    )


def join_unstruck_fragments(
    inst,
    attack_times,
    attack_strength,
    onsets=(),
    ratio=FRAGMENT_ATTACK_RATIO,
    gap=FRAGMENT_GAP_S,
):
    if inst.is_drum or len(inst.notes) < 2:
        return 0
    attack_times = np.asarray(attack_times, dtype=float)
    attack_strength = np.asarray(attack_strength, dtype=float)
    onsets = np.sort(np.asarray(onsets, dtype=float))
    notes = sorted(inst.notes, key=lambda n: (n.pitch, n.start))
    kept = [notes[0]]
    joins = 0
    for note in notes[1:]:
        last = kept[-1]
        if (
            note.pitch == last.pitch
            and -gap <= note.start - last.end <= gap
            and not _struck_at(
                note.start, attack_times, attack_strength, onsets, ratio
            )
        ):
            last.end = max(last.end, note.end)
            last.velocity = max(last.velocity, note.velocity)
            joins += 1
            continue
        kept.append(note)
    inst.notes = sorted(kept, key=lambda n: (n.start, n.pitch))
    return joins


def model_note_activation(model_output):
    if not isinstance(model_output, dict) or model_output.get("note") is None:
        return None
    activation = np.asarray(model_output["note"], dtype=float)
    if activation.ndim != 2 or activation.shape[0] == 0:
        return None
    return activation, model_frame_times(activation.shape[0])


def model_frame_times(frame_count):
    frames = np.arange(frame_count)
    windows = frames // MODEL_FRAMES_PER_WINDOW
    window_shift = (
        MODEL_FRAMES_PER_WINDOW * MODEL_HOP - MODEL_WINDOW_HOP_SAMPLES
    )
    samples = frames * MODEL_HOP - windows * window_shift
    return samples / MODEL_RATE


def _struck_with_others(note, starts, ordered):
    lo = np.searchsorted(starts, note.start - OCTAVE_RESTORE_CHORD_S, "left")
    hi = np.searchsorted(starts, note.start + OCTAVE_RESTORE_CHORD_S, "right")
    return any(
        other is not note and other.pitch != note.pitch
        for other in ordered[lo:hi]
    )


def _shares_time(note, other):
    shared = min(note.end, other.end) - max(note.start, other.start)
    return shared > OCTAVE_RESTORE_SHARE * (note.end - note.start)


def _median_activation(note, row, activation, frame_times):
    first = int(
        np.searchsorted(frame_times, note.start + OCTAVE_RESTORE_TRIM_S)
    )
    last = int(np.searchsorted(frame_times, note.end - OCTAVE_RESTORE_TRIM_S))
    span = activation[first : max(first + 1, last), row]
    return float(np.median(span)) if span.size else 0.0


def restore_octave_doublings(
    midi, activation, frame_times, threshold=OCTAVE_RESTORE_ACTIVATION
):
    restored = 0
    for inst in midi.instruments:
        if inst.is_drum or not inst.notes:
            continue
        ordered = sorted(inst.notes, key=lambda n: n.start)
        starts = np.array([n.start for n in ordered])
        by_pitch = _by_pitch(ordered)
        added = []
        for note in ordered:
            upper = note.pitch + 12
            row = upper - MODEL_LOWEST_PITCH
            if not 0 <= row < activation.shape[1]:
                continue
            if any(_shares_time(note, o) for o in by_pitch.get(upper, ())):
                continue
            if not _struck_with_others(note, starts, ordered):
                continue
            if (
                _median_activation(note, row, activation, frame_times)
                < threshold
            ):
                continue
            velocity = round(note.velocity * OCTAVE_RESTORE_VELOCITY)
            copy = pretty_midi.Note(
                max(1, velocity), upper, note.start, note.end
            )
            added.append(copy)
            by_pitch.setdefault(upper, []).append(copy)
        inst.notes.extend(added)
        inst.notes.sort(key=lambda n: (n.start, n.pitch))
        restored += len(added)
    return restored


def _ring_end(note, row, limit, frames_per_second):
    first = int(note.start * frames_per_second)
    last = max(first + 1, int(note.end * frames_per_second))
    if last >= len(row):
        return note.end
    own = float(row[first:last].mean())
    floor = max(own - RING_DROP_DB, ADOPT_FLOOR_DB)
    stop = min(len(row), int(limit * frames_per_second))
    frame = last
    while frame < stop and row[frame] >= floor:
        frame += 1
    return max(note.end, min(limit, frame / frames_per_second))


def extend_ringing_notes(inst, level, frames_per_second):
    if inst.is_drum:
        return 0
    by_pitch = _by_pitch(inst.notes)
    extended = 0
    for pitch, notes in by_pitch.items():
        row_index = pitch - PITCH_FLUX_LOWEST
        if not 0 <= row_index < level.shape[0]:
            continue
        notes.sort(key=lambda n: n.start)
        for note, following in zip(notes, [*notes[1:], None], strict=True):
            limit = note.end + RING_MAX_EXTRA_S
            if following is not None:
                limit = min(limit, following.start - RING_GAP_S)
            if limit <= note.end:
                continue
            end = _ring_end(note, level[row_index], limit, frames_per_second)
            if end > note.end + RING_MIN_EXTRA_S:
                note.end = end
                extended += 1
    return extended


def level_flux(level):
    return np.maximum(0.0, np.diff(level, axis=1, prepend=level[:, :1]))


def pitch_band_flux(audio, sample_rate):
    level, frames_per_second = pitch_band_level(audio, sample_rate)
    return level_flux(level), frames_per_second


def _pitch_rows(pitch, height):
    return [
        pitch - PITCH_FLUX_LOWEST + partial
        for partial in PITCH_FLUX_PARTIALS
        if 0 <= pitch - PITCH_FLUX_LOWEST + partial < height
    ]


def _rise_at(level, frames_per_second, pitch, seconds):
    rows = _pitch_rows(pitch, level.shape[0])
    frame = int(round(seconds * frames_per_second))
    far, near = (int(round(s * frames_per_second)) for s in REATTACK_BEFORE_S)
    after = int(round(REATTACK_AFTER_S * frames_per_second))
    before = level[rows, max(0, frame - far) : max(0, frame - near)]
    onward = level[rows, frame : frame + max(1, after)]
    if not rows or before.size == 0 or onward.size == 0:
        return None
    loud_before = np.mean(10.0 ** (before / 10.0))
    loud_onward = np.mean(10.0 ** (onward / 10.0))
    return float(10.0 * np.log10(loud_onward / loud_before))


def merge_sustained_splits(
    inst,
    level,
    frames_per_second,
    gap=0.05,
    min_rise_db=REATTACK_MIN_RISE_DB,
    flux=None,
    ratio=0.5,
):
    if inst.is_drum or len(inst.notes) < 2:
        return 0
    notes = sorted(inst.notes, key=lambda n: (n.pitch, n.start))
    threshold = None
    if flux is not None:
        threshold = _attack_threshold(
            notes, flux, frames_per_second, gap, ratio
        )
    kept = [notes[0]]
    joins = 0
    for note in notes[1:]:
        last = kept[-1]
        if note.pitch == last.pitch and -gap <= note.start - last.end <= gap:
            rise = _rise_at(level, frames_per_second, note.pitch, note.start)
            attack = None
            if threshold is not None:
                attack = _attack_at(
                    flux, frames_per_second, note.pitch, note.start
                )
            struck = attack is not None and attack >= threshold
            if rise is not None and rise < min_rise_db and not struck:
                last.end = max(last.end, note.end)
                last.velocity = max(last.velocity, note.velocity)
                joins += 1
                continue
        kept.append(note)
    inst.notes = sorted(kept, key=lambda n: (n.start, n.pitch))
    return joins


def _attack_at(flux, frames_per_second, pitch, seconds):
    rows = [
        pitch - PITCH_FLUX_LOWEST + partial
        for partial in PITCH_FLUX_PARTIALS
        if 0 <= pitch - PITCH_FLUX_LOWEST + partial < flux.shape[0]
    ]
    if not rows:
        return None
    frame = int(round(seconds * frames_per_second))
    lo, hi = max(0, frame - 2), min(flux.shape[1], frame + 3)
    if hi <= lo:
        return None
    return float(flux[rows, lo:hi].max())


def _attack_threshold(notes, flux, frames_per_second, gap, ratio):
    separate = [
        _attack_at(flux, frames_per_second, b.pitch, b.start)
        for a, b in zip(notes, notes[1:], strict=False)
        if a.pitch != b.pitch or b.start - a.end > 2 * gap
    ]
    separate = [s for s in separate if s is not None]
    if len(separate) < 5:
        return None
    return ratio * float(np.median(separate))


def merge_unattacked_splits(
    inst,
    flux,
    frames_per_second,
    gap=0.05,
    ratio=0.5,
    level=None,
    min_rise_db=REATTACK_MIN_RISE_DB,
):
    if inst.is_drum or len(inst.notes) < 2:
        return 0
    notes = sorted(inst.notes, key=lambda n: (n.pitch, n.start))
    threshold = _attack_threshold(notes, flux, frames_per_second, gap, ratio)
    if threshold is None:
        return 0
    kept = [notes[0]]
    joins = 0
    for note in notes[1:]:
        last = kept[-1]
        if note.pitch == last.pitch and -gap <= note.start - last.end <= gap:
            attack = _attack_at(flux, frames_per_second, note.pitch, note.start)
            rise = None
            if level is not None:
                rise = _rise_at(
                    level, frames_per_second, note.pitch, note.start
                )
            rising = rise is not None and rise >= min_rise_db
            if attack is not None and attack < threshold and not rising:
                last.end = max(last.end, note.end)
                last.velocity = max(last.velocity, note.velocity)
                joins += 1
                continue
        kept.append(note)
    inst.notes = sorted(kept, key=lambda n: (n.start, n.pitch))
    return joins
