import logging
import os
from functools import lru_cache

import pretty_midi

from korshmer.audio_processing.remix_bed import (
    BED,
    CHORD_PITCH,
    VELOCITY,
    heard_chords,
)

logger = logging.getLogger(__name__)

HEARD_NAME = "Music (heard)"
SAME_PLACE_S = 0.001


@lru_cache(maxsize=16)
def _cached(path, _stamp, first, bar_s):
    from korshmer.audio_processing.clip_polish import _read

    music, sample_rate = _read(path)
    return tuple(heard_chords(music, sample_rate, first, bar_s))


def chords_in(path, first, bar_s):
    return _cached(
        str(path), os.path.getmtime(path), round(first, 4), round(bar_s, 6)
    )


def beds_of(clips):
    return [clip for clip in clips if clip.kind == BED and not clip.muted]


def first_bar(origin, bar_s, grid_offset):
    first = (grid_offset - origin) % bar_s
    if min(first, bar_s - first) < SAME_PLACE_S:
        return 0.0
    return first - bar_s


def _placed(clip, bar_s, grid_offset, heard=None):
    first = first_bar(clip.origin, bar_s, grid_offset)
    if heard is None:
        heard = chords_in(clip.path, first, bar_s)
    for number, root, third, loud in heard:
        start = clip.origin + first + number * bar_s
        end = min(start + bar_s, clip.end)
        start = max(start, clip.start)
        if end - start < bar_s / 4:
            continue
        low, high = VELOCITY
        velocity = int(round(low + (high - low) * loud))
        for step in (0, third, 7):
            pitch = CHORD_PITCH + (root + step) % 12
            yield pretty_midi.Note(velocity, pitch, start, end)


def with_heard_music(existing, clips, bpm, grid_offset=0.0, heard=None):
    bar_s = 240.0 / bpm
    music = pretty_midi.Instrument(program=0, name=HEARD_NAME)
    for clip in beds_of(clips):
        try:
            music.notes.extend(_placed(clip, bar_s, grid_offset or 0.0, heard))
        except Exception:
            logger.warning("Could not read the chords of %s", clip.path)
    if music.notes:
        music.notes.sort(key=lambda note: (note.start, note.pitch))
        existing.instruments.append(music)
    return existing


def follows_music(existing):
    return any(inst.name == HEARD_NAME for inst in existing.instruments)
