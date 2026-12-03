import logging
import os
from functools import lru_cache

import pretty_midi

from korshmer.midi_generation import song_match

logger = logging.getLogger(__name__)

VOCAL_KIND = "vocals"
SUNG_LEAD_NAME = "Vocals (sung)"
SUNG_PROGRAM = 52
MIN_SUNG_NOTE_S = 0.05


def _transcribe(path):
    from korshmer.audio_processing.vocal_melody import transcribe_vocal_melody

    return tuple(
        (float(n.start_time), float(n.end_time), int(n.pitch), int(n.velocity))
        for n in transcribe_vocal_melody(path)
    )


@lru_cache(maxsize=16)
def _cached_notes(path, _stamp):
    return _transcribe(path)


def sung_notes(path):
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        return ()
    return _cached_notes(str(path), stamp)


def heard_vocal_clips(clips):
    vocals = [c for c in clips if c.kind == VOCAL_KIND and not c.muted]
    soloed = [c for c in clips if c.solo]
    if soloed:
        vocals = [c for c in vocals if c.solo]
    return sorted(vocals, key=lambda clip: clip.start)


def _placed(clip, notes):
    window_start = clip.offset
    window_end = clip.offset + clip.duration
    for start, end, pitch, velocity in notes:
        start, end = max(start, window_start), min(end, window_end)
        if end - start < MIN_SUNG_NOTE_S:
            continue
        yield pretty_midi.Note(
            velocity, pitch, clip.origin + start, clip.origin + end
        )


def sung_lead(clips, notes_for=sung_notes):
    lead = pretty_midi.Instrument(program=SUNG_PROGRAM, name=SUNG_LEAD_NAME)
    for clip in heard_vocal_clips(clips):
        try:
            found = notes_for(clip.path)
        except Exception:
            logger.warning("Could not read the melody of %s", clip.path)
            continue
        lead.notes.extend(_placed(clip, found))
    lead.notes.sort(key=lambda note: (note.start, note.pitch))
    return lead


def with_sung_lead(existing, clips, notes_for=sung_notes):
    if existing is None or song_match.has_vocal_lead(existing):
        return existing
    lead = sung_lead(clips, notes_for)
    if len(lead.notes) < song_match.LEAD_MIN_NOTES:
        return existing
    existing.instruments.append(lead)
    return existing
