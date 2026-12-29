import copy
import hashlib
import math
import os

from korshmer.audio_processing.mashup import Song, Take

NOTES_NAME = "Notes"
SHORTEST_NOTES_BARS = 32
EDGE_S = 1e-6


def _moved(note, by):
    moved = copy.copy(note)
    moved.start += by
    moved.end += by
    return moved


def whole_piece(notes, bar_s, origin=0.0):
    played = [n for part in notes.instruments for n in part.notes]
    if not played or bar_s <= 0:
        return None
    first = min(note.start for note in played)
    last = max(note.start for note in played)
    empty = max(0, math.floor((first - origin) / bar_s + EDGE_S))
    start = origin + empty * bar_s if empty else min(origin, first)
    bars = max(1, math.floor((last - start) / bar_s + EDGE_S) + 1)
    turns = math.ceil(SHORTEST_NOTES_BARS / bars)
    piece = copy.deepcopy(notes)
    for part in piece.instruments:
        part.notes = [
            _moved(note, turn * bars * bar_s - start)
            for turn in range(turns)
            for note in part.notes
        ]
        for moves in (part.pitch_bends, part.control_changes):
            for move in moves:
                move.time = max(0.0, move.time - start)
        bends = list(part.pitch_bends)
        for turn in range(1, turns):
            for bend in bends:
                again = copy.copy(bend)
                again.time += turn * bars * bar_s
                part.pitch_bends.append(again)
    return piece


def notes_take(
    notes, bpm, bar_s, origin=0.0, folder=None, cancelled=None, key=None
):
    from korshmer.audio_processing import clip_polish
    from korshmer.audio_processors import render_midi_to_wav
    from korshmer.constants import FLUID_DIR, SF3_PATH
    from korshmer.midi_generation.remix_harmony import detected_key

    piece = whole_piece(notes, bar_s, origin)
    if piece is None or not os.path.isfile(SF3_PATH):
        return None
    folder = folder or os.path.join(str(clip_polish.DATA_DIR), "mashup_notes")
    os.makedirs(folder, exist_ok=True)
    midi_path = os.path.join(folder, "notes.mid")
    piece.write(midi_path)
    with open(midi_path, "rb") as handle:
        mark = hashlib.sha1(handle.read()).hexdigest()[:12]
    path = os.path.join(folder, f"notes_{mark}.wav")
    try:
        made = render_midi_to_wav(
            midi_path,
            path,
            str(FLUID_DIR),
            str(SF3_PATH),
            bpm=bpm,
            stop_callback=cancelled,
        )
    finally:
        os.remove(midi_path)
    if made is None or not os.path.isfile(path):
        return None
    tuned = any(part.notes and not part.is_drum for part in piece.instruments)
    root, scale = detected_key(piece) if tuned or key is None else key
    return Take(NOTES_NAME, Song(float(bpm), root, scale), None, path)
