import numpy as np

from korshmer.audio_processing.mashup import BAR_BEATS, Section, Song, Track

KINDS = ("intro", "verse", "chorus", "break", "outro")
SUNG = ("verse", "chorus")
LEVELS = {"verse": -8.0, "chorus": 0.0}


def feel_of(levels):
    levels = np.asarray(levels, dtype=np.float64)
    return np.column_stack([levels, levels, levels, levels])


def with_phrases(track, line_bars=2, rest_beats=1.0):
    size = line_bars * BAR_BEATS
    track.phrases = tuple(
        (float(at) + 0.5, float(at) + size - rest_beats)
        for section in track.sections
        if section.sung
        for at in range(
            section.first * BAR_BEATS,
            (section.first + section.bars) * BAR_BEATS,
            size,
        )
    )
    voice = np.full(len(track.played), -60.0)
    music = np.asarray(track.played, dtype=np.float64).copy()
    for section in track.sections:
        inside = slice(section.first, section.first + section.bars)
        if section.sung:
            voice[inside] = LEVELS[section.kind]
        music[inside] += LEVELS.get(section.kind, -14.0)
    track.voice_feel = feel_of(voice)
    track.music_feel = feel_of(music)
    return track


def planned_song(name, kinds=KINDS, bars=None, section=8, vocal=True):
    track = Track(name, Song(120.0), np.zeros((10, 4)), vocal, True)
    track.bpm = 120.0
    track.sections = tuple(
        Section(at * section, section, kind, vocal and kind in SUNG)
        for at, kind in enumerate(kinds)
    )
    bars = bars or section * len(kinds)
    track.played = np.full(bars, -20.0)
    track.sung = np.zeros(bars)
    track.tones = np.tile(np.eye(12)[0], (bars, 1))
    return with_phrases(track)
