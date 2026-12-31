import math
from dataclasses import dataclass, replace

import numpy as np

from korshmer.audio_processing import mashup

GRID_TAG = "beat"
FEWEST_BEATS = 16
MOST_STRETCH = 0.12
ENDS_S = 0.05


@dataclass(frozen=True)
class OnGrid:
    vocal: str
    music: str
    start: float
    length: float


def _beats_of(track, bpm, bar_beats):
    from korshmer.audio_processing import mashup_bars

    music = mashup.music_of(track)
    beats = mashup.find_beats(music, track.song.bpm)
    if len(beats) < FEWEST_BEATS:
        return None
    pace = 60.0 / float(np.median(np.diff(beats)))
    fold = mashup.tempo_fold(pace, bpm)
    hits = mashup._low_onsets(mashup._mono(music)) if fold == 0.5 else None
    beats = mashup_bars.in_runs(
        lambda run: mashup.folded(run, fold, hits), beats
    )
    beats, downbeat = mashup_bars.barred(music, beats, bar_beats)
    if len(beats) < FEWEST_BEATS:
        return None
    pace = 60.0 / float(np.median(np.diff(beats)))
    if abs(pace / bpm - 1.0) > MOST_STRETCH:
        return None
    return replace(track, beats=beats, bpm=pace, downbeat=int(downbeat))


def _whole_bars(track, bar_beats):
    step = 60.0 / track.bpm
    length = len(track.audio) / mashup.SAMPLE_RATE
    before = track.beats[track.downbeat] - ENDS_S
    first = track.downbeat - bar_beats * max(
        0, math.ceil(before / (step * bar_beats))
    )
    while first < track.downbeat and (
        mashup.beat_times(track, first + bar_beats, first + bar_beats)[0]
        <= ENDS_S
    ):
        first += bar_beats
    last_time = float(track.beats[-1])
    after = max(0.0, length - last_time) / step
    count = len(track.beats) - 1 + math.ceil(after) - first
    bars = math.ceil(count / bar_beats)
    return mashup.beat_times(track, first, first + bars * bar_beats)


def on_song_grid(stems, clip, bpm, bar_beats, origin, folder=None):
    import soundfile as sf

    from korshmer.audio_processing import (
        clip_polish,
        clip_stems,
        mashup_breaks,
        mashup_voice,
    )

    vocal, music = stems
    take = mashup.Take(
        "", mashup.Song(float(bpm)), vocal, music, clip.offset, clip.duration
    )
    track = mashup.load_track(take)
    if not (track.has_vocal and track.has_music):
        return None
    track = _beats_of(track, bpm, bar_beats)
    if track is None:
        return None
    mashup_voice.rests_to_music(track)
    times = _whole_bars(track, bar_beats)
    voice = mashup.warp_beats(mashup.vocal_of(track), times, bpm, 0, voice=True)
    rest = mashup.warp_beats(mashup.music_of(track), times, bpm, 0)
    beat = 60.0 / bpm * mashup.SAMPLE_RATE
    voice = mashup_breaks.clean_stops(voice, beat, mashup_breaks.counts())
    bar_s = 60.0 * bar_beats / bpm
    bars = round((clip.start + float(times[0]) - origin) / bar_s)
    start = origin + bars * bar_s
    if start < 0.0:
        start += math.ceil(-start / bar_s - 1e-9) * bar_s
    paths = []
    for path, sound in ((vocal, voice), (music, rest)):
        target = clip_polish.fixed_clip_path(path, f"{GRID_TAG}{bpm:g}", folder)
        sf.write(
            target,
            sound,
            mashup.SAMPLE_RATE,
            subtype=clip_stems.STEM_SUBTYPE,
        )
        paths.append(target)
    return OnGrid(*paths, start, len(voice) / mashup.SAMPLE_RATE)
