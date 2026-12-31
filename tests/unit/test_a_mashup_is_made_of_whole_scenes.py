import numpy as np
import pytest

from korshmer.audio_processing import mashup, mashup_bars
from tests.fixtures.mashup_songs import planned_song

SONG = (
    "intro",
    "verse",
    "verse",
    "chorus",
    "verse",
    "verse",
    "chorus",
    "outro",
)
RESTS = ("release", "break", "intro")


def _parts(names="abc"):
    return mashup.arrange([planned_song(name, SONG) for name in names])


def _pairs(parts):
    return list(zip(parts, parts[1:], strict=False))


def test_music_and_singer_change_together_only_after_a_release():
    parts = _parts()

    singer = None
    for number, part in enumerate(parts):
        if part.vocal is None:
            continue
        before = parts[number - 1] if number else None
        moved = before is not None and before.music != part.music
        if singer is not None and part.vocal != singer and moved:
            assert before.kind in RESTS or before.stage == "peak"
        if singer is not None and part.vocal != singer:
            assert before.kind in RESTS or before.stage == "peak"
        singer = part.vocal


def test_the_music_stays_from_a_verse_to_its_chorus():
    parts = _parts()

    kept = [
        before.music == part.music
        for before, part in _pairs(parts)
        if before.stage == "rise" and part.stage == "peak"
    ]
    assert kept and all(kept)


def test_music_is_not_cut_more_than_about_once_a_scene():
    parts = _parts()

    cuts = sum(
        not mashup._follows(before, part, "music")
        for before, part in _pairs(parts)
    )
    peaks = sum(
        part.stage == "peak" and before.stage != "peak"
        for before, part in _pairs(parts)
    )
    assert cuts <= peaks


def test_every_rise_is_followed_by_a_strong_chorus():
    tracks = [planned_song(name, SONG) for name in "abc"]
    parts = mashup.arrange(tracks)

    lands = [part for before, part in _pairs(parts) if before.stage == "rise"]
    lands = [part for part in lands if part.stage != "rise"]
    assert lands
    for part in lands:
        assert part.stage == "peak"
        heard = tracks[part.music].music_energy
        here = heard[part.music_bar : part.music_bar + part.bars]
        assert here.mean() >= 0.6


@pytest.mark.parametrize("count", [2, 7, 10, 15])
def test_every_song_sings_however_many_there_are(count):
    tracks = [
        planned_song(str(number), section=16, bars=96)
        for number in range(count)
    ]

    parts = mashup.arrange(tracks)

    sung = {part.vocal for part in parts if part.vocal is not None}
    assert sung == set(range(count))
    assert sum(part.bars for part in parts) <= mashup.MOST_BARS


def _hits(times, seconds, size=0.05, seed=0):
    rate = mashup.SAMPLE_RATE
    out = np.zeros(int(seconds * rate))
    rng = np.random.default_rng(seed)
    length = int(size * rate)
    fall = np.exp(-np.arange(length) / (0.012 * rate))
    for at in times:
        first = int(at * rate)
        room = min(length, len(out) - first)
        if room > 0:
            out[first : first + room] += (rng.standard_normal(length) * fall)[
                :room
            ]
    return out


@pytest.mark.parametrize("first", [0, 1, 2, 3])
def test_the_first_beat_of_the_bar_is_found(first):
    rate = mashup.SAMPLE_RATE
    beats = np.arange(0.5, 60.0, 0.5)
    place = (np.arange(len(beats)) - first) % 4
    out = 0.3 * _hits(beats[(place == 1) | (place == 3)], 61.0)
    time = np.arange(int(0.18 * rate)) / rate
    kick = np.sin(2 * np.pi * 60 * time) * np.exp(-time / 0.05)
    for at in beats[place == 0]:
        out[int(at * rate) :][: len(kick)] += 0.8 * kick
    roots = [220.0, 174.6, 261.6, 196.0]
    whole = np.arange(len(out)) / rate
    bars = np.floor((whole - beats[first]) / 2.0).astype(int)
    pitch = np.asarray(roots)[bars % 4]
    for step in (1.0, 1.25, 1.5):
        out += 0.1 * np.sin(2 * np.pi * np.cumsum(pitch * step) / rate)
    audio = np.repeat(out[:, None], 2, axis=1).astype(np.float32)

    found, downbeat = mashup_bars.barred(audio, beats, 4)

    assert (downbeat - first) % 4 == 0
    assert len(found) >= len(beats) - 4


def test_a_song_that_changes_its_tempo_keeps_its_beat_to_the_end():
    slow, fast = 60.0 / 148, 60.0 / 155
    first = np.arange(0.5, 120.0, slow)
    second = np.arange(first[-1] + fast, 200.0, fast)
    beats = np.r_[first, second]
    halves = np.sort(np.r_[beats, beats[1:] - np.diff(beats) / 2])
    sound = 0.6 * _hits(beats, 201.0) + 0.15 * _hits(halves, 201.0, seed=1)
    audio = np.repeat(sound[:, None], 2, axis=1).astype(np.float32)

    found = np.asarray(mashup.find_beats(audio, 148))

    def off(low, high):
        inside = found[(found > low) & (found < high)]
        assert len(inside) >= 0.9 * np.sum((beats > low) & (beats < high))
        return np.median(np.abs(beats[:, None] - inside).min(axis=0))

    assert off(10, 110) < 0.03
    assert off(130, 190) < 0.03
