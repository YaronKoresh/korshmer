import os

import numpy as np
import pytest

from korshmer.audio_processing import mashup, mashup_band
from korshmer.audio_processing.mashup import Part, Song, Track
from korshmer.constants import SF3_PATH

BPM = 120.0
BEAT = int(mashup.SAMPLE_RATE * 60 / BPM)
BAR = 4 * BEAT
PLAIN = {layer: np.zeros(16, dtype=bool) for layer in mashup_band.LAYERS}
needs_sound = pytest.mark.skipif(
    not os.path.exists(SF3_PATH), reason="needs the SoundFont"
)


class _Stems:
    def __init__(self, tracks):
        self.tracks = tracks
        self.bpm = BPM
        self.bar_beats = 4
        self.beat = float(BEAT)


def _stereo(mono):
    return np.repeat(np.asarray(mono, dtype=np.float32)[:, None], 2, axis=1)


def _tone(hz, bars, level):
    t = np.arange(bars * BAR) / mashup.SAMPLE_RATE
    return level * np.sin(2 * np.pi * hz * t)


def _hits(bars, level=0.6):
    out = np.zeros(bars * BAR)
    t = np.arange(BEAT // 2) / mashup.SAMPLE_RATE
    noise = np.random.default_rng(1).standard_normal(t.size)
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 25)
    snare = noise * np.exp(-t * 40) * 0.5
    for number in range(bars * 4):
        hit = snare if number % 2 else kick
        out[number * BEAT : number * BEAT + t.size] = hit * level
    return out


def _full_music(bars):
    held = _tone(80, bars, 0.12) + _tone(440, bars, 0.08)
    return _stereo(held + _tone(660, bars, 0.06) + _hits(bars))


def _tracks():
    audio = np.zeros((1000, 4), dtype=np.float32)
    tracks = [Track(name, Song(BPM), audio, True, True) for name in "ab"]
    for track, notes in zip(tracks, ((0, 4, 7), (9, 0, 4)), strict=True):
        track.tones = np.tile(np.eye(12)[list(notes)].sum(axis=0), (16, 1))
    return tracks


PARTS = [
    Part("intro", 4, 0, 0),
    Part("verse", 4, 0, 4, 1, 4),
    Part("chorus", 8, 0, 8, 1, 8),
]


def test_full_music_is_left_as_it_is():
    music = _full_music(16)

    backing = mashup_band.fill(
        PARTS, _Stems(_tracks()), music, np.zeros_like(music), BAR
    )

    changed = np.any(backing.audio != music, axis=1)
    ends = np.arange(len(music)) % (4 * BAR) >= 4 * BAR - BEAT
    assert not np.any(changed & ~ends)
    assert backing.report()["bars"] == 0


@pytest.mark.parametrize(
    ("music", "missing"),
    [
        (_tone(440, 8, 0.15), {"drums", "bass"}),
        (_tone(80, 8, 0.15) + _hits(8), {"chords"}),
        (_tone(80, 8, 0.12) + _tone(440, 8, 0.12), {"drums"}),
        (_tone(440, 8, 0.002), {"drums", "bass", "chords"}),
    ],
)
def test_each_missing_part_of_the_band_is_found(music, missing):
    thin = mashup_band.thin_bars(_stereo(music), BAR)

    assert {layer for layer, bars in thin.items() if bars[1:-1].all()} == (
        missing
    )


def test_only_the_weak_phrase_is_filled():
    thin = {layer: bars.copy() for layer, bars in PLAIN.items()}
    thin["bass"][4:8] = True
    thin["drums"][9] = True

    blocks = mashup_band.blocks_to_fill(PARTS, thin)

    assert [(b.first, b.bars, b.layers) for b in blocks] == [
        (4, 4, frozenset({"bass"}))
    ]


def test_a_song_that_is_nearly_all_voice_counts_as_weak():
    voice = _stereo(_tone(440, 2, 0.2))
    for level, faint in ((0.01, True), (0.8, False)):
        audio = np.hstack([voice, voice * level])
        track = Track("a", Song(BPM), audio, True, True)
        assert mashup_band.faint_music(track) is faint


def test_added_chords_follow_the_singer_and_stay_in_the_key():
    lost = np.zeros(16, dtype=bool)

    chords = mashup_band.chords_of(PARTS, _tracks(), 0, lost)

    assert chords[0] == frozenset({0, 4, 7})
    assert chords[4] == chords[15] == frozenset({9, 0, 4})
    kept = mashup_band.chords_of(PARTS, _tracks(), 0, ~lost)
    assert kept[4] == frozenset({0, 4, 7})


@pytest.mark.parametrize("bar_beats", [3, 4])
def test_added_notes_stay_inside_their_phrase_and_the_chord(bar_beats):
    blocks = [
        mashup_band.Block(4, 4, kind, frozenset(mashup_band.LAYERS))
        for kind in ("verse", "chorus")
    ]
    chords = [frozenset({0, 4, 7})] * 16

    midi = mashup_band.write_notes(blocks, chords, BPM, bar_beats)

    bar_s = bar_beats * 60 / BPM
    assert [track.is_drum for track in midi.instruments] == [True, False, False]
    for track in midi.instruments:
        assert min(n.start for n in track.notes) >= 4 * bar_s - 1e-6
        assert max(n.start for n in track.notes) < 8 * bar_s
        assert all(n.end > n.start for n in track.notes)
        if not track.is_drum:
            assert {n.pitch % 12 for n in track.notes} <= {0, 4, 7}


@needs_sound
def test_a_nearly_empty_mashup_gets_a_band_at_the_level_of_full_music():
    music = _stereo(_tone(440, 16, 0.003))
    voice = _stereo(_tone(330, 16, 0.1))
    voice[7 * BAR : 8 * BAR] = 0.0

    backing = mashup_band.fill(PARTS, _Stems(_tracks()), music, voice, BAR)

    levels = mashup_band._bar_db(backing.audio, BAR)
    assert levels.min() > -30.0 and levels.max() < -12.0
    report = backing.report()
    assert report["bars"] == 16
    assert report["layers"] == ["drums", "bass", "chords"]
    for bars in mashup_band.thin_bars(backing.audio, BAR).values():
        assert np.mean(bars) < 0.2


def _turns(voice):
    music = _full_music(16)
    return music, *mashup_band.with_turns(music, voice, [8], BAR, float(BEAT))


def test_a_resting_voice_is_scratched_at_the_end_of_a_phrase():
    voice = _stereo(_tone(330, 16, 0.1))
    voice[8 * BAR - BEAT : 8 * BAR] = 0.0

    music, out, made = _turns(voice)

    changed = np.flatnonzero(np.any(out != music, axis=1))
    assert made == {"scratch": 1, "glitch": 0}
    assert changed.min() >= 8 * BAR - BEAT and changed.max() < 8 * BAR


def test_the_music_glitches_when_the_voice_does_not_rest():
    music, out, made = _turns(_stereo(_tone(330, 16, 0.1)))

    changed = np.flatnonzero(np.any(out != music, axis=1))
    assert made == {"scratch": 0, "glitch": 1}
    assert changed.min() >= 8 * BAR - BEAT and changed.max() < 8 * BAR


def test_the_added_band_is_told_to_the_user():
    result = mashup.MashupResult(
        "x.wav",
        ("a",),
        ("b",),
        report={"added": {"bars": 12, "layers": ["drums", "bass", "chords"]}},
    )

    assert "drums, bass and chords added in 12 weak bars" in mashup.summary(
        result
    )
