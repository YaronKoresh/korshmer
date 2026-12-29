import numpy as np
import pytest

from korshmer.audio_processing import (
    dynamic_eq,
    mashup,
    mashup_harmony,
    mashup_tension,
    smart_mastering,
)
from korshmer.audio_processing.mashup import Part, Section, Song, Track

RATE = mashup.SAMPLE_RATE
BEAT = RATE // 2
BAR = 4 * BEAT
KINDS = ("intro", "verse", "chorus", "break", "outro")


def _track(name, bars=40, section=8):
    track = Track(name, Song(120.0), np.zeros((10, 4)), True, True)
    track.sections = tuple(
        Section(at * section, section, kind, kind in ("verse", "chorus"))
        for at, kind in enumerate(KINDS)
    )
    track.played = np.full(bars, -20.0)
    track.sung = np.zeros(bars)
    track.tones = np.tile(np.eye(12)[0], (bars, 1))
    return track


def _notes(pitches, seconds=0.5):
    t = np.arange(int(seconds * RATE)) / RATE
    shape = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.03)
    parts = [
        sum(
            np.sin(2 * np.pi * 440 * 2 ** ((note - 69) / 12) * k * t) / k
            for note in np.atleast_1d(pitch)
            for k in (1, 2, 3)
        )
        * shape
        for pitch in pitches
    ]
    mono = 0.1 * np.concatenate(parts)
    return np.repeat(mono[:, None], 2, axis=1).astype(np.float32)


def _tones(pitches_hz, length):
    t = np.arange(length) / RATE
    mono = sum(0.1 * np.sin(2 * np.pi * hz * t) for hz in pitches_hz)
    return np.repeat(mono[:, None], 2, axis=1).astype(np.float32)


def _loud(audio, hz, first, last):
    piece = audio[first * BAR : last * BAR, 0]
    t = np.arange(len(piece)) / RATE
    part = np.abs(np.mean(piece * np.exp(-2j * np.pi * hz * t)))
    return 20 * np.log10(part + 1e-9)


def _cut(before, after, hz, first, last):
    return _loud(before, hz, first, last) - _loud(after, hz, first, last)


def _sung(kind, bars, at):
    return Part(kind, bars, 0, at, 1, at)


def _two_cycles():
    return [
        Part("intro", 8, 0, 0),
        _sung("verse", 8, 8),
        _sung("chorus", 8, 16),
        Part("break", 4, 0, 24),
        _sung("verse", 8, 28),
        _sung("chorus", 8, 36),
        Part("outro", 8, 0, 44),
    ]


def test_each_cycle_climbs_from_calm_to_one_peak():
    six = [_sung("chorus", 8, 8 * n) for n in range(6)]

    assert mashup_tension.stages(six) == ["calm", "rise", "peak"] * 2
    assert mashup_tension.stages(_two_cycles()) == [
        None,
        "calm",
        "peak",
        None,
        "calm",
        "peak",
        None,
    ]


def test_every_peak_is_louder_and_brighter_than_the_calm_before_it():
    parts = _two_cycles()
    course = mashup_tension.plan_of(parts)
    music = np.random.default_rng(3).normal(size=(52 * BAR, 2)) * 0.1
    music = music.astype(np.float32)

    out = mashup_tension.shaped(music, course, BAR)

    def level(audio, first, last):
        return mashup._power_db(audio[first * BAR : last * BAR])

    def bright(first, last):
        powers = dynamic_eq.band_levels(out[first * BAR : last * BAR], RATE)
        bands = powers.mean(axis=0)
        return 10 * np.log10(bands[-2:].sum() / bands.sum())

    for calm, peak in ((8, 16), (28, 36)):
        assert level(out, peak, peak + 8) > level(out, calm, calm + 4) + 6.0
        assert bright(peak, peak + 8) > bright(calm, calm + 4) + 6.0


def test_a_quiet_stretch_of_a_song_is_still_a_full_peak():
    parts = _two_cycles()
    course = mashup_tension.plan_of(parts)
    music = np.random.default_rng(4).normal(size=(52 * BAR, 2)) * 0.1
    music[16 * BAR : 24 * BAR] *= 0.5

    out = mashup_tension.shaped(music.astype(np.float32), course, BAR)

    first = mashup._power_db(out[17 * BAR : 23 * BAR])
    second = mashup._power_db(out[37 * BAR : 43 * BAR])
    assert first == pytest.approx(second, abs=1.0)


def test_a_build_loses_its_bass_grows_stops_and_lands():
    parts = _two_cycles()
    course = mashup_tension.plan_of(parts)
    music = _tones([60.0, 700.0], 52 * BAR)

    calm = mashup_tension.shaped(music, course, BAR)
    out = mashup_tension.with_builds(calm, course, BAR, BEAT)

    assert course.builds == ((8, 8), (28, 8))
    drop = 16 * BAR
    assert not np.any(out[drop - BEAT : drop])
    assert _loud(calm, 60.0, 15, 16) < _loud(calm, 60.0, 9, 10) - 8.0
    added = np.abs(out - calm)
    early = added[8 * BAR : 9 * BAR].mean()
    late = added[14 * BAR : 15 * BAR].mean()
    assert late > 2.5 * early
    assert added[drop : drop + BEAT].mean() > 0.01
    assert np.array_equal(out[20 * BAR : 28 * BAR], calm[20 * BAR : 28 * BAR])


def test_a_roll_gets_faster_until_it_stops():
    from scipy.signal import find_peaks

    length = 8 * BAR
    made = mashup._band(mashup_tension.rise(length, BEAT), 100.0, 260.0)
    size = RATE // 100
    levels = np.abs(made[: length // size * size, 0]).reshape(-1, size)
    levels = levels.max(axis=1)

    def hits(first, last):
        part = levels[int(first * len(levels)) : int(last * len(levels))]
        return len(find_peaks(part, height=part.max() / 3, distance=4)[0])

    assert hits(0.55, 0.7) > 1.6 * hits(0.2, 0.35)
    assert hits(0.77, 0.87) * 1.5 > 1.6 * hits(0.55, 0.7)


def test_the_strongest_chorus_comes_back_after_a_calm_bridge():
    parts = mashup.arrange([_track(name) for name in "abcd"])

    bridge, last, outro = parts[-3:]
    sung = [p.vocal_bar for p in parts if p.vocal == last.vocal]
    assert (bridge.kind, last.kind) == ("bridge", "chorus")
    assert outro.kind == "outro"
    assert bridge.vocal == last.vocal and bridge.vocal_bar == last.vocal_bar
    assert sung.count(last.vocal_bar) >= 3


@pytest.mark.parametrize("off", [-4, -2, 1, 3, 5])
def test_a_voice_in_another_key_is_moved_into_the_key_of_the_music(off):
    tune = np.array([60, 64, 67, 64, 65, 69, 72, 69, 67, 71, 74, 71] * 2)
    chords = [(48, 52, 55), (53, 57, 60), (55, 59, 62)] * 2
    starts = np.arange(0, 13, 2.0)
    singer = Track("a", Song(120.0), np.zeros((1, 4)), True, False)
    player = Track("b", Song(120.0), np.zeros((1, 4)), False, True)
    singer.notes = mashup_harmony.sung_notes(_notes(tune - off), starts)
    player.chords = mashup_harmony.played_tones(_notes(chords, 2.0), starts)

    fits = mashup_harmony.fits(singer, 0, player, 0, 6)

    assert mashup_harmony.known(singer, player)
    assert mashup_harmony.SHIFTS[int(np.argmax(fits))] == off
    assert fits.max() > mashup_harmony.REAL_SONG_FIT


def test_a_voice_is_moved_only_as_far_as_it_still_sounds_natural():
    singer, player = _track("a"), _track("b")
    singer.notes = np.tile(np.eye(12)[0], (40, 1))
    player.chords = np.tile(np.eye(12)[6] * 3 - 0.25, (40, 1))
    player.chords[:, 2] = 1.5

    found = mashup.music_for(singer, player, [("chorus", 16, 8)])

    assert found.tunes == (2,)
    moved = mashup_harmony.fit(singer, 16, player, 16, 8, 2 - 12)
    assert moved == pytest.approx(1.5)


def _agreeing(singer, player, sung_bar, played_bar, shift):
    note = 5 if sung_bar < 16 else 0
    singer.notes[sung_bar : sung_bar + 8] = np.eye(12)[note]
    tone = np.eye(12)[(note + shift) % 12] * 3 - 0.25
    player.chords[played_bar : played_bar + 8] = tone


def test_a_verse_and_a_chorus_each_get_a_key_that_agrees():
    singer, player = _track("a"), _track("b")
    singer.notes, player.chords = np.zeros((40, 12)), np.zeros((40, 12))
    _agreeing(singer, player, 8, 8, 2)
    _agreeing(singer, player, 16, 16, -2)

    found = mashup.music_for(
        singer, player, [("verse", 8, 8), ("chorus", 16, 8)]
    )

    assert min(found.fits) >= mashup.GOOD_FIT
    assert found.tunes == (2, -2)


def test_music_that_agrees_is_taken_from_any_part_of_the_song():
    singer, player = _track("a"), _track("b")
    singer.notes, player.chords = np.zeros((40, 12)), np.zeros((40, 12))
    _agreeing(singer, player, 16, 0, 0)

    found = mashup.music_for(singer, player, [("chorus", 16, 8)])

    assert found.starts == [0] and found.tunes == (0,)


def test_music_that_never_agrees_steps_back_and_leaves_the_drums():
    singer, player = _track("a"), _track("b")
    singer.notes = np.tile(np.eye(12)[0], (40, 1))
    player.chords = np.tile(np.eye(12)[6] * 3 - 0.25, (40, 1))
    clash = Part("chorus", 8, 1, 16, 0, 16, tune=0)
    agree = Part("chorus", 8, 1, 16, 0, 16, tune=6)

    clashing = mashup.clashing_parts([clash, agree], [singer, player])

    assert clashing == {0}
    course = mashup_tension.plan_of([clash, agree], clashing)
    assert course.clashes.tolist() == [True] * 8 + [False] * 8
    chords = _tones([60.0, 700.0], 16 * BAR)
    out = mashup_tension.shaped(chords, course, BAR)

    def lost(first, last):
        middle, bass = (
            _cut(chords, out, hz, first, last) for hz in (700.0, 60.0)
        )
        return middle - bass

    assert lost(0, 1) > lost(9, 15) + 8.0


def test_a_silent_voice_has_no_key():
    silent = np.zeros((4 * RATE, 2), dtype=np.float32)
    starts = [0.0, 2.0, 4.0]

    assert not mashup_harmony.sung_notes(silent, starts).any()
    assert not mashup_harmony.played_tones(silent, starts).any()


def test_a_song_that_was_already_mastered_keeps_its_tone_and_width():
    rng = np.random.default_rng(2)
    seconds = 20
    t = np.arange(seconds * RATE) / RATE
    beat = np.exp(-((t * 2) % 1.0) * 8)
    low = np.sin(2 * np.pi * 70 * t) * beat
    middle = np.cumsum(rng.normal(size=(t.size, 2)), axis=0)
    middle -= np.stack(
        [np.convolve(m, np.ones(400) / 400, "same") for m in middle.T], axis=1
    )
    song = 0.25 * low[:, None] + 0.1 * middle / np.std(middle)
    song = song.astype(np.float32) * 0.6

    config = smart_mastering.SmartMasteringConfig(
        **smart_mastering.FINISHED_RECORDS
    )
    out, _rate = smart_mastering.SmartMastering(config).process(song.T, RATE)
    out = np.asarray(out)
    out = out if out.shape[0] == 2 else out.T

    def bands(audio):
        power = np.abs(np.fft.rfft(audio, axis=1)) ** 2
        hz = np.fft.rfftfreq(audio.shape[1], 1 / RATE)
        edges = (40, 120, 500, 2000, 6000, 14000)
        return np.array(
            [
                10 * np.log10(power[:, (hz >= a) & (hz < b)].sum())
                for a, b in zip(edges[:-1], edges[1:], strict=True)
            ]
        )

    def width(audio):
        side, both = audio[0] - audio[1], audio[0] + audio[1]
        return 10 * np.log10(np.mean(side**2) / np.mean(both**2))

    moved = bands(out) - bands(song.T)
    assert np.ptp(moved) < 6.0
    assert abs(width(out) - width(song.T)) < 3.0
