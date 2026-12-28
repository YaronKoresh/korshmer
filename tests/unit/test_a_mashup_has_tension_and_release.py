import numpy as np
import pytest

from korshmer.audio_processing import (
    mashup,
    mashup_harmony,
    mashup_tension,
    mashup_voice,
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


def test_the_music_drops_away_before_a_chorus_and_lands_whole():
    parts = [
        Part("intro", 8, 0, 0),
        Part("verse", 8, 0, 8, 1, 0),
        Part("chorus", 8, 0, 16, 1, 8),
        Part("bridge", 8, 0, 24, 1, 8),
        Part("chorus", 8, 0, 32, 1, 8),
        Part("outro", 8, 0, 40),
    ]

    shapes = mashup_tension.shapes_of(parts, 4)

    drums = [shape.thin("drums", 4) for shape in shapes]
    bass = [shape.thin("bass", 4) for shape in shapes]
    level = [float(np.mean(shape.level_db)) for shape in shapes]
    assert drums[0][:4].all() and not drums[0][4:].any()
    assert drums[1][5:7].all() and bass[1][5:7].all()
    assert drums[3][:7].all()
    assert not any(drums[n].any() or bass[n].any() for n in (2, 4))
    assert level[2] == level[4] == max(level)
    assert level[1] <= -3 and level[3] <= -5
    assert drums[5][4:].all()


def test_the_strongest_chorus_comes_back_after_a_calm_bridge():
    parts = mashup.arrange([_track(name) for name in "abcd"])

    bridge, last, outro = parts[-3:]
    sung = [p.vocal_bar for p in parts if p.vocal == last.vocal]
    assert (bridge.kind, last.kind) == ("bridge", "chorus")
    assert outro.kind == "outro"
    assert bridge.vocal == last.vocal and bridge.vocal_bar == last.vocal_bar
    assert sung.count(last.vocal_bar) >= 3


def test_only_the_drums_leave_where_the_drums_rest():
    piece = np.full((BAR * 8, 2), 0.3, dtype=np.float32)
    parts = [Part("intro", 8, 0, 0), Part("verse", 8, 0, 8)]
    shapes = mashup_tension.shapes_of(parts, 4)
    heard = []

    def split(audio):
        heard.append(len(audio))
        return {"drums": audio / 3, "bass": audio / 3}

    intro, verse = mashup_tension.shaped(
        [piece, piece], [0, 0], shapes, BEAT, split
    )

    middle = BEAT // 2
    assert intro[middle, 0] == pytest.approx(0.1, abs=1e-3)
    assert intro[3 * BAR, 0] == pytest.approx(0.2, abs=1e-3)
    assert intro[5 * BAR, 0] == pytest.approx(0.3, abs=1e-3)
    assert verse[6 * BAR, 0] == pytest.approx(0.3, abs=1e-3)
    assert np.max(np.abs(np.diff(intro[:, 0]))) < 0.01
    assert heard and heard[0] < 2 * len(piece)
    assert piece[middle, 0] == pytest.approx(0.3)


def test_the_music_holds_its_breath_just_before_a_chorus():
    parts = [Part("verse", 4, 0, 0, 1, 0), Part("chorus", 4, 0, 4, 1, 4)]
    music = np.full((8 * BAR, 2), 0.3, dtype=np.float32)

    out = mashup_tension.with_gaps(music, parts, BAR, BEAT)

    drop = 4 * BAR
    assert not np.any(out[drop - BEAT // 2 : drop])
    assert np.array_equal(out[drop:], music[drop:])
    assert np.array_equal(out[: drop - BEAT], music[: drop - BEAT])


def test_evening_the_loudness_keeps_the_planned_rise():
    planned = np.repeat([-6.0, 0.0, -6.0, 0.0], 8)
    noise = np.random.default_rng(1).normal(size=(32 * BAR, 2)) * 0.1
    shaped = noise * 10 ** (np.repeat(planned, BAR) / 20)[:, None]
    shaped = shaped.astype(np.float32)

    kept = mashup_voice.evened(shaped, planned, BAR)
    flat = mashup_voice.evened(shaped)

    def rise(audio):
        calm = mashup._power_db(audio[2 * BAR : 6 * BAR])
        return mashup._power_db(audio[10 * BAR : 14 * BAR]) - calm

    assert rise(kept) == pytest.approx(6.0, abs=0.7)
    assert rise(flat) < rise(kept) - 1.5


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
    player.chords[:, 3] = 1.5

    found = mashup.music_for(singer, player, [("chorus", 16, 8)])

    assert found.tunes == (3,)
    moved = mashup_harmony.fit(singer, 16, player, 16, 8, 3 - 12)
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
    _agreeing(singer, player, 16, 16, -3)

    found = mashup.music_for(
        singer, player, [("verse", 8, 8), ("chorus", 16, 8)]
    )

    assert min(found.fits) >= mashup.GOOD_FIT
    assert found.tunes == (2, -3)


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
    first, second = mashup_tension.shapes_of([clash, agree], 4, clashing)
    assert not first.thin("drums", 4).any()
    assert first.thin("bass", 4).all() and first.thin("rest", 4).all()
    assert not second.changed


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


def test_drums_and_bass_come_from_the_separation_model(monkeypatch):
    from korshmer.audio_processing import separation_engine

    def layer(mix, _member, stem, *_how):
        return mix * {"drums": 0.5, "bass": 0.25}[stem]

    monkeypatch.setattr(separation_engine, "_specialist_stem", layer)
    audio = np.full((BAR, 2), 0.4, dtype=np.float32)

    found = mashup_tension.split_by_model(audio)

    assert np.allclose(found["drums"], 0.2)
    assert np.allclose(found["bass"], 0.1)


def test_a_missing_separation_model_does_not_stop_a_mashup(monkeypatch):
    from korshmer.audio_processing import separation_engine

    def missing(*_how):
        raise OSError("no connection")

    monkeypatch.setattr(separation_engine, "_specialist_stem", missing)
    audio = _notes([36, 60, 36, 60])

    found = mashup_tension.split_by_model(audio)

    assert set(found) == {"drums", "bass"}
    assert all(part.shape == audio.shape for part in found.values())
    assert mashup._rms(found["bass"]) > 0
