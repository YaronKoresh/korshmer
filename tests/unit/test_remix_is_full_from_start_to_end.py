import os
import sys
from dataclasses import replace

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import (
    clip_polish,
    clip_stems,
    mashup,
    remix_bed,
    remix_grid,
    stem_session,
)
from korshmer.audio_processing.remix_structure import RemixChoice
from korshmer.midi_generation import heard_music, remix_harmony
from korshmer.midi_generation.sung_lead import SUNG_LEAD_NAME
from korshmer.ui.widgets.arranger import timeline as timeline_module
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

RATE = 44100
BPM = 120.0
BAR = 240.0 / BPM
A_MINOR, F_MAJOR = (57, 60, 64), (53, 57, 60)
ALWAYS = {"drums", "bass", "chords", "pad"}


def _tone(pitches, seconds, level=0.1):
    t = np.arange(int(RATE * seconds)) / RATE
    waves = [
        np.sin(2 * np.pi * 440.0 * 2 ** ((p - 69) / 12) * t) for p in pitches
    ]
    return level * np.sum(waves, axis=0)


def _chords(chords, seconds=BAR):
    return np.concatenate([_tone(chord, seconds) for chord in chords])


def _stereo(mono):
    return np.column_stack([mono, mono]).astype(np.float32)


def _drums(seconds, bpm=BPM, first=0.0):
    out = np.zeros(int(RATE * seconds))
    rng = np.random.default_rng(0)
    t = np.arange(int(0.12 * RATE)) / RATE
    kick = 0.8 * np.sin(2 * np.pi * 60 * t) * np.exp(-t * 30)
    snare = 0.4 * rng.standard_normal(len(t)) * np.exp(-t * 40)
    for number, at in enumerate(np.arange(first, seconds - 0.2, 60 / bpm)):
        place = int(at * RATE)
        out[place : place + len(t)] += kick if number % 2 == 0 else snare
    return out


def _db(audio):
    return 10 * np.log10(np.mean(np.square(audio)) + 1e-12)


def _sung(first_bar, bars):
    pm = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    lead = pretty_midi.Instrument(program=52, name=SUNG_LEAD_NAME)
    line = (69, 72, 76, 74, 72, 71, 69, 67)
    lead.notes = [
        pretty_midi.Note(
            90,
            line[number % len(line)],
            (first_bar + number / 2) * BAR,
            (first_bar + number / 2 + 0.45) * BAR,
        )
        for number in range(bars * 2)
    ]
    pm.instruments.append(lead)
    return pm


def _backing(pm, voiced=None, seed=0):
    options = remix_harmony.remix_options(
        RemixChoice(style="Pop"), None, "A", "Minor", BPM, 1, None, voiced
    )
    return remix_harmony.compose_backing(replace(options, seed=seed), pm)


def _clip(path, start=0.0, seconds=None):
    class Clip:
        kind = remix_bed.BED
        muted = False

    clip = Clip()
    clip.path = str(path)
    clip.start = clip.origin = start
    clip.end = start + (seconds or sf.info(str(path)).duration)
    return clip


def test_the_old_music_loses_its_drums_and_its_low_bass():
    held = _chords([A_MINOR] * 4)
    bass = _tone((33,), 4 * BAR, 0.3)
    music = _stereo(held + bass + _drums(4 * BAR))

    bed = remix_bed.bed_of(music, RATE)

    spectrum = np.abs(np.fft.rfft(bed[:, 0]))
    freqs = np.fft.rfftfreq(len(bed), 1 / RATE)

    def level(low, high):
        return spectrum[(freqs > low) & (freqs < high)].max()

    assert bed.shape == music.shape
    assert level(200, 340) > 30 * level(40, 70)
    quiet = _stereo(held)
    ratio = np.sqrt(np.mean(bed**2) / np.mean(quiet**2))
    assert np.max(np.abs(bed)) < 1.6 * ratio * np.max(np.abs(quiet))


def test_a_long_song_is_split_without_a_seam(monkeypatch):
    monkeypatch.setattr(remix_bed, "BLOCK_S", 3.0)
    music = _stereo(_tone(A_MINOR, 10.0))

    held = remix_bed.held_part(music, RATE)

    middle = slice(RATE, 9 * RATE)
    assert np.allclose(held[middle], music[middle], atol=0.02)


def test_the_chords_of_the_old_music_are_heard_bar_by_bar():
    music = _stereo(_chords([A_MINOR, F_MAJOR] * 4))

    heard = remix_bed.heard_chords(music, RATE, 0.0, BAR)

    assert [(number, root, third) for number, root, third, _ in heard] == [
        (number, *((9, 3) if number % 2 == 0 else (5, 4)))
        for number in range(8)
    ]


def test_the_heard_chords_become_notes_the_band_can_follow(tmp_path):
    path = tmp_path / "bed.wav"
    sf.write(str(path), _stereo(_chords([A_MINOR, F_MAJOR] * 2)), RATE)
    pm = pretty_midi.PrettyMIDI(initial_tempo=BPM)

    heard_music.with_heard_music(pm, [_clip(path, 2 * BAR)], BPM)

    assert heard_music.follows_music(pm)
    notes = pm.instruments[0].notes
    first = {n.pitch % 12 for n in notes if n.start < 3 * BAR - 0.01}
    assert first == {9, 0, 4}
    assert min(n.start for n in notes) == pytest.approx(2 * BAR)


def test_a_place_on_the_bar_is_not_moved_by_rounding():
    assert heard_music.first_bar(3 * BAR + 1e-9, BAR, 0.0) == 0.0
    assert heard_music.first_bar(3 * BAR - 1e-9, BAR, 0.0) == 0.0
    assert heard_music.first_bar(0.5, BAR, 0.0) == pytest.approx(-0.5)


def test_the_band_plays_from_the_first_voice_and_not_the_first_sung_note():
    pm = _sung(8, 16)
    end = 26 * BAR - 0.2
    pm.instruments[0].control_changes.append(
        pretty_midi.ControlChange(110, 0, end)
    )

    composition = _backing(pm, voiced=(0.3, end))

    notes = [note for track in composition.tracks for note in track.notes]
    assert min(note.start for note in notes) < BAR
    assert max(note.end for note in notes) > 25 * BAR


@pytest.mark.parametrize("seed", range(4))
def test_every_part_of_a_remix_has_drums_bass_chords_and_pad(seed):
    composition = _backing(_sung(0, 48), voiced=(0.0, 48 * BAR), seed=seed)

    for section in composition.sections:
        assert set(section.roles) >= ALWAYS, section.name
        assert section.energy > 0.45, section.name
    drums = [t for t in composition.tracks if t.is_drum]
    hits = np.array([note.start for t in drums for note in t.notes])
    played = {int(at / BAR + 1e-6) for at in hits}
    assert len(played) >= 44


def test_spoken_words_over_real_music_get_its_chords_and_a_lead(tmp_path):
    path = tmp_path / "bed.wav"
    sf.write(str(path), _stereo(_chords([A_MINOR, F_MAJOR] * 8)), RATE)
    pm = _sung(0, 1)
    pm.instruments[0].notes = [
        pretty_midi.Note(90, 45, 0.3 * number, 0.3 * number + 0.15)
        for number in range(100)
    ]
    assert remix_harmony.is_spoken(pm)

    heard_music.with_heard_music(pm, [_clip(path)], BPM)
    composition = _backing(pm)

    chords = [set(c) for c in composition.bar_chords[:16] if c]
    minor = sum({9, 0, 4} <= chord for chord in chords[::2])
    major = sum({5, 9, 0} <= chord for chord in chords[1::2])
    assert minor >= 6 and major >= 6
    assert any("counter" in s.roles for s in composition.sections)


def test_the_old_music_fills_the_places_where_the_band_rests():
    band = _stereo(_tone(A_MINOR, 24.0, 0.1))
    band[: 8 * RATE] = 0.0
    bed = _stereo(_tone(A_MINOR, 24.0, 0.01))

    mixed = remix_bed.with_bed(band, bed, RATE)

    alone = _db(mixed[2 * RATE : 6 * RATE])
    together = _db(mixed[14 * RATE : 20 * RATE])
    under = _db((mixed - band)[14 * RATE : 20 * RATE])
    assert abs(alone - together) < 6.0
    assert under < _db(band[14 * RATE : 20 * RATE])


def test_without_a_band_the_old_music_plays_as_it_is():
    bed = _stereo(_tone(A_MINOR, 4.0))

    assert np.allclose(remix_bed.with_bed(np.zeros_like(bed), bed, RATE), bed)


def test_the_mix_of_the_editor_has_the_old_music_under_the_voice(tmp_path):
    voice, bed = tmp_path / "voice.wav", tmp_path / "bed.wav"
    sf.write(str(voice), _stereo(_tone((69,), 12.0, 0.2)), RATE)
    sf.write(str(bed), _stereo(_chords([A_MINOR, F_MAJOR] * 3)), RATE)
    clips = [
        {
            "path": str(voice),
            "start": 0.0,
            "kind": "vocals",
            "balanced": True,
            "gain": 1.0,
        },
        {"path": str(bed), "start": 0.0, "kind": remix_bed.BED, "gain": 1.0},
    ]

    alone = stem_session.mix_render_with_clips(
        None, clips[:1], str(tmp_path / "alone.wav")
    )
    both = stem_session.mix_render_with_clips(
        None, clips, str(tmp_path / "both.wav")
    )

    without = sf.read(alone, dtype="float32")[0]
    mixed = sf.read(both, dtype="float32")[0]

    def share(audio, pitch):
        t = np.arange(4 * RATE) / RATE
        tone = np.exp(-2j * np.pi * 440.0 * 2 ** ((pitch - 69) / 12) * t)
        part = audio[2 * RATE : 6 * RATE, 0]
        return abs(np.mean(part * tone)) / np.sqrt(np.mean(part**2))

    assert share(mixed, 60) > 5 * share(without, 60)
    assert share(mixed, 69) > share(mixed, 60)


def _stems(tmp_path, bpm, late, seconds=48.0):
    voice = np.zeros(int(RATE * seconds))
    for at in np.arange(late + 8 * 60 / bpm, seconds - 1.0, 4 * 60 / bpm):
        place = int(at * RATE)
        piece = _tone((69,), 0.8, 0.3) * np.hanning(int(RATE * 0.8))
        voice[place : place + len(piece)] += piece
    music = _drums(seconds, bpm, late) + _tone(A_MINOR, seconds, 0.03)
    paths = tmp_path / "vocals.wav", tmp_path / "music.wav"
    for path, sound in zip(paths, (voice, music), strict=True):
        sf.write(str(path), _stereo(sound), RATE)
    return tuple(map(str, paths))


def test_the_voice_and_the_old_music_are_placed_on_the_beat(tmp_path):
    stems = _stems(tmp_path, 121.0, 0.37)
    clip = clip_polish.ClipAudio(stems[0], 5.0, 0.0, 48.0)

    placed = remix_grid.on_song_grid(stems, clip, BPM, 4, 0.0, str(tmp_path))

    voice = mashup._mono(sf.read(placed.vocal, dtype="float32")[0])
    music = sf.read(placed.music, dtype="float32")[0]
    assert len(voice) == len(music)
    assert (placed.start / BAR) % 1.0 == pytest.approx(0.0, abs=1e-6)
    assert placed.start == pytest.approx(5.0, abs=BAR)
    assert (placed.length / BAR) % 1.0 == pytest.approx(0.0, abs=0.01)
    beats = mashup.find_beats(music, BPM) * BPM / 60.0
    off = np.abs((beats + 0.5) % 1.0 - 0.5) * 60.0 / BPM
    assert np.percentile(off, 90) < 0.03


def test_a_song_far_from_the_tempo_or_too_short_is_left_as_it_is(tmp_path):
    stems = _stems(tmp_path, 120.0, 0.2, 24.0)
    whole = clip_polish.ClipAudio(stems[0], 0.0, 0.0, 24.0)
    short = clip_polish.ClipAudio(stems[0], 0.0, 0.0, 3.0)

    folder = str(tmp_path)
    assert remix_grid.on_song_grid(stems, whole, 160.0, 4, 0.0, folder) is None
    assert remix_grid.on_song_grid(stems, short, 120.0, 4, 0.0, folder) is None


@pytest.fixture
def timeline(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(sys.argv)
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    made = ArrangerTimeline()
    made.resize(1100, 600)
    made.show()
    app.processEvents()
    made.btn_snap.setChecked(False)
    made.model.tempo = BPM
    return made


def _wav(path, seconds=4.0):
    sf.write(str(path), _stereo(_tone(A_MINOR, seconds)), RATE)
    return str(path)


def test_a_remixed_song_starts_on_a_bar_with_both_parts_together(
    timeline, tmp_path, monkeypatch
):
    clip = timeline.add_audio_clip(_wav(tmp_path / "song.wav"), 0.7)
    vocal, music = _wav(tmp_path / "v.wav"), _wav(tmp_path / "m.wav")
    monkeypatch.setattr(
        clip_stems,
        "separate_clip_file",
        lambda *a, **k: [("vocals", vocal), ("music", music)],
    )
    placed = remix_grid.OnGrid(
        _wav(tmp_path / "v2.wav", 6.0), _wav(tmp_path / "m2.wav", 6.0), BAR, 6.0
    )
    monkeypatch.setattr(remix_grid, "on_song_grid", lambda *a, **k: placed)
    ready = []
    timeline.remix_ready.connect(lambda *sent: ready.append(sent))

    timeline.make_remix(clip.id, RemixChoice())
    timeline.wait_for_clip_edits()
    QApplication.processEvents()

    parts = {c.kind: c for c in timeline.model.clips}
    assert set(parts) == {"vocals", remix_bed.BED}
    for part in parts.values():
        assert (part.start, part.offset) == (BAR, 0.0)
        assert part.duration == pytest.approx(6.0, abs=0.01)
        assert os.path.isfile(part.path)
    assert parts["vocals"].path == placed.vocal
    assert ready[0][1].heard


def test_every_part_of_the_fixed_vocal_keeps_its_place_over_the_music(
    timeline, tmp_path
):
    path = _wav(tmp_path / "voice.wav")
    parts = [
        timeline.add_audio_clip(path, start, kind="vocals")
        for start in (0.0, 5.0)
    ]
    bed = timeline.add_audio_clip(path, 0.0, kind=remix_bed.BED)
    for part in parts:
        part.balanced, part.gain = False, 0.4
    timeline.piano_roll.sync_with_model()

    assert timeline._music_level() is True

    ids = {part.id for part in parts}
    levels = [(c.balanced, c.gain) for c in timeline.model.clips if c.id in ids]
    assert levels == [(True, 1.0)] * 2
    tempos = {
        c.tempo_base[1] for c in timeline.model.clips if c.id in {*ids, bed.id}
    }
    assert tempos == {BPM}


def test_the_old_music_is_not_counted_as_one_more_song(timeline, tmp_path):
    path = _wav(tmp_path / "voice.wav")
    voice = timeline.add_audio_clip(path, 0.0, kind="vocals")
    bed = timeline.add_audio_clip(path, 0.0, kind=remix_bed.BED)

    songs, _tracks = timeline._music_material()
    assert songs == [voice.id]

    timeline._mute_beds()
    assert timeline.model.clip_by_id(bed.id).muted
    assert not timeline.model.clip_by_id(voice.id).muted


def test_a_vocal_that_sits_on_the_beat_is_not_moved_away_from_the_music(
    timeline, tmp_path, monkeypatch
):
    clip = timeline.add_audio_clip(
        _wav(tmp_path / "voice.wav"), 0.0, kind="vocals"
    )
    track = timeline.model.add_track("Backing")
    timeline.model.add_note(track.id, 60, 0.0, 0.5)
    timeline.piano_roll.load_model()
    steps = []
    monkeypatch.setattr(
        timeline,
        "_start_clip_edit",
        lambda _id, _label, wanted, *_a: steps.append(wanted),
    )
    for on_grid in (True, False):
        timeline._music = {
            "clip": clip.id,
            "notes": [],
            "vocal": True,
            "on_grid": on_grid,
        }
        assert timeline._music_fix() is True
    timeline._music = None

    assert steps[0] == timeline_module.REMIX_FIX_STEPS
    assert "align" not in steps[0] and "align" in steps[1]
