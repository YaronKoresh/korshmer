import sys

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import clip_polish, clip_stems, mashup
from korshmer.audio_processing.mashup import Fit, Material, Song, Turn
from korshmer.ui.managers.context_menu import ContextMenuManager
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

RATE = 22050


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def edits_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    return tmp_path / "data"


def _wav(path, seconds=2.0, hz=220.0, level=0.3):
    t = np.arange(int(RATE * seconds)) / RATE
    sf.write(str(path), level * np.sin(2 * np.pi * hz * t), RATE)
    return str(path)


def _song(bpm, seconds, hz, sung):
    t = np.arange(int(RATE * seconds)) / RATE
    beat = 60.0 / bpm
    music = 0.05 * np.sin(2 * np.pi * hz / 2 * t)
    noise = np.random.default_rng(int(bpm))
    for number in range(int(seconds / beat)):
        first = int(number * beat * RATE)
        hit = np.arange(min(len(t) - first, int(0.08 * RATE)))
        level = 0.8 if number % 4 == 0 else 0.4
        music[first : first + hit.size] += (
            level * noise.uniform(-1, 1, hit.size) * np.exp(-hit / 400)
        )
    vocal = 0.2 * np.sin(2 * np.pi * hz * t) * ((t > sung[0]) & (t < sung[1]))
    return vocal.astype(np.float32), music.astype(np.float32)


def _material(sung, played):
    return Material(
        tuple(-20.0 if on else None for on in sung),
        tuple(-20.0 if on else None for on in played),
    )


def test_the_key_moves_the_shortest_way():
    assert mashup.key_shift(Song(120, "C"), Song(120, "D")) == 2
    assert mashup.key_shift(Song(120, "C"), Song(120, "A#")) == -2
    assert mashup.key_shift(Song(120, "A", "Minor"), Song(120, "C")) == 0


def test_half_and_double_time_count_as_close_tempos():
    assert mashup.stretch_rate(120, 124) == pytest.approx(124 / 120)
    assert mashup.stretch_rate(70, 140) == pytest.approx(1.0)
    assert mashup.stretch_rate(160, 80) == pytest.approx(1.0)


def test_the_song_closest_to_all_others_sets_tempo_and_key():
    songs = [Song(100, "C"), Song(104, "D"), Song(108, "E")]

    anchor, plans = mashup.common_ground(songs)

    assert anchor == 1
    assert [plan.semitones for plan in plans] == [2, 0, -2]
    assert plans[1].rate == pytest.approx(1.0)


def test_a_song_too_far_in_tempo_is_left_out():
    anchor, plans = mashup.common_ground([Song(100), Song(102), Song(150)])

    assert anchor in (0, 1)
    assert plans[2] is None
    assert plans[0] is not None and plans[1] is not None


def test_a_stretched_part_gets_shorter():
    audio = np.random.default_rng(0).normal(0, 0.1, (RATE, 1))

    fitted = mashup.fitted(audio, RATE, Fit(1.25, 0, 0.0))

    assert len(fitted) == pytest.approx(RATE / 1.25, rel=0.02)


def test_the_bar_grid_starts_on_the_first_downbeat():
    _vocal, music = _song(120, 12.0, 220.0, (0, 0))
    late = np.concatenate([np.zeros(int(0.25 * RATE)), music])

    origin = mashup.bar_origin(late, RATE, 120.0)

    assert origin == pytest.approx(0.25, abs=0.03)


def test_vocals_take_turns_over_the_music_of_other_songs():
    sung = [False] + [True] * 8 + [False]
    materials = [_material(sung, [True] * 10) for _ in range(3)]

    turns = mashup.arrange(materials, budget=24)
    solos = [turn for turn in turns if len(turn.voices) == 1]

    singers = [turn.voices[0][0] for turn in solos]
    assert singers == sorted(singers)
    assert set(singers) == {0, 1, 2}
    assert all(turn.backing != turn.voices[0][0] for turn in solos)
    assert {turn.backing for turn in turns} == {0, 1, 2}


def test_the_voice_and_the_music_never_change_at_the_same_moment():
    sung = [False] + [True] * 8 + [False]
    materials = [_material(sung, [True] * 10) for _ in range(3)]

    turns = mashup.arrange(materials, budget=24)
    sung_turns = [turn for turn in turns if turn.voices]

    for before, after in zip(sung_turns, sung_turns[1:], strict=False):
        voices_change = {s for s, _ in before.voices} != {
            s for s, _ in after.voices
        }
        assert not (voices_change and before.backing != after.backing)


def test_the_mashup_opens_and_closes_on_music_and_ends_on_a_duet():
    sung = [False] + [True] * 8 + [False]
    materials = [_material(sung, [True] * 10) for _ in range(2)]

    turns = mashup.arrange(materials)

    assert turns[0].voices == () and turns[-1].voices == ()
    duet = turns[-2]
    assert {song for song, _phrase in duet.voices} == {0, 1}
    every_part = [turn for turn in turns if turn.voices]
    assert all(len(turn.backing_phrases) == turn.length for turn in turns)
    assert all(
        materials[turn.backing].played[index] is not None
        for turn in every_part
        for index in turn.backing_phrases
    )


def test_a_cappella_and_instrumental_songs_still_make_a_mashup():
    a_cappella = _material([True] * 8, [])
    instrumental = _material([], [True] * 8)

    turns = mashup.arrange([a_cappella, instrumental])

    assert any(turn.voices for turn in turns)
    assert all(turn.backing == 1 for turn in turns)


def test_no_mashup_without_any_vocal_or_any_music():
    assert mashup.arrange([_material([], [True] * 4)] * 2) == []
    assert mashup.arrange([_material([True] * 4, [])] * 2) == []


def test_every_vocal_moment_has_music_under_it():
    phrase, beat = RATE, RATE // 16
    tone = np.sin(2 * np.pi * 440 * np.arange(6 * phrase) / RATE)
    voice = (0.3 * tone).astype(np.float32)[:, None]
    band = np.full((6 * phrase, 1), 0.2, dtype=np.float32)
    silent = np.zeros_like(band)
    turns = [
        Turn((), 1, 1, (0,)),
        Turn(((0, 1),), 2, 1, (1, 2)),
        Turn(((1, 0), (0, 3)), 2, 0, (4, 5)),
        Turn((), 1, 0, (5,)),
    ]

    def mix(vocals, musics):
        return mashup.render(turns, vocals, musics, [0, 0], phrase, beat, RATE)[
            :, 0
        ]

    sung = np.abs(mix([voice, voice], [silent, silent]))
    played = np.abs(mix([silent, silent], [band, band]))

    blocks = len(sung) // beat
    for block in range(blocks):
        part = slice(block * beat, (block + 1) * beat)
        if sung[part].max() > 1e-3:
            assert played[part].max() > 0.05
    assert sung[-phrase // 2 :].max() < 1e-6
    assert len(sung) == 6 * phrase


def _tone(hz, seconds):
    t = np.arange(int(RATE * seconds)) / RATE
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)[:, None]


def _strength(audio, hz):
    spectrum = np.abs(np.fft.rfft(audio))
    return spectrum[int(round(hz * len(audio) / RATE))] / len(audio)


def test_the_next_song_blends_in_over_a_bar_before_it_takes_over():
    phrase, beat = RATE, RATE // 16
    bar = 4 * beat
    musics = [_tone(2000, 8), _tone(2500, 8)]
    silent = np.zeros((8 * RATE, 1), dtype=np.float32)
    turns = [Turn((), 2, 0, (0, 1)), Turn((), 2, 1, (2, 3))]

    out = mashup.render(
        turns, [silent, silent], musics, [0, 0], phrase, beat, RATE
    )[:, 0]
    swap = 2 * phrase
    blend = out[swap - bar : swap]
    after = out[swap + bar + beat : swap + 2 * bar]

    assert _strength(blend, 2000) > 0.02 and _strength(blend, 2500) > 0.02
    assert _strength(out[: swap - bar], 2500) < 1e-3
    assert _strength(after, 2000) < 1e-3
    assert _strength(after, 2500) > 0.1


def test_a_vocal_that_hands_over_rings_out_as_an_echo():
    phrase, beat = RATE, RATE // 16
    voice = _tone(440, 8)
    band = np.full((8 * RATE, 1), 0.2, dtype=np.float32)
    turns = [
        Turn((), 1, 0, (0,)),
        Turn(((0, 1),), 1, 0, (1,)),
        Turn((), 2, 0, (2, 3)),
        Turn((), 1, 0, (4,)),
    ]
    silent = np.zeros_like(band)

    sung = mashup.render(turns, [voice], [silent], [0], phrase, beat, RATE)[
        :, 0
    ]
    ended = 2 * phrase + beat

    assert np.abs(sung[ended : ended + 2 * beat]).max() > 0.01
    assert np.abs(sung[ended + 5 * beat :]).max() < 1e-6


def _lines(hz, *spans, seconds=6.0):
    t = np.arange(int(RATE * seconds)) / RATE
    on = np.zeros_like(t, dtype=bool)
    for low, high in spans:
        on |= (t >= low) & (t < high)
    return (0.3 * np.sin(2 * np.pi * hz * t) * on).astype(np.float32)[:, None]


def _at(seconds):
    return int(seconds * RATE)


def test_sections_end_where_the_singer_rests():
    sung = [False] + [True] * 8 + [False]
    rests = [False] * 11
    rests[3] = rests[7] = True

    sections = mashup._sections(_material(sung, []).sung, tuple(rests))

    assert sections == [(1, 2), (3, 4, 5, 6), (7, 8)]


def test_a_line_sung_across_the_section_end_is_finished():
    phrase, beat = RATE, RATE // 16
    voice = _lines(440, (1.0, 2.3), (2.6, 5.0))
    band = np.full((6 * RATE, 1), 0.2, dtype=np.float32)
    turns = [
        Turn((), 1, 0, (0,)),
        Turn(((0, 1),), 1, 0, (1,)),
        Turn((), 2, 0, (2, 3)),
        Turn((), 1, 0, (4,)),
    ]

    sung = mashup.render(
        turns, [voice], [np.zeros_like(band)], [0], phrase, beat, RATE
    )[:, 0]

    assert _strength(sung[_at(2.0) : _at(2.25)], 440) > 0.05
    assert np.abs(sung[_at(2.35) :]).max() < 1e-6


def test_the_next_singer_waits_for_the_last_line_to_end():
    phrase, beat = RATE, RATE // 16
    first = _lines(440, (1.0, 2.3))
    second = _lines(660, (1.9, 2.2), (2.5, 3.9))
    silent = np.zeros((6 * RATE, 1), dtype=np.float32)
    turns = [
        Turn((), 1, 0, (0,)),
        Turn(((0, 1),), 1, 0, (1,)),
        Turn(((1, 2),), 2, 0, (2, 3)),
        Turn((), 1, 0, (4,)),
    ]

    sung = mashup.render(
        turns, [first, second], [silent, silent], [0, 0], phrase, beat, RATE
    )[:, 0]

    handover = sung[_at(2.0) : _at(2.25)]
    assert _strength(handover, 440) > 0.05
    assert _strength(handover, 660) < 1e-3
    assert np.abs(sung[_at(2.35) : _at(2.45)]).max() < 1e-6
    assert _strength(sung[_at(2.6) : _at(3.8)], 660) > 0.05


def _sing_from_second_one(voice):
    phrase, beat = RATE, RATE // 16
    silent = np.zeros((6 * RATE, 1), dtype=np.float32)
    turns = [
        Turn((), 1, 0, (0,)),
        Turn(((0, 1),), 2, 0, (1, 2)),
        Turn((), 2, 0, (3, 4)),
    ]
    return mashup.render(turns, [voice], [silent], [0], phrase, beat, RATE)[
        :, 0
    ]


def test_a_part_starts_with_the_line_sung_just_before_it():
    sung = _sing_from_second_one(_lines(440, (0.7, 1.8), (2.1, 2.9)))

    assert _strength(sung[_at(0.75) : _at(0.95)], 440) > 0.05
    assert np.abs(sung[: _at(0.65)]).max() < 1e-6


def test_a_part_never_jumps_in_from_the_middle_of_a_line():
    sung = _sing_from_second_one(_lines(440, (0.2, 1.1), (1.35, 2.9)))

    assert np.abs(sung[: _at(1.3)]).max() < 1e-6
    assert _strength(sung[_at(1.4) : _at(2.0)], 440) > 0.05


def _levels(*values):
    return tuple(None if v is None else float(v) for v in values)


def test_calm_vocals_get_calm_music_and_strong_vocals_strong_music():
    singer = Material(_levels(None, -30, -30, -30, -30, -18, -18, -18, -18), ())
    player = Material(
        (),
        _levels(-30, -30, -30, -30, -30, -30, -18, -18, -18, -18, -30, -30),
    )

    turns = mashup.arrange([singer, player], budget=8)
    played = mashup.energies(player.played)

    for turn in turns:
        if not turn.voices:
            continue
        song, first = turn.voices[0]
        sung = mashup.energies(singer.sung)[first : first + turn.length]
        under = [played[i] for i in turn.backing_phrases]
        assert np.mean(np.abs(np.subtract(sung, under))) < 0.2


def test_energy_is_relative_to_each_song():
    assert mashup.energies((-30.0, None, -20.0)) == (0.0, None, 1.0)
    assert mashup.energies((-20.0, -21.0)) == pytest.approx(
        (0.583, 0.417), abs=0.01
    )


def test_bleed_of_the_music_is_cleaned_out_of_the_vocal():
    t = np.arange(2 * RATE) / RATE
    voice = 0.3 * np.sin(2 * np.pi * 440 * t)
    band = 0.3 * np.sin(2 * np.pi * 1500 * t)
    vocal = (voice + 0.1 * band).astype(np.float32)[:, None]
    music = (0.9 * band).astype(np.float32)[:, None]

    cleaned, rest = mashup.cleaner_stems(vocal, music)

    middle = slice(RATE // 2, 3 * RATE // 2)
    assert _strength(cleaned[middle, 0], 1500) < 0.2 * _strength(
        vocal[middle, 0], 1500
    )
    assert _strength(cleaned[middle, 0], 440) == pytest.approx(
        _strength(vocal[middle, 0], 440), rel=0.1
    )
    assert np.allclose(cleaned + rest, vocal + music, atol=1e-5)


def test_clip_separation_passes_the_asked_quality(
    tmp_path, edits_folder, monkeypatch
):
    asked = []
    monkeypatch.setattr(
        clip_stems,
        "vocals_of",
        lambda mix, **kwargs: (
            asked.append(kwargs.get("quality", clip_stems.CLIP_QUALITY))
            or mix * 0.5
        ),
    )
    song = _wav(tmp_path / "song.wav")

    clip_stems.separate_clip_file(song, quality="best")
    clip_stems.separate_clip_file(song)

    assert asked == ["best", clip_stems.CLIP_QUALITY]


def test_a_mashup_file_mixes_every_selected_song(tmp_path, edits_folder):
    takes = []
    for number, (bpm, hz, root) in enumerate(
        ((120, 440.0, "C"), (124, 494.0, "D"), (118, 330.0, "A"))
    ):
        vocal, music = _song(bpm, 40.0, hz, (4.0, 36.0))
        paths = []
        for kind, audio in (("vocal", vocal), ("music", music)):
            path = tmp_path / f"{kind}{number}.wav"
            sf.write(str(path), audio, RATE)
            paths.append(str(path))
        takes.append(mashup.Take(f"Song {number}", Song(bpm, root), *paths))

    result = mashup.build_mashup(takes)
    audio, rate = sf.read(result.path)

    assert rate == RATE
    assert set(result.singers) == {"Song 0", "Song 1", "Song 2"}
    assert len(result.players) >= 2
    assert np.max(np.abs(audio)) <= mashup.PEAK_LIMIT + 1e-6
    assert "take turns" in mashup.summary(result)


def _timeline(qapp):
    timeline = ArrangerTimeline()
    timeline.resize(1100, 600)
    timeline.show()
    qapp.processEvents()
    timeline.btn_snap.setChecked(False)
    timeline.model.tempo = 120.0
    return timeline


def _run_mashup(timeline, clip, monkeypatch, tmp_path, made):
    monkeypatch.setattr(
        clip_stems,
        "separate_clip_file",
        lambda *a, **k: (
            made.append(k.get("quality"))
            or [
                (clip_stems.VOCALS, _wav(tmp_path / "v.wav")),
                (clip_stems.MUSIC, _wav(tmp_path / "m.wav")),
            ]
        ),
    )
    monkeypatch.setattr(mashup, "song_of", lambda path: Song(120.0))
    asked = []

    def build(takes, bar_beats, step=None):
        asked.append(takes)
        target = clip_polish.fixed_clip_path(takes[0].vocal, "mashup")
        sf.write(target, np.zeros((RATE, 2)), RATE)
        return mashup.MashupResult(
            target, tuple(t.name for t in takes), ("x",), (), 4
        )

    monkeypatch.setattr(mashup, "build_mashup", build)
    said = []
    timeline.clip_edit_status.connect(said.append)
    item = timeline.piano_roll._clip_items[clip.id]
    spot = timeline.piano_roll.mapFromScene(item.sceneBoundingRect().center())
    menu = ContextMenuManager().create_piano_roll_menu(
        None, timeline.clip_menu_actions(spot)
    )
    next(a for a in menu.actions() if a.text() == "Make a Mashup").trigger()
    timeline.wait_for_clip_edits()
    QApplication.processEvents()
    made.extend(asked)
    return said


def test_a_mashup_uses_every_selected_clip(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    clips = [
        timeline.add_audio_clip(_wav(tmp_path / f"s{n}.wav"), 3.0 * n + 1.0)
        for n in range(4)
    ]
    timeline.piano_roll.scene.clearSelection()
    for clip in clips[:3]:
        timeline.piano_roll._clip_items[clip.id].setSelected(True)
    asked = []

    said = _run_mashup(timeline, clips[1], monkeypatch, tmp_path, asked)

    made = timeline.model.clips[-1]
    assert asked[:3] == [mashup.STEM_QUALITY] * 3
    assert [take.name for take in asked[3]] == [c.name for c in clips[:3]]
    assert made.name == " x ".join(c.name for c in clips[:3]) + " (mashup)"
    assert made.start == clips[0].start and not made.muted
    assert all(c.muted for c in clips[:3]) and not clips[3].muted
    assert "is ready" in said[-1]


def test_track_list_selection_chooses_the_mashup_songs(qapp, tmp_path):
    timeline = _timeline(qapp)
    clips = [
        timeline.add_audio_clip(_wav(tmp_path / f"s{n}.wav"), 3.0 * n)
        for n in range(3)
    ]
    panel = timeline.track_panel
    panel._set_selection([("clip", clips[0].id), ("clip", clips[2].id)])

    assert timeline.mashup_clip_ids(clips[2].id) == [clips[0].id, clips[2].id]
    assert timeline.mashup_clip_ids(clips[1].id) == [clips[1].id]


def test_one_selected_clip_asks_for_more_songs(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "solo.wav"), 0.0)
    timeline.add_audio_clip(_wav(tmp_path / "other.wav"), 4.0)
    timeline.piano_roll.scene.clearSelection()
    asked = []

    said = _run_mashup(timeline, clip, monkeypatch, tmp_path, asked)

    assert asked == []
    assert "select two or more" in said[-1]
    assert len(timeline.model.clips) == 2
