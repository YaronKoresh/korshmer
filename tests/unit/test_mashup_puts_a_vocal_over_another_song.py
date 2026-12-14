import sys

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import clip_polish, clip_stems, mashup
from korshmer.audio_processing.mashup import Section, Song, Track
from korshmer.ui.managers.context_menu import ContextMenuManager
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

RATE = 22050
FULL = mashup.SAMPLE_RATE
NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FORM = (
    ("intro", 4),
    ("verse", 8),
    ("chorus", 8),
    ("break", 4),
    ("verse", 8),
    ("chorus", 8),
    ("outro", 4),
)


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


def _beats(bpm, count, drift=0.01):
    times, at = [], 0.3
    for number in range(count):
        times.append(at)
        at += 60.0 / (bpm * (1 + drift * np.sin(2 * np.pi * number / count)))
    return np.asarray(times)


def _put(buffer, sound, at, pan=0.5):
    first = int(at * FULL)
    last = min(len(buffer), first + len(sound))
    buffer[first:last, 0] += sound[: last - first] * (1 - pan)
    buffer[first:last, 1] += sound[: last - first] * pan


def _note(hz, length, rich=True):
    t = np.arange(length) / FULL
    if not rich:
        return np.sin(2 * np.pi * hz * t)
    return sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 8))


def _full_song(bpm, root, seed):
    noise = np.random.default_rng(seed)
    beats = _beats(bpm, sum(bars for _kind, bars in FORM) * 4 + 4)
    size = int((beats[-1] + 1) * FULL)
    music = np.zeros((size, 2))
    vocal = np.zeros((size, 2))
    home = NOTES[root]
    number = 0
    for kind, bars in FORM:
        loud = 1.0 if kind == "chorus" else 0.55
        chords = (5, 7, 0, 9) if kind == "chorus" else (0, 5, 7, 5)
        for bar in range(bars):
            degree = chords[bar % 4]
            for count in range(4):
                at, after = beats[number], beats[number + 1]
                length = int((after - at) * FULL)
                hit = np.arange(int(0.2 * FULL))
                if count % 2 == 0:
                    sweep = 50 + 80 * np.exp(-hit / FULL * 30)
                    kick = np.sin(2 * np.pi * np.cumsum(sweep) / FULL)
                    _put(
                        music, kick * np.exp(-hit / FULL * 18) * 0.9 * loud, at
                    )
                else:
                    snare = noise.standard_normal(hit.size)
                    _put(
                        music, snare * np.exp(-hit / FULL * 25) * 0.3 * loud, at
                    )
                tick = np.arange(int(0.04 * FULL))
                for half in (0.0, 0.5):
                    hat = np.diff(noise.standard_normal(tick.size + 1))
                    _put(
                        music,
                        hat * np.exp(-tick / FULL * 120) * 0.1 * loud,
                        at + half * (after - at),
                        0.7,
                    )
                bass = 55 * 2 ** (((home + degree) % 12) / 12)
                _put(music, _note(bass, length, False) * 0.3 * loud, at)
                for step in (0, 4, 7):
                    hz = 220 * 2 ** (((home + degree + step) % 12) / 12)
                    _put(music, _note(hz, length) * 0.03 * loud, at, 0.35)
                rest = bar % 4 == 3 and count >= 2
                if kind in ("verse", "chorus") and not rest:
                    tune = (0, 2, 4, 7) if kind == "verse" else (7, 9, 12, 9)
                    hz = 330 * 2 ** (((home + tune[count]) % 12) / 12)
                    edge = np.minimum(1, np.arange(length) / (0.02 * FULL))
                    edge = np.minimum(
                        edge, np.arange(length)[::-1] / (0.04 * FULL)
                    )
                    _put(vocal, _note(hz, length) * edge * 0.1, at)
                number += 1
    return vocal.astype(np.float32), music.astype(np.float32)


def _full_take(tmp_path, name, bpm, root, seed):
    vocal, music = _full_song(bpm, root, seed)
    paths = []
    for kind, audio in (("vocal", vocal), ("music", music)):
        path = tmp_path / f"{name}_{kind}.wav"
        sf.write(str(path), audio, FULL)
        paths.append(str(path))
    return mashup.Take(name, Song(bpm, root), *paths)


def test_the_key_moves_the_shortest_way():
    assert mashup.key_shift(Song(120.0, "B"), 0) == 1
    assert mashup.key_shift(Song(120.0, "D"), 0) == -2
    assert mashup.key_shift(Song(120.0, "A", "Minor"), 0) == 0


def test_the_common_key_needs_the_least_moving():
    songs = [Song(120.0, "C"), Song(120.0, "D"), Song(120.0, "C")]

    assert mashup.common_key(songs) == 0


def test_half_and_double_time_count_as_close_tempos():
    assert mashup.tempo_ratio(64.0, 128.0) == pytest.approx(1.0)
    assert mashup.tempo_ratio(256.0, 128.0) == pytest.approx(1.0)


def test_every_song_close_enough_in_tempo_is_kept():
    bpm, reaches = mashup.common_tempo([120.0, 126.0, 62.0, 175.0, 100.0])

    assert bpm in (120.0, 126.0, 124.0)
    assert reaches[:3] == ["full", "full", "full"]
    assert reaches[3] is None
    assert reaches[4] == "vocal"


def test_sections_are_named_by_voice_level_and_repeats():
    singing = np.array([0] * 4 + [1] * 16 + [0] * 4 + [1] * 16 + [0] * 4)
    played = np.array(
        [-30.0] * 4
        + [-30.0] * 8
        + [-24.0] * 8
        + [-30.0] * 4
        + [-30.0] * 8
        + [-24.0] * 8
        + [-30.0] * 4
    )
    verse = np.eye(12)[0] + np.eye(12)[7]
    chorus = np.eye(12)[5] + np.eye(12)[9]
    tones = np.array(
        [verse] * 12 + [chorus] * 8 + [verse] * 12 + [chorus] * 8 + [verse] * 4
    )

    sections = mashup.find_sections(singing.astype(float), played, tones)

    assert [(s.first, s.bars, s.kind) for s in sections] == [
        (0, 4, "intro"),
        (4, 8, "verse"),
        (12, 8, "chorus"),
        (20, 4, "break"),
        (24, 8, "verse"),
        (32, 8, "chorus"),
        (40, 4, "outro"),
    ]


def _track(name, sung_kinds, bars=40):
    track = Track(name, Song(120.0), np.zeros((10, 4)), True, True)
    sections, at = [], 0
    for kind in sung_kinds:
        sections.append(Section(at, 8, kind, kind in ("verse", "chorus")))
        at += 8
    track.sections = tuple(sections)
    track.played = np.full(bars, -20.0)
    track.sung = np.zeros(bars)
    track.tones = np.tile(np.eye(12)[0], (bars, 1))
    return track


def test_every_singer_sings_a_verse_and_chorus_over_other_music():
    kinds = ("intro", "verse", "chorus", "break", "outro")
    tracks = [_track(name, kinds) for name in "abc"]

    parts = mashup.arrange(tracks)

    sung = [p for p in parts if p.vocal is not None]
    assert parts[0].kind == "intro" and parts[0].vocal is None
    assert parts[-1].kind == "outro" and parts[-1].vocal is None
    assert [(p.vocal, p.kind) for p in sung] == [
        (0, "verse"),
        (0, "chorus"),
        (1, "verse"),
        (1, "chorus"),
        (2, "verse"),
        (2, "chorus"),
    ]
    assert all(p.music != p.vocal for p in sung)
    assert all(a.music != b.music for a, b in zip(sung, sung[1:], strict=False))
    assert {p.music for p in sung} == {0, 1, 2}


def test_a_song_far_in_tempo_only_sings():
    kinds = ("intro", "verse", "chorus", "break", "outro")
    tracks = [_track(name, kinds) for name in "abc"]
    tracks[2].vocal_only = True

    parts = mashup.arrange(tracks)

    assert 2 in {p.vocal for p in parts}
    assert 2 not in {p.music for p in parts}


def test_music_with_a_silent_bar_is_not_put_under_a_voice():
    track = _track("a", ("verse",))
    track.played[5] = -60.0

    assert not mashup.music_holds(track, 0, 8)
    assert mashup.music_holds(track, 8, 8)


def test_a_vocal_ends_at_the_first_breath():
    vocal = np.zeros((FULL, 2), dtype=np.float32)
    vocal[: FULL // 2] = 0.3

    end = mashup.breath_after(vocal, FULL // 4, FULL, 0.3)

    assert end == FULL // 2


def test_uneven_beats_land_on_an_even_grid():
    beats = _beats(120.0, 24, drift=0.05)
    audio = np.zeros((int((beats[-1] + 1) * FULL), 2), dtype=np.float32)
    for at in beats:
        first = int(at * FULL)
        audio[first : first + 200] = 0.8

    out = mashup.warp_beats(audio, beats, 120.0, 0)

    grid = 0.5 * FULL
    for number in range(2, 20):
        near = out[int(number * grid - 0.05 * FULL) :, 0]
        found = int(np.argmax(np.abs(near) > 0.2)) - int(0.05 * FULL)
        assert abs(found) / FULL < 0.01


def test_separated_stems_are_reused(tmp_path, edits_folder):
    song = _wav(tmp_path / "song.wav")
    calls = []

    def separate(path, folder):
        calls.append(path)
        return [(clip_stems.VOCALS, _wav(tmp_path / "v.wav"))]

    first = mashup.cached_stems(song, separate)
    again = mashup.cached_stems(song, separate)

    assert calls == [song]
    assert first == again == {clip_stems.VOCALS: str(tmp_path / "v.wav")}


def test_a_full_mashup_is_on_the_beat_and_never_sings_alone(
    tmp_path, edits_folder
):
    takes = [
        _full_take(tmp_path, "one", 124.0, "A", 1),
        _full_take(tmp_path, "two", 128.0, "C", 2),
        _full_take(tmp_path, "three", 63.0, "E", 3),
    ]

    result = mashup.build_mashup(takes, folder=str(tmp_path))
    audio, rate = sf.read(result.path)
    report = result.report

    assert rate == FULL and audio.shape[1] == 2
    assert set(result.singers) == {"one", "two", "three"}
    assert set(report["songs_used"]) == {"one", "two", "three"}
    assert report["left_out"] == []
    assert report["vocal_alone_bars"] == 0
    assert report["off_beat_ms"] < 15
    assert np.max(np.abs(audio)) <= 10 ** (mashup.LIMIT_DB / 20) + 1e-4
    assert "verse and chorus" in mashup.summary(result)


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

    def build(takes, bar_beats, folder=None, step=None):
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


def test_a_moved_song_file_is_named_instead_of_the_selection(
    qapp, tmp_path, edits_folder, monkeypatch
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_wav(tmp_path / "here.wav"), 0.0)
    gone = timeline.add_audio_clip(_wav(tmp_path / "moved.wav"), 4.0)
    timeline.track_panel._set_selection([("clip", clip.id), ("clip", gone.id)])
    gone.path = str(tmp_path / "music" / "moved.wav")
    made = []

    said = _run_mashup(timeline, clip, monkeypatch, tmp_path, made)

    assert made == []
    assert "moved or deleted" in said[-1]
    assert f"'{gone.name}'" in said[-1]
    assert "select two or more" not in said[-1]
