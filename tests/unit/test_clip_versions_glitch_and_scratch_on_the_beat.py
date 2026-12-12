import os
import sys

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication
from scipy import signal

from korshmer.audio_processing import clip_polish, clip_versions
from korshmer.audio_processing.clip_polish import ClipAudio, ClipFixCancelled
from korshmer.ui.managers.context_menu import ContextMenuManager
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline

RATE = 44100
BEAT = 0.5
BAR = 4 * BEAT


def beats_at(seconds):
    return seconds / BEAT


def _loop(path, bars=8, rate=RATE, levels=None, pauses=()):
    time = np.arange(int(rate * BAR * bars)) / rate
    audio = 0.2 * np.sin(2 * np.pi * 220 * time)
    hit = 0.6 * np.hanning(3000) * np.sin(np.arange(3000) * 0.15)
    for beat in range(4 * bars):
        first = int(beat * BEAT * rate)
        audio[first : first + 3000] += hit
    if levels is not None:
        audio *= np.repeat(levels, int(rate * BAR))[: audio.size]
    for beat in pauses:
        audio[int(beat * BEAT * rate) : int((beat + 1) * BEAT * rate)] = 0.0
    audio = audio.astype(np.float32)
    sf.write(str(path), audio, rate, subtype="FLOAT")
    return str(path), audio


def _version(path, style, seed=3, folder=None, **clip):
    return clip_versions.make_version(
        ClipAudio(path, **clip), style, beats_at, 4, seed, folder=folder
    )


def _changed(before, after):
    return np.where(np.abs(after - before) > 1e-4)[0]


@pytest.mark.parametrize("style", clip_versions.STYLES)
def test_a_version_changes_only_the_spots_it_plans_and_keeps_the_original(
    tmp_path, style
):
    path, before = _loop(tmp_path / "loop.wav")

    result = _version(path, style, folder=tmp_path / "out")

    after, rate = sf.read(result["path"])
    assert rate == RATE and after.shape == before.shape
    assert result["path"] != path and result["made"] == [result["path"]]
    assert np.array_equal(sf.read(path, dtype="float32")[0], before)
    planned = np.zeros(before.shape[0], dtype=bool)
    for _kind, first, last, _mix in result["events"]:
        planned[first:last] = True
    changed = _changed(before, after)
    assert changed.size and planned[changed].all()
    assert np.abs(after).max() <= np.abs(before).max() + 1e-4


def _names(spot):
    return {name for name, _lengths in clip_versions.SPOT_GLITCHES[spot]}


def _span(event):
    _kind, first, last, _mix = event
    return round(first / RATE, 3), round(last / RATE, 3)


def test_glitches_fall_on_the_beat_and_close_the_clip(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    events = _version(path, "glitch", folder=tmp_path)["events"]

    sixteenth = BEAT / 4 * RATE
    for _kind, first, _last, _mix in events:
        assert first / sixteenth == pytest.approx(
            round(first / sixteenth), abs=0.01
        )
    assert _span(events[-1])[1] == 16.0
    assert events[-1][0] in _names("end")


def test_a_glitch_version_is_heard_but_leaves_most_of_the_song_alone(
    tmp_path,
):
    path, before = _loop(tmp_path / "loop.wav", bars=32)

    after = sf.read(_version(path, "glitch", folder=tmp_path)["path"])[0]

    changed = _changed(before, after).size
    assert 0.01 * before.size < changed < 0.3 * before.size


def _takes(path, style, folder, seeds=range(1, 9)):
    return [
        _version(path, style, seed=seed, folder=folder / f"{style}{seed}")
        for seed in seeds
    ]


@pytest.mark.parametrize("style", clip_versions.STYLES)
def test_effects_do_not_come_back_on_a_fixed_rhythm(tmp_path, style):
    path, _before = _loop(tmp_path / "loop.wav", bars=32)

    takes = _takes(path, style, tmp_path)

    lengths = set()
    strengths = set()
    for take in takes:
        starts = sorted({event[1] for event in take["events"]})
        if len(starts) > 2:
            assert len(set(np.diff(starts).tolist())) > 1
        lengths |= {event[2] - event[1] for event in take["events"]}
        kinds = [event[0] for event in take["events"]]
        assert (
            all(len(set(kinds[k : k + 3])) > 1 for k in range(len(kinds) - 2))
            or style == clip_versions.SCRATCH
        )
        strengths |= {event[3] for event in take["events"]}
    assert len(lengths) >= (3 if style == clip_versions.GLITCH else 2)
    assert len(strengths) > len(takes)


def test_glitches_mark_the_drop_and_the_break(tmp_path):
    levels = np.array([0.25] * 8 + [1.0] * 8 + [0.25] * 8 + [1.0] * 8)
    path, _before = _loop(tmp_path / "song.wav", bars=32, levels=levels)
    rising = _names("rise") | {"dropout"}
    falling = _names("fall")

    for take in _takes(path, "glitch", tmp_path, range(1, 6)):
        ends = {_span(event)[1]: event[0] for event in take["events"]}
        assert ends[16.0] in rising and ends[48.0] in rising
        assert ends[32.0] in falling


def test_scratches_lead_into_the_drop(tmp_path):
    levels = np.array([0.25] * 8 + [1.0] * 8)
    path, _before = _loop(tmp_path / "song.wav", bars=16, levels=levels)

    for take in _takes(path, "scratch", tmp_path, range(1, 6)):
        assert 16.0 in {_span(event)[1] for event in take["events"]}


def test_a_pause_in_the_music_gets_a_fading_delay_throw(tmp_path):
    pauses = [4 * bar + 2 for bar in range(1, 16, 2)]
    path, before = _loop(tmp_path / "loop.wav", bars=16, pauses=pauses)

    thrown = []
    for take in _takes(path, "glitch", tmp_path):
        after = sf.read(take["path"])[0]
        for kind, first, last, _mix in take["events"]:
            if kind == "throw":
                assert round(first / RATE / BEAT) in pauses
                assert not np.any(before[first:last])
                tail = after[first:last]
                half = tail.shape[0] // 2
                assert np.abs(tail).max() > 0.01
                assert np.abs(tail[half:]).max() < np.abs(tail[:half]).max()
                thrown.append(kind)
    assert thrown


def test_glitches_wait_for_bar_lines_instead_of_cutting_into_a_bar(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav", bars=32)

    for take in _takes(path, "glitch", tmp_path):
        ends = {event[2] for event in take["events"]}
        for kind, _first, last, _mix in take["events"]:
            if kind == "throw" or last + 1 in ends:
                continue
            assert last / RATE / BAR == pytest.approx(
                round(last / RATE / BAR), abs=1e-3
            )


def test_a_glitch_replaces_the_music_instead_of_doubling_it():
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(4 * RATE) / RATE)
    source = tone.astype(np.float32)[:, None]
    out = source.copy()
    beat = int(BEAT * RATE)
    event = ("stutter", 4 * beat, 6 * beat, 0.9)

    clip_versions._glitch(
        source,
        out,
        [event],
        RATE,
        np.random.default_rng(1),
        lambda: None,
        np.array([0, 4 * beat]),
        beat,
    )

    stuttered = np.abs(out[4 * beat : 6 * beat, 0])
    hush = np.convolve(stuttered < 1e-3, np.ones(200), mode="valid")
    assert hush.max() == 200


def test_a_stutter_build_repeats_the_downbeat_of_its_bar():
    source = np.zeros((4 * RATE, 1), dtype=np.float32)
    source[:2000, 0] = np.sin(np.arange(2000) * 0.3)
    beat = RATE // 2

    looped = clip_versions._roll(
        source, 2 * beat, 2 * beat, RATE, {"beat": beat, "downbeat": 0}
    )
    plain = clip_versions._roll(
        source, 2 * beat, 2 * beat, RATE, {"beat": beat, "downbeat": 2 * beat}
    )

    assert np.abs(looped).max() > 0.1
    assert np.abs(plain).max() == 0.0


def test_a_reverse_swell_rises_into_the_next_downbeat():
    source = np.zeros((4 * RATE, 2), dtype=np.float32)
    hit = 0.8 * np.hanning(4000) * np.sin(np.arange(4000) * 0.2)
    source[2 * RATE : 2 * RATE + 4000] = hit[:, None]
    beat = RATE // 2

    swell = clip_versions._reverse(
        source, 2 * RATE - 2 * beat, 2 * beat, RATE, {"beat": beat}
    )

    quarter = swell.shape[0] // 4
    early = np.sqrt(np.mean(swell[:quarter] ** 2))
    late = np.sqrt(np.mean(swell[-quarter:] ** 2))
    assert late > 4 * early > 0


def test_effects_build_through_the_song_and_ease_off(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav", bars=32)

    takes = _takes(path, "glitch", tmp_path, range(1, 13))

    quarters = np.zeros(4)
    for take in takes:
        for event in take["events"][:-1]:
            quarters[min(3, int(event[1] / RATE / (8 * BAR)))] += 1
    assert quarters[0] < quarters[2]


def test_scratches_are_cut_in_rarely_and_close_the_clip(tmp_path):
    path, before = _loop(tmp_path / "loop.wav")

    result = _version(path, "scratch", folder=tmp_path)

    spans = [_span(event) for event in result["events"]]
    assert spans[-1][1] == 16.0
    assert len(spans) <= 12
    after = sf.read(result["path"])[0]
    assert _changed(before, after).size < 0.12 * before.size


def test_scratches_ride_with_the_music_without_jumping_out(tmp_path):
    path, before = _loop(tmp_path / "loop.wav")

    result = _version(path, "scratch", folder=tmp_path)

    after = sf.read(result["path"])[0]
    for _fill, first, last, _mix in result["events"]:
        level = np.mean(after[first:last] ** 2) / np.mean(
            before[first:last] ** 2
        )
        assert 10 * np.log10(level) < 3.0


def test_a_scratch_moves_the_record_forward_and_back_again():
    length = 22050
    flat = np.ones((RATE, 1), dtype=np.float32)
    ramp = (np.arange(RATE, dtype=np.float32) / RATE)[:, None]

    gain = clip_versions.scratch_piece(flat, 1000, length, RATE, "baby")[:, 0]
    heard = clip_versions.scratch_piece(ramp, 1000, length, RATE, "baby")[:, 0]

    loud = gain > 0.2
    where = np.where(loud, heard / np.where(loud, gain, 1.0), np.nan)
    forward = where[: length // 2][loud[: length // 2]]
    back = where[length // 2 :][loud[length // 2 :]]
    assert np.all(np.diff(forward) >= -1e-4)
    assert np.all(np.diff(back) <= 1e-4)
    assert back[-1] < forward[-1]


def test_the_chirp_cuts_the_fader_at_the_end_of_each_stroke():
    flat = np.ones((RATE, 1), dtype=np.float32)

    gain = clip_versions.scratch_piece(flat, 0, 22050, RATE, "chirp")[:, 0]

    assert gain[int(0.15 * 22050)] > 0.5 and gain[int(0.65 * 22050)] > 0.5
    assert gain[int(0.4 * 22050)] == pytest.approx(0.0, abs=1e-6)
    assert gain[int(0.9 * 22050)] == pytest.approx(0.0, abs=1e-6)


def test_a_slow_scratch_sounds_darker_than_a_fast_one():
    time = np.arange(RATE) / RATE
    bright = np.sin(2 * np.pi * 6000 * time).astype(np.float32)[:, None]

    slow = clip_versions.scratch_piece(bright, 0, RATE, RATE, "baby", reach=300)
    fast = clip_versions.scratch_piece(
        bright, 0, RATE, RATE, "baby", reach=9000
    )

    assert np.sqrt(np.mean(slow**2)) < 0.5 * np.sqrt(np.mean(fast**2))


@pytest.mark.parametrize("fill", clip_versions.SCRATCH_FILLS)
@pytest.mark.parametrize("length", [1378, 5512, 22050])
def test_a_scratch_hand_moves_the_record_at_a_turntable_speed(fill, length):
    rng = np.random.default_rng(4)

    offsets, _fader = clip_versions.scratch_motion(fill, length, rng=rng)

    speed = np.abs(np.gradient(offsets))
    assert 0.3 < speed.max() < 2.0
    assert speed.mean() < 1.0


def test_scratch_strokes_are_no_shorter_than_an_eighth_of_a_beat(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav", bars=32)

    for take in _takes(path, "scratch", tmp_path, range(1, 6)):
        for _fill, first, last, _mix in take["events"]:
            assert last - first >= BEAT / 8 * RATE - 2


def test_a_scratch_keeps_the_low_body_of_its_sample():
    time = np.arange(2 * RATE) / RATE
    voice = 0.5 * np.sin(2 * np.pi * 150 * time).astype(np.float32)[:, None]

    piece = clip_versions._vinyl(
        clip_versions.scratch_piece(voice, 1000, 11025, RATE, "baby"), RATE
    )[:, 0]

    spectrum = np.abs(np.fft.rfft(piece)) ** 2
    hz = np.fft.rfftfreq(piece.size, 1 / RATE)
    assert spectrum[hz < 400].sum() > 0.5 * spectrum.sum()


def test_a_slow_stroke_is_still_heard_like_a_real_record():
    flat = np.ones((RATE, 1), dtype=np.float32)

    gain = clip_versions.scratch_piece(flat, 0, 22050, RATE, "baby")[:, 0]

    assert np.mean(gain > 0.5) > 0.8


def _sung_song(bars=8):
    rng = np.random.default_rng(0)
    beat = int(BEAT * RATE)
    song = np.zeros(4 * bars * beat)
    time = np.arange(song.size) / RATE
    song += 0.3 * np.sin(2 * np.pi * 55 * time)
    snare = rng.standard_normal(4000) * np.exp(-np.arange(4000) / 600)
    for number in range(4 * bars):
        song[number * beat : number * beat + 4000] += 0.6 * snare
    notes = []
    for bar in range(bars):
        at = int((4 * bar + 1.5) * beat)
        span = np.arange(int(0.6 * RATE)) / RATE
        voice = signal.sawtooth(2 * np.pi * 130 * span)
        voice *= np.minimum(1.0, span / 0.01) * np.exp(-span * 1.5)
        song[at : at + span.size] += 0.4 * voice
        notes.append(at)
    song = (0.9 * song / np.abs(song).max()).astype(np.float32)
    return np.stack([song, song], axis=1), notes


def test_the_scratch_sample_is_a_sung_note_not_a_drum_hit():
    song, notes = _sung_song()
    beat = int(BEAT * RATE)

    starts = clip_versions.scratch_samples(
        song.mean(axis=1), RATE, 0, song.shape[0], beat
    )

    assert starts
    for start in starts:
        assert min(abs(start - note) for note in notes) < 0.1 * beat


def test_the_scratch_record_keeps_the_voice_and_drops_drums_and_bass():
    song, notes = _sung_song()
    beat = int(BEAT * RATE)
    plain = song[notes[2] : notes[2] + beat, 0]

    record = clip_versions.scratch_record(song, notes[2], RATE, beat)[:, 0]

    def shares(audio):
        power = np.abs(np.fft.rfft(audio)) ** 2
        hz = np.fft.rfftfreq(audio.size, 1 / RATE)
        total = power.sum()
        return power[hz < 80].sum() / total, power[hz > 4000].sum() / total

    bass, noise = shares(record)
    plain_bass, plain_noise = shares(plain)
    assert bass < 0.2 * plain_bass and noise < 0.5 * plain_noise


def test_a_scratch_bends_the_pitch_with_the_speed_of_the_hand():
    time = np.arange(2 * RATE) / RATE
    tone = np.sin(2 * np.pi * 220 * time).astype(np.float32)[:, None]
    length = RATE // 2

    offsets, fader = clip_versions.scratch_motion("baby", length)
    piece = clip_versions._render(tone, 1000, offsets, fader, RATE)[:, 0]

    speed = np.abs(np.gradient(offsets))
    peak = int(np.argmax(speed[: length // 2]))
    window = piece[peak - 1024 : peak + 1024] * np.hanning(2048)
    heard = np.argmax(np.abs(np.fft.rfft(window, 16384))) * RATE / 16384
    assert heard == pytest.approx(220 * speed[peak], rel=0.08)


def test_two_strokes_by_hand_are_not_identical():
    rng = np.random.default_rng(2)

    first, _ = clip_versions.scratch_motion("baby", 8000, rng=rng)
    second, _ = clip_versions.scratch_motion("baby", 8000, rng=rng)

    assert not np.allclose(first, second)


def test_a_fast_scratch_does_not_fold_highs_into_digital_whistles():
    time = np.arange(RATE) / RATE
    high = np.sin(2 * np.pi * 15000 * time).astype(np.float32)[:, None]
    positions = 1000 + 2.0 * np.arange(8000, dtype=np.float64)

    needle = clip_versions._needle(high, positions, RATE)
    plain = clip_versions._read_at(high, positions)

    assert np.sqrt(np.mean(needle**2)) < 0.2 * np.sqrt(np.mean(plain**2))


def test_a_scratch_routine_is_played_as_one_continuous_take(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav", bars=16)

    for take in _takes(path, "scratch", tmp_path, range(1, 4)):
        after = sf.read(take["path"])[0]
        for _fill, first, _last, _mix in take["events"]:
            edge = after[first - 8 : first + 8]
            assert np.abs(np.diff(edge)).max() < 0.5


def test_a_stutter_build_rises_in_pitch_toward_the_drop():
    time = np.arange(RATE) / RATE
    tone = np.sin(2 * np.pi * 440 * time).astype(np.float32)[:, None]

    built = clip_versions._roll(tone, 0, RATE // 2, RATE)[:, 0]

    def pitch(part):
        spectrum = np.abs(np.fft.rfft(part * np.hanning(part.size)))
        return np.argmax(spectrum) * RATE / part.size

    early, late = built[:4096], built[-4096:]
    assert pitch(late) > 1.3 * pitch(early)


def test_a_tape_stop_slows_down_into_silence():
    tone = np.full((RATE, 2), 0.5, dtype=np.float32)

    stopped = clip_versions._tape_stop(tone, 0, RATE // 2, RATE)

    assert np.abs(stopped[-1]).max() == pytest.approx(0.0, abs=1e-6)


def test_an_effect_blends_back_into_the_song_without_a_click():
    out = np.ones((1000, 1), dtype=np.float32)

    clip_versions._splice(out, np.zeros((400, 1), np.float32), 300, RATE)

    assert out[299, 0] == 1.0 and out[700, 0] == 1.0
    assert out[699, 0] > 0.9 and out[300, 0] > 0.9
    assert out[500, 0] == 0.0


def test_the_same_take_repeats_and_another_take_differs(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    first = _version(path, "glitch", seed=11, folder=tmp_path / "a")
    again = _version(path, "glitch", seed=11, folder=tmp_path / "b")
    others = [
        _version(path, "glitch", seed=seed, folder=tmp_path / f"s{seed}")
        for seed in range(1, 6)
    ]

    assert first["events"] == again["events"]
    assert np.array_equal(sf.read(first["path"])[0], sf.read(again["path"])[0])
    assert any(other["events"] != first["events"] for other in others)


def test_takes_get_their_own_seed():
    seeds = {
        clip_versions.version_seed("song.wav", "glitch", take)
        for take in range(1, 6)
    }

    assert len(seeds) == 5


def test_only_the_kept_part_of_a_cut_clip_is_changed(tmp_path):
    path, before = _loop(tmp_path / "loop.wav")

    result = _version(
        path, "glitch", folder=tmp_path, start=10.0, offset=3.0, duration=8.0
    )

    changed = _changed(before, sf.read(result["path"])[0])
    assert changed.min() >= 3.0 * RATE and changed.max() < 11.0 * RATE


def test_a_tempo_map_that_takes_one_time_at_a_time_still_works(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    result = clip_versions.make_version(
        ClipAudio(path),
        "glitch",
        lambda s: float(s) / BEAT,
        4,
        3,
        folder=tmp_path,
    )

    assert (
        result["events"] == _version(path, "glitch", folder=tmp_path)["events"]
    )


def test_a_clip_shorter_than_a_bar_is_left_as_it_was(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav", bars=8)

    result = _version(path, "scratch", folder=tmp_path, duration=1.5)

    assert result["path"] == path
    assert result["summary"] == clip_versions.SHORT_SUMMARY
    assert os.listdir(tmp_path) == ["loop.wav"]


def test_a_silent_clip_is_left_as_it_was(tmp_path):
    path = str(tmp_path / "quiet.wav")
    sf.write(path, np.zeros(RATE * 8, dtype=np.float32), RATE)

    result = _version(path, "glitch", folder=tmp_path)

    assert result["path"] == path
    assert result["summary"] == clip_versions.SILENT_SUMMARY


def test_a_cancelled_version_writes_nothing(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")
    folder = tmp_path / "out"

    with pytest.raises(ClipFixCancelled):
        clip_versions.make_version(
            ClipAudio(path),
            "scratch",
            beats_at,
            4,
            3,
            cancelled=lambda: True,
            folder=folder,
        )

    assert not folder.exists() or not os.listdir(folder)


def test_a_version_of_a_version_does_not_pile_up_names(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")
    first = _version(path, "glitch", folder=tmp_path)

    second = _version(first["path"], "scratch", folder=tmp_path)

    name = os.path.basename(second["path"])
    assert name.startswith("loop_scratch3_") and "glitch" not in name


def test_an_unknown_style_is_refused(tmp_path):
    path, _before = _loop(tmp_path / "loop.wav")

    with pytest.raises(ValueError):
        _version(path, "chopped")


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def edits_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    return tmp_path / "data"


def _timeline(qapp):
    timeline = ArrangerTimeline()
    timeline.resize(1100, 600)
    timeline.show()
    qapp.processEvents()
    timeline.btn_snap.setChecked(False)
    timeline.btn_even_bpm.setChecked(False)
    timeline.model.tempo = 120.0
    return timeline


def _menu(timeline, clip):
    item = timeline.piano_roll._clip_items[clip.id]
    spot = timeline.piano_roll.mapFromScene(item.sceneBoundingRect().center())
    actions = timeline.clip_menu_actions(spot)
    return ContextMenuManager().create_piano_roll_menu(None, actions)


def _choose(timeline, clip, label):
    said = []
    timeline.clip_edit_status.connect(said.append)
    menu = _menu(timeline, clip)
    next(a for a in menu.actions() if a.text() == label).trigger()
    timeline.wait_for_clip_edits()
    QApplication.processEvents()
    return said


def test_right_clicking_a_clip_offers_glitch_and_scratch_versions(
    qapp, tmp_path
):
    timeline = _timeline(qapp)
    clip = timeline.add_audio_clip(_loop(tmp_path / "loop.wav")[0], 0.0)

    menu = _menu(timeline, clip)
    labels = [action.text() for action in menu.actions()]

    assert "Make a Glitch Version" in labels
    assert "Make a Scratch Version" in labels
    assert labels.index("Make a Glitch Version") > labels.index(
        "Fix Clip Automatically"
    )


def test_a_glitch_version_replaces_the_clip_in_one_undo_step(
    qapp, tmp_path, edits_folder
):
    timeline = _timeline(qapp)
    original, _before = _loop(tmp_path / "loop.wav")
    clip = timeline.add_audio_clip(original, 0.0)

    said = _choose(timeline, clip, "Make a Glitch Version")

    made = timeline.model.clip_by_id(clip.id)
    assert made.path != original and os.path.isfile(made.path)
    assert made.start == 0.0
    assert "glitches were added on the beat" in said[-1]

    timeline.undo()
    assert timeline.model.clip_by_id(clip.id).path == original


def test_running_a_version_again_gives_another_take(
    qapp, tmp_path, edits_folder
):
    timeline = _timeline(qapp)
    original, _before = _loop(tmp_path / "loop.wav")
    clip = timeline.add_audio_clip(original, 0.0)

    _choose(timeline, clip, "Make a Scratch Version")
    first = timeline.model.clip_by_id(clip.id).path
    timeline.undo()
    said = _choose(timeline, clip, "Make a Scratch Version")
    second = timeline.model.clip_by_id(clip.id).path

    assert first != original and second != original and first != second
    assert "scratches were cut in on the beat" in said[-1]


def test_a_clip_too_short_for_a_version_is_left_alone_with_a_reason(
    qapp, tmp_path, edits_folder
):
    timeline = _timeline(qapp)
    short = str(tmp_path / "short.wav")
    sf.write(short, 0.3 * np.ones(int(RATE * 1.2), dtype=np.float32), RATE)
    clip = timeline.add_audio_clip(short, 0.0)

    said = _choose(timeline, clip, "Make a Glitch Version")

    assert timeline.model.clip_by_id(clip.id).path == short
    assert "nothing changed" in said[-1] and "shorter than one bar" in said[-1]
