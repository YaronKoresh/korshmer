import contextlib
import ctypes
import types

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from korshmer import audio_processors, constants, live_render
from korshmer.core.audio_engine import AudioEngine
from korshmer.core.fluidsynth import POLYPHONY
from korshmer.live_render import START_SECONDS, LiveRender, LiveSynth
from korshmer.workers.live_playback import LivePlaybackThread

RATE = audio_processors.RENDER_SAMPLE_RATE
BPM = 120.0
LOUD = 0.5
TONE_HZ = 440.0


class FakeFs:
    def __init__(self, level=0.01):
        self.level = level
        self.notes = []

    def get_samples(self, count):
        block = np.full(count, self.level, np.float32)
        return block, block.copy()

    def note_on(self, channel, pitch, velocity):
        self.notes.append(pitch)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class ToneFs(FakeFs):
    def __init__(self, level):
        super().__init__(level)
        self.at = 0

    def get_samples(self, count):
        turns = (self.at + np.arange(count)) * TONE_HZ / RATE
        self.at += count
        block = np.sin(2 * np.pi * turns).astype(np.float32) * self.level
        return block, block.copy()


class FakeSynth:
    def __init__(self, level=0.01, sfid=1):
        self.fs = FakeFs(level)
        self.sfid = sfid
        self.used = 0

    @contextlib.contextmanager
    def using(self, fluid_dir, sf3_path, sample_rate=RATE):
        self.used += 1
        yield self.fs, self.sfid, {}


class NoSynth:
    def using(self, *args, **kwargs):
        raise AssertionError("no synth is needed without notes")


def _song(seconds=10.0, pitches=(60,)):
    midi = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    piano = pretty_midi.Instrument(0)
    for pitch in pitches:
        piano.notes.append(pretty_midi.Note(90, pitch, 0.0, seconds))
    midi.instruments.append(piano)
    return midi


def _play(render, synth, **kwargs):
    starts = []
    audio = render.run(
        synth,
        "fluid",
        "song.sf3",
        on_start=lambda: starts.append(render.rendered),
        **kwargs,
    )
    return audio, starts


def test_playback_starts_long_before_the_song_is_rendered():
    render = LiveRender(_song(seconds=30.0), BPM)

    audio, starts = _play(render, FakeSynth())

    assert len(starts) == 1
    assert starts[0] >= int(START_SECONDS * RATE)
    assert starts[0] < len(audio) / 20


def test_the_whole_song_and_its_tail_are_rendered():
    render = LiveRender(_song(seconds=4.0), BPM)

    audio, _starts = _play(render, FakeSynth())

    assert len(audio) >= int((4.0 + audio_processors.TAIL_SECONDS) * RATE)
    assert render.rendered == len(audio)
    assert np.all(audio[: int(4.0 * RATE)] > 0)


def test_every_note_of_the_editor_is_played():
    synth = FakeSynth()
    _play(LiveRender(_song(pitches=(60, 64, 67)), BPM), synth)
    synth.fs.notes.clear()

    _play(LiveRender(_song(pitches=(60, 64, 67)), BPM), synth)

    assert sorted(synth.fs.notes) == [60, 64, 67]


def test_the_song_is_played_at_the_level_of_a_render_without_clipping():
    target = audio_processors.RENDER_TARGET_RMS_DB
    for level in (0.01, LOUD):
        synth = FakeSynth()
        synth.fs = ToneFs(level)
        audio, _starts = _play(LiveRender(_song(), BPM), synth)

        heard = np.mean(np.square(audio[RATE : 8 * RATE], dtype=np.float64))
        assert 10 * np.log10(heard) == pytest.approx(target, abs=1.5)
        assert np.abs(audio).max() < 1.0


def test_a_stopped_playback_gives_no_song():
    render = LiveRender(_song(), BPM)

    audio, starts = _play(render, FakeSynth(), stop_callback=lambda: True)

    assert audio is None
    assert starts == []


def test_a_soundfont_that_cannot_load_is_reported():
    with pytest.raises(RuntimeError, match="SoundFont"):
        _play(LiveRender(_song(), BPM), FakeSynth(sfid=-1))


def _clip(tmp_path, seconds=1.0, start=0.5):
    path = tmp_path / "take.wav"
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * RATE)) / RATE)
    sf.write(str(path), np.stack([tone, tone], axis=1), RATE)
    return {"path": str(path), "start": start, "duration": seconds}


def test_audio_clips_play_without_notes_and_without_a_synth(tmp_path):
    render = LiveRender(None, BPM, [_clip(tmp_path)])

    audio, starts = _play(render, NoSynth())

    assert starts == [len(audio)]
    assert np.abs(audio[: int(0.5 * RATE)]).max() == 0.0
    assert np.abs(audio[int(0.6 * RATE) :]).max() > 0.1


def test_audio_clips_are_heard_together_with_the_notes(tmp_path):
    clip = _clip(tmp_path, seconds=1.0, start=20.0)
    render = LiveRender(_song(seconds=2.0), BPM, [clip])

    audio, _starts = _play(render, FakeSynth())

    assert len(audio) >= int(21.0 * RATE)
    assert np.abs(audio[int(20.2 * RATE) : int(20.8 * RATE)]).max() > 0.1


def test_a_muted_clip_is_not_heard(tmp_path):
    clip = dict(_clip(tmp_path), muted=True)

    audio, starts = _play(LiveRender(None, BPM, [clip]), NoSynth())

    assert audio is None
    assert starts == []


def test_the_rendered_song_is_given_in_order_and_in_small_pieces():
    fs = FakeFs()
    ramp = iter(range(10**7))
    fs.get_samples = lambda count: (
        np.array([next(ramp) for _ in range(count)], np.float32),
        np.zeros(count, np.float32),
    )
    events = [
        (0.0, "noteon", 0, 60, 90, 0),
        (3.0, "noteoff", 0, 60, 0, 0),
    ]
    pieces = []

    audio = audio_processors._played_events(
        fs,
        events,
        RATE,
        on_chunk=lambda at, left, right: pieces.append((at, left)),
    )

    block = int(RATE * audio_processors.RENDER_BLOCK_SECONDS)
    assert all(len(left) <= block for _at, left in pieces)
    assert [at for at, _left in pieces] == list(
        np.cumsum([0] + [len(left) for _at, left in pieces[:-1]])
    )
    assert np.array_equal(
        np.concatenate([left for _at, left in pieces]), audio[:, 0]
    )
    assert np.array_equal(audio[:, 0], np.arange(len(audio), dtype=np.float32))


class Loads:
    def __init__(self):
        self.loaded = []
        self.closed = []

    def __call__(self, fluid_dir, sample_rate, sf3_path):
        shared = types.SimpleNamespace(
            sfid=1,
            path=sf3_path,
            close=lambda: self.closed.append(sf3_path),
        )

        @contextlib.contextmanager
        def pass_synth():
            yield f"synth for {sf3_path}"

        shared.pass_synth = pass_synth
        self.loaded.append(sf3_path)
        return shared, {"kits": sf3_path}


@pytest.fixture
def loads(monkeypatch):
    counter = Loads()
    monkeypatch.setattr(live_render, "_loaded_synth", counter)
    return counter


def test_the_synth_loaded_at_startup_is_used_by_every_playback(loads):
    synth = LiveSynth()
    synth.preload("fluid", "song.sf3").result()

    for _ in range(3):
        with synth.using("fluid", "song.sf3") as (fs, sfid, kits):
            assert fs == "synth for song.sf3"
            assert sfid == 1
            assert kits == {"kits": "song.sf3"}

    assert loads.loaded == ["song.sf3"]


def test_a_playback_before_the_synth_is_loaded_loads_it(loads):
    synth = LiveSynth()

    with synth.using("fluid", "song.sf3") as (fs, _sfid, _kits):
        assert fs == "synth for song.sf3"

    assert loads.loaded == ["song.sf3"]


def test_another_soundfont_replaces_and_closes_the_loaded_synth(loads):
    synth = LiveSynth()
    synth.preload("fluid", "old.sf3").result()

    synth.preload("fluid", "new.sf3").result()

    assert loads.loaded == ["old.sf3", "new.sf3"]
    assert loads.closed == ["old.sf3"]


def test_a_synth_that_fails_to_load_is_reported_to_the_playback(monkeypatch):
    def broken(fluid_dir, sample_rate, sf3_path):
        raise OSError("the SoundFont is damaged")

    monkeypatch.setattr(live_render, "_loaded_synth", broken)
    synth = LiveSynth()

    with pytest.raises(OSError, match="damaged"):
        with synth.using("fluid", "song.sf3"):
            pass


def test_the_synth_loads_on_its_own_thread(monkeypatch):
    import threading

    threads = []

    def load(fluid_dir, sample_rate, sf3_path):
        threads.append(threading.current_thread())
        return Loads()(fluid_dir, sample_rate, sf3_path)

    monkeypatch.setattr(live_render, "_loaded_synth", load)

    LiveSynth().preload("fluid", "song.sf3").result()

    assert threads[0] is not threading.current_thread()
    assert threads[0].name == "live-synth"


def test_releasing_the_synth_closes_it(loads):
    synth = LiveSynth()
    synth.preload("fluid", "song.sf3").result()

    synth.release()

    assert loads.closed == ["song.sf3"]


class FakeRender:
    def __init__(self, audio=None, fails=False):
        self.audio = np.zeros((RATE, 2), np.float32) if audio is None else audio
        self.sample_rate = RATE
        self.fails = fails

    def run(
        self, synth, fluid_dir, sf3_path, stop_callback=None, on_start=None
    ):
        if self.fails:
            raise RuntimeError("the synth broke")
        on_start()
        return self.audio


def _thread(render, tmp_path):
    thread = LivePlaybackThread(
        render,
        "fluid",
        "song.sf3",
        str(tmp_path / "preview.wav"),
        synth=object(),
    )
    seen = {"started": [], "finished": [], "failed": []}
    thread.audio_started.connect(
        lambda audio, rate: seen["started"].append((audio, rate))
    )
    thread.audio_finished.connect(seen["finished"].append)
    thread.audio_failed.connect(seen["failed"].append)
    return thread, seen


def test_the_playback_thread_hands_over_the_song_and_then_saves_it(tmp_path):
    render = FakeRender()
    thread, seen = _thread(render, tmp_path)

    thread.execute()

    ((audio, rate),) = seen["started"]
    assert audio is render.audio
    assert rate == RATE
    assert seen["finished"] == [str(tmp_path / "preview.wav")]
    assert sf.info(str(tmp_path / "preview.wav")).frames == RATE


def test_a_stopped_playback_thread_saves_nothing(tmp_path):
    thread, seen = _thread(FakeRender(), tmp_path)
    thread.stop()

    thread.execute()

    assert seen["started"] == []
    assert seen["finished"] == []
    assert not (tmp_path / "preview.wav").exists()


def test_a_playback_that_fails_is_reported(tmp_path):
    thread, seen = _thread(FakeRender(fails=True), tmp_path)

    with pytest.raises(RuntimeError):
        thread.execute()

    assert seen["failed"] == ["the synth broke"]


def test_the_engine_plays_a_song_held_in_memory(monkeypatch):
    monkeypatch.setattr(
        "korshmer.core.audio_engine.sd.query_devices",
        lambda kind=None: {"default_samplerate": float(RATE)},
    )
    engine = AudioEngine()
    song = np.zeros((2 * RATE, 2), np.float32)

    assert engine.load_audio(song, RATE) is True

    assert engine.data is song
    assert engine.duration() == 2000
    assert engine.current_path is None


def test_the_engine_refuses_an_empty_song(monkeypatch):
    monkeypatch.setattr(
        "korshmer.core.audio_engine.sd.query_devices",
        lambda kind=None: {"default_samplerate": float(RATE)},
    )
    engine = AudioEngine()

    assert engine.load_audio(np.zeros((0, 2), np.float32), RATE) is False


def test_the_control_bar_shows_the_length_of_a_song_held_in_memory(
    qapp, monkeypatch
):
    from korshmer.core.control_bar import ControlBar

    monkeypatch.setattr(
        "korshmer.core.audio_engine.sd.query_devices",
        lambda kind=None: {"default_samplerate": float(RATE)},
    )
    bar = ControlBar()

    assert bar.load_audio(np.zeros((3 * RATE, 2), np.float32), RATE)

    assert bar.slider_seek.maximum() == 3000


class _Signal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)

    def emit(self, *args):
        for slot in self.slots:
            slot(*args)


class _Player:
    def __init__(self):
        self.data = None
        self.current_path = None
        self.calls = []

    def setPosition(self, value):
        self.calls.append(("position", value))

    def play(self):
        self.calls.append(("play",))


def _window(tmp_path, monkeypatch, clips=()):
    import korshmer.__main__ as app_main

    threads = []

    class _Thread:
        def __init__(self, render, fluid_dir, sf3_path, output_path):
            self.render = render
            self.output_path = output_path
            self.audio_started = _Signal()
            self.audio_finished = _Signal()
            self.audio_failed = _Signal()
            self.started = False
            threads.append(self)

        def isRunning(self):
            return self.started

        def start(self):
            self.started = True

    soundfont = tmp_path / "soundfont.sf3"
    soundfont.write_bytes(b"RIFF")
    events = []
    monkeypatch.setattr(app_main, "LivePlaybackThread", _Thread)
    monkeypatch.setattr(app_main, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(app_main, "SF3_PATH", str(soundfont))
    monkeypatch.setattr(
        app_main,
        "publish",
        lambda event, **kwargs: events.append((event, kwargs)),
    )
    player = _Player()

    def load_audio(audio, rate):
        player.data = audio
        return True

    window = types.SimpleNamespace(
        spin_bpm=types.SimpleNamespace(value=lambda: BPM),
        arranger=types.SimpleNamespace(
            get_audio_clips=lambda: list(clips),
            piano_roll=types.SimpleNamespace(playback_offset=0),
        ),
        control_bar=types.SimpleNamespace(player=player, load_audio=load_audio),
    )
    return app_main, window, threads, player, events


def test_pressing_play_starts_the_editor_song_as_soon_as_it_begins(
    tmp_path, monkeypatch
):
    app_main, window, threads, player, events = _window(tmp_path, monkeypatch)

    app_main.MainWindow.handle_editor_play_request(window, _song())

    (thread,) = threads
    assert thread.started
    assert [i.notes[0].pitch for i in thread.render.instruments] == [60]
    thread.render.audio = np.zeros((RATE, 2), np.float32)
    thread.audio_started.emit(thread.render.audio, RATE)
    assert player.data is thread.render.audio
    assert player.calls == [("position", 0), ("play",)]

    thread.audio_finished.emit(thread.output_path)
    assert player.current_path == thread.output_path
    assert (
        app_main.Event.AUDIO_LOAD_REQUESTED,
        {"path": thread.output_path, "analyze": True, "load_player": False},
    ) in events


def test_pressing_play_again_stops_the_earlier_playback(tmp_path, monkeypatch):
    app_main, window, threads, _player, _events = _window(tmp_path, monkeypatch)
    stopped = []
    app_main.MainWindow.handle_editor_play_request(window, _song())
    threads[0].stop = lambda: stopped.append("stop")
    threads[0].wait = lambda: stopped.append("wait")
    window.live_thread = threads[0]

    app_main.MainWindow.handle_editor_play_request(window, _song())

    assert stopped == ["stop", "wait"]
    assert window.live_thread is threads[1]


def test_without_a_soundfont_only_the_audio_clips_play(tmp_path, monkeypatch):
    clip = _clip(tmp_path)
    app_main, window, threads, _player, _events = _window(
        tmp_path, monkeypatch, clips=[clip]
    )
    monkeypatch.setattr(app_main, "SF3_PATH", str(tmp_path / "missing.sf3"))
    monkeypatch.setattr(app_main.QMessageBox, "warning", lambda *a, **k: None)

    app_main.MainWindow.handle_editor_play_request(window, _song())

    (thread,) = threads
    assert thread.render.instruments == []
    assert thread.render.clips == [clip]


def test_the_synth_is_loaded_soon_after_the_window_opens(tmp_path, monkeypatch):
    import korshmer.__main__ as app_main

    soundfont = tmp_path / "soundfont.sf3"
    soundfont.write_bytes(b"RIFF")
    preloads = []
    monkeypatch.setattr(app_main, "SF3_PATH", str(soundfont))
    monkeypatch.setattr(
        app_main,
        "LIVE_SYNTH",
        types.SimpleNamespace(preload=lambda *args: preloads.append(args)),
    )

    app_main.MainWindow._preload_live_synth(None)

    assert preloads == [(app_main.FLUID_DIR, str(soundfont))]


def test_the_app_loads_the_synth_once_its_window_is_shown(monkeypatch):
    import korshmer.__main__ as app_main

    timers = []
    shown = []

    class _Window:
        def restore_window_layout(self):
            pass

        def show(self):
            shown.append(self)

        def _preload_live_synth(self):
            pass

        def _set_up_gpu(self):
            pass

    class _App:
        def setFont(self, font):
            pass

        def exec(self):
            return 0

    monkeypatch.setattr(app_main, "install_crash_handler", lambda: None)
    monkeypatch.setattr(app_main, "register_exit_cleanup", lambda: None)
    monkeypatch.setattr(app_main, "load_plugins", lambda: None)
    monkeypatch.setattr(app_main, "apply_studio_style", lambda app: None)
    monkeypatch.setattr(
        app_main, "QApplication", types.SimpleNamespace(instance=lambda: _App())
    )
    monkeypatch.setattr(app_main, "MainWindow", _Window)
    monkeypatch.setattr(
        app_main,
        "QTimer",
        types.SimpleNamespace(
            singleShot=lambda delay, slot: timers.append((delay, slot))
        ),
    )

    with pytest.raises(SystemExit):
        app_main.main()

    ((window,),) = [shown]
    assert timers == [
        (app_main.LIVE_PRELOAD_DELAY_MS, window._preload_live_synth),
        (app_main.LIVE_PRELOAD_DELAY_MS, window._set_up_gpu),
    ]


def test_no_synth_is_loaded_without_a_soundfont(tmp_path, monkeypatch):
    import korshmer.__main__ as app_main

    preloads = []
    monkeypatch.setattr(app_main, "SF3_PATH", str(tmp_path / "missing.sf3"))
    monkeypatch.setattr(
        app_main,
        "LIVE_SYNTH",
        types.SimpleNamespace(preload=lambda *args: preloads.append(args)),
    )

    app_main.MainWindow._preload_live_synth(None)

    assert preloads == []


def _setting(synth, name):
    getint = synth._lib.fluid_settings_getint
    getint.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    value = ctypes.c_int()
    getint(synth.settings, name, ctypes.byref(value))
    return value.value


def test_the_synth_keeps_room_for_every_note_without_a_huge_voice_pool():
    try:
        from korshmer.core.fluidsynth import FluidSynth

        synth = FluidSynth(lib_dir=str(constants.FLUID_DIR))
    except Exception:
        pytest.skip("FluidSynth library unavailable")
    try:
        assert _setting(synth, b"synth.polyphony") == POLYPHONY
    finally:
        synth.close()
    assert POLYPHONY >= 8 * audio_processors.MAX_SIMULTANEOUS_NOTES
    assert POLYPHONY < 65535


def test_every_played_chunk_goes_through_the_studio_sound(monkeypatch):
    from korshmer import live_render

    chunks = []

    class Studio:
        def __init__(self, rate):
            pass

        def process(self, left, right):
            chunks.append(len(left))
            return left, right

    monkeypatch.setattr(live_render, "StudioSound", Studio)
    _play(LiveRender(_song(seconds=2.0), BPM), FakeSynth())
    assert chunks
