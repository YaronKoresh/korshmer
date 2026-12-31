import atexit
import logging
import math
import os
import queue
from collections import deque
from dataclasses import replace

import numpy as np
import pretty_midi
import soundfile as sf
from PySide6.QtCore import QEvent, QSemaphore, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from korshmer.audio.loader import usable_audio_path
from korshmer.audio_processing.clip_notes import notes_audio
from korshmer.audio_processing.effect_chain import (
    apply_effect_chain,
    validate_effect_chain_depth,
)
from korshmer.constants import DATA_DIR, GRID_RESOLUTIONS, HELP_TEXTS
from korshmer.exceptions import AudioFormatError, InvalidFileError
from korshmer.midi.performance_recorder import (
    PerformanceRecorder,
    open_input_port,
)
from korshmer.ui.styling import (
    HAIRLINE_STRONG,
    RECORD_INK,
    SURFACE_CONTROL,
    TEXT_FAINT,
)
from korshmer.ui.viewmodels.arranger_vm import ArrangerViewModel
from korshmer.ui.viewmodels.editor_vm import (
    TempoNormalizeError,
    clamp_pitch,
    compute_clip_waveform,
    probe_audio_duration,
)
from korshmer.ui.widgets.arranger.track_panel import TrackPanel
from korshmer.ui.widgets.material import MAT_ERROR, MAT_PRIMARY, MAT_TEXT
from korshmer.ui.widgets.material.adaptive import FlowLayout
from korshmer.ui.widgets.material.button import (
    MaterialButton,
    MaterialToggleButton,
)
from korshmer.ui.widgets.midi.piano_roll import InteractivePianoRoll
from korshmer.utils.audio_host import (
    active_output_latency,
    compensation_frames,
    open_duplex_stream,
    open_input_stream,
    sounddevice_module,
    stream_input_latency,
)
from korshmer.utils.filesystem import sanitize_path
from korshmer.utils.tempo import midi_file_tempo, validate_bpm

sd = sounddevice_module()
DEFAULT_GRID_LABEL = "1/16"
DEFAULT_TIME_SIGNATURE = "4/4"
TIME_SIGNATURES = {
    "2/4": 2,
    "3/4": 3,
    "4/4": 4,
    "5/4": 5,
    "6/8": 6,
    "7/8": 7,
    "12/8": 12,
}
TIME_SIGNATURE_HELP = (
    "Time signature of the grid. The upper number is how many tempo beats "
    "make one bar; in 6/8, 7/8 and 12/8 the tempo counts eighth notes."
)
FOLLOW_HELP = (
    "Keep the playhead in view while the song plays. Turn it off to stay "
    "where you are editing."
)
ZOOM_FIT_HELP = "Show the whole song"
RECORD_LABEL = "● REC"
RECORD_STOP_LABEL = "■ STOP"
WAVEFORM_DECODE_SLOTS = 2
ZOOM_STEP = 1.25
TOOLBAR_SPACING = 6
TWO_ROWS_HEIGHT = 80
TWO_ROWS_FROM_WIDTH = 900
TOOLBAR_SQUEEZES = (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)
EVEN_BPM_HELP = (
    "Even BPM: when a song changes tempo, move every note and audio clip "
    "onto one average tempo so the whole song sits on a single grid. "
    "Turn it off to keep the tempo changes of the song; the grid then "
    "follows them."
)
ALIGNED_CLIPS_DIR = "tempo_aligned"
CLIP_ALIGN_LABEL = "Align Clip to the Beat"
CLIP_NOISE_LABEL = "Remove Background Noise"
CLIP_QUALITY_LABEL = "Improve Level and Quality"
CLIP_SPLIT_STAGE = "Splitting into vocals and music"
CLIP_SPLIT_ON_CARD_STAGE = f"{CLIP_SPLIT_STAGE} on the graphics card"
CLIP_ALL_LABEL = "Fix Clip Automatically"
CLIP_TUNE_LABEL = "Tune the Voice"
CLIP_EARLIER_LABEL = "Move Clip One Beat Earlier"
CLIP_LATER_LABEL = "Move Clip One Beat Later"
CLIP_GLITCH_LABEL = "Make a Glitch Version"
CLIP_SCRATCH_LABEL = "Make a Scratch Version"
CLIP_REMIX_LABEL = "Make a Remix"
REMIX_NO_VOCAL = "no vocal was found to keep, so there is nothing to remix"
REMIX_TAKE = "remix"
REMIX_TUNE_STAGE = "Tuning the vocal to new chords"
REMIX_STRUCTURE_STAGE = "Planning the new structure"
REMIX_TUNE_NAME = "tuned to new chords"
REMIX_FIX_STEPS = ("noise", "tune", "quality")
REMIX_GRID_STAGE = "Placing the vocal and the music on the beat"
REMIX_BED_STAGE = "Keeping the music under the remix"
REMIX_SHORTEST_PIECE_S = 0.05
CLIP_MASHUP_LABEL = "Make a Mashup"
MAKE_MUSIC_LABEL = "Make Music"
MAKE_MUSIC_TIP = (
    "One click from a recording or songs to finished music: several songs, "
    "or clips and the notes in the editor, become a mashup; one clip alone "
    "becomes a remix with its voice fixed; then everything moves to the "
    "start, takes its best BPM and is mastered to a file"
)
MUSIC_KEY_STAGE = "Listening to the key so the notes can follow it"
MUSIC_NOTES_KEY = "the notes now follow the key of the audio"
MUSIC_NOTES_LENGTH = "the notes now last as long as the audio"
MUSIC_NO_CLIP = "record yourself or add a song first"
MUSIC_BUSY = "wait for the running clip work to finish first"
MUSIC_NOTES_ASIDE = (
    "no singing or speech was found to put over the notes, so the notes "
    "follow the key, tempo and length of the clip"
)
MUSIC_NO_BACKING = "no music could be made for this clip"
MUSIC_STOPPED = "stopped; the editor keeps what was made so far"
MUSIC_SONG_STAGE = "Writing a song around the recording"
MUSIC_SONG_WRITTEN = "a new song was written around the recording"
SHORT_RECORDING_S = 30.0
SONG_BARS = (48, 160)
SONG_EDGE_BARS = 16
SONG_TURN_BARS = 12
SONG_VOICE_BARS = 8
MUSIC_MASTERING = "the song is in the editor; now mastering it to a file"
MASHUP_LISTEN_STAGE = "Listening to the tempo and key of each song"
MASHUP_NOTES_STAGE = "Playing the notes of the editor as a song"
MASHUP_MATCH_STAGE = "Matching the songs and finding their bars"
MASHUP_MIX_STAGE = "Arranging and mixing the mashup"
MASHUP_NAME = "mashup"
MASHUP_SELECT_MORE = (
    "select two or more song clips, then right-click one of them"
)
MASHUP_FILE_MISSING = (
    "the song file was moved or deleted; add the clip again from its new place:"
)
MASHUP_PROBLEMS = {
    "tempo": "no two selected songs are close enough in tempo",
    "vocal": "no vocal was found in the selected songs",
    "music": "no backing music was found in the selected songs",
    "short": "the selected songs are too short to hear their beat",
}
CLIP_MOVE_TOLERANCE_S = 1e-3
CLIP_FOLLOW_LABEL = "Following the tempo"
TEMPO_FOLLOW_DELAY_MS = 600
CLIP_TEMPO_LABEL = "Finding the tempo"
QUIET_CLIP_WORK = frozenset({CLIP_TEMPO_LABEL, CLIP_FOLLOW_LABEL})
SAME_BPM = 0.01
STEMS_FOLDER = "Stems"
CLIP_BEST_TEMPO_LABEL = "Find the Best BPM"
BEST_TEMPO_STAGE = "Measuring the tempo of each clip"
BEST_TEMPO_NO_BEAT = "no steady beat was found in the clips"
BEST_TEMPO_SONG_MAP = (
    "the song changes tempo, so turn off Even BPM and clear the tempo "
    "changes first"
)
SNAP_HELP = (
    "Snaps note edits to the current grid. Hold Alt while dragging to bypass."
)


LEVEL_WINDOW_SECONDS = 0.05
PLACEHOLDER_MARGIN = 24


def _level_remix_vocal(vocal):
    vocal.balanced = True
    vocal.gain = 1.0


class LiveWaveformStrip(QWidget):
    MAX_BARS = 400

    def __init__(self, parent=None):
        super().__init__(parent)
        self.levels = deque(maxlen=self.MAX_BARS)
        self.setFixedSize(160, 30)
        self.setVisible(False)

    def push_level(self, level):
        self.levels.append(min(1.0, max(0.0, float(level))))
        self.update()

    def clear(self):
        self.levels.clear()
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(MAT_ERROR))
        h = self.height()
        visible = list(self.levels)[-self.width() // 2 :]
        x = self.width() - 2 * len(visible)
        for level in visible:
            bar = max(1, int(level * 4 * h))
            bar = min(bar, h)
            painter.drawRect(x, (h - bar) // 2, 1, bar)
            x += 2


class _StreamingWriter:
    def __init__(self, filename, rate, skip, on_level):
        self.filename = filename
        self.rate = rate
        self.skip = max(0, int(skip))
        self.on_level = on_level
        self.window = max(1, int(rate * LEVEL_WINDOW_SECONDS))
        self._file = None
        self._head = []
        self._head_len = 0
        self._decided = self.skip == 0
        self._sq = 0.0
        self._n = 0
        self.received = 0

    def drain(self, blocks):
        while True:
            try:
                block = blocks.get_nowait()
            except queue.Empty:
                return
            self._add(np.asarray(block))

    def _add(self, block):
        self.received += len(block)
        self._track_level(block)
        if self._decided:
            self._write(block)
            return
        self._head.append(block)
        self._head_len += len(block)
        if self._head_len > self.skip:
            data = np.concatenate(self._head, axis=0)[self.skip :]
            self._head = []
            self._decided = True
            self._write(data)

    def _write(self, data):
        if not len(data):
            return
        if self._file is None:
            self._file = sf.SoundFile(
                self.filename,
                "w",
                samplerate=self.rate,
                channels=1 if data.ndim == 1 else data.shape[1],
            )
        self._file.write(data)

    def _track_level(self, block):
        flat = block.astype("float64").ravel()
        pos = 0
        while pos < len(flat):
            take = min(self.window - self._n, len(flat) - pos)
            part = flat[pos : pos + take]
            self._sq += float(np.dot(part, part))
            self._n += take
            pos += take
            if self._n >= self.window:
                self.on_level(float(np.sqrt(self._sq / self._n)))
                self._sq = 0.0
                self._n = 0

    def finish(self):
        if not self._decided and self._head:
            self._decided = True
            self._write(np.concatenate(self._head, axis=0))
            self._head = []
        self.close()
        return self.received > 0 and os.path.exists(self.filename)

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


class AudioRecorderThread(QThread):
    recording_finished = Signal(str)
    recording_failed = Signal(str)
    level_ready = Signal(float)

    SAMPLE_RATE = 44100

    def __init__(
        self, filename, monitoring=False, monitor_effects=(), looper=None
    ):
        super().__init__()

        self.looper = looper
        self.filename = filename
        self.is_recording = True

        self.frames = []
        self._blocks = queue.SimpleQueue()
        self.compensation = 0
        self.monitoring = bool(monitoring)

        self.monitor_effects = list(
            validate_effect_chain_depth(list(monitor_effects))
        )

    def _open_stream(self):
        if self.monitoring:
            return open_duplex_stream(
                sd,
                samplerate=self.SAMPLE_RATE,
                channels=1,
                latency="low",
                callback=self._duplex_cb,
            )
        return open_input_stream(
            sd,
            samplerate=self.SAMPLE_RATE,
            channels=1,
            callback=self._cb,
        )

    def run(self):
        writer = None
        try:
            with self._open_stream() as stream:
                self.compensation = compensation_frames(
                    stream_input_latency(stream),
                    active_output_latency(),
                    self.SAMPLE_RATE,
                )
                writer = _StreamingWriter(
                    self.filename,
                    self.SAMPLE_RATE,
                    self.compensation,
                    self.level_ready.emit,
                )
                while self.is_recording:
                    writer.drain(self._blocks)
                    self.msleep(10)

            if writer is not None:
                writer.drain(self._blocks)
                if writer.finish():
                    self.recording_finished.emit(self.filename)
        except Exception as problem:
            logging.getLogger(__name__).exception("Recording failed")
            self.recording_failed.emit(str(problem) or type(problem).__name__)
        finally:
            if writer is not None:
                writer.close()

    def compensate(self, data):
        if 0 < self.compensation < len(data):
            return data[self.compensation :]
        return data

    def _cb(self, indata, _frames, _time, _status):
        if self.is_recording:
            self._blocks.put(indata.copy())
            if self.looper is not None:
                self.looper.feed_input(indata)

    def _duplex_cb(self, indata, outdata, _frames, _time, _status):
        if self.is_recording:
            self._blocks.put(indata.copy())
            if self.looper is not None:
                self.looper.feed_input(indata)
        try:
            wet = apply_effect_chain(indata.copy(), self.monitor_effects)
            wet = np.asarray(wet, dtype=outdata.dtype)
            if wet.shape != outdata.shape:
                wet = np.broadcast_to(wet, outdata.shape)
            outdata[:] = wet
        except Exception:
            outdata.fill(0)

    def stop(self):
        self.is_recording = False


_UNFINISHED_THREADS: set["BackgroundThread"] = set()


def wait_for_unfinished_threads():
    for worker in list(_UNFINISHED_THREADS):
        try:
            worker.stop_soon()
            worker.wait()
        except RuntimeError:
            continue
    _UNFINISHED_THREADS.clear()


atexit.register(wait_for_unfinished_threads)


class BackgroundThread(QThread):
    def __init__(self):
        super().__init__()
        self.finished.connect(self._forget)

    def start(self):
        _UNFINISHED_THREADS.add(self)
        super().start()

    def stop_soon(self):
        self.requestInterruption()

    def _forget(self):
        _UNFINISHED_THREADS.discard(self)


class ClipWaveformWorker(BackgroundThread):
    waveform_ready = Signal(int, object, float)
    decode_slots = QSemaphore(WAVEFORM_DECODE_SLOTS)

    def __init__(self, clip_id, path, points=512):
        super().__init__()
        self.clip_id = clip_id
        self.path = path
        self.points = points
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def stop_soon(self):
        self.cancel()

    def run(self):
        self.decode_slots.acquire()
        try:
            if self.cancelled:
                return
            waveform, duration = compute_clip_waveform(self.path, self.points)
        finally:
            self.decode_slots.release()
        if not self.cancelled:
            self.waveform_ready.emit(self.clip_id, waveform, duration)


def split_stage(text):
    from korshmer.audio_processing.mdx_vocals import VOCALS_ON_CARD_TEXT

    return (
        CLIP_SPLIT_ON_CARD_STAGE
        if text == VOCALS_ON_CARD_TEXT
        else CLIP_SPLIT_STAGE
    )


class ClipEditWorker(BackgroundThread):
    edit_ready = Signal(int, str, object)
    edit_failed = Signal(int, str, str)
    edit_cancelled = Signal(int, str)
    edit_progress = Signal(int, str, str, int)

    def __init__(self, clip_id, label, job):
        super().__init__()
        self.clip_id = clip_id
        self.label = label
        self.job = job

    def _report(self, stage, done, total):
        percent = int(100 * done / total) if total else 0
        self.edit_progress.emit(self.clip_id, self.label, stage, percent)

    def run(self):
        from korshmer.audio_processing.clip_polish import ClipFixCancelled

        try:
            result = self.job(self._report, self.isInterruptionRequested)
        except ClipFixCancelled:
            self.edit_cancelled.emit(self.clip_id, self.label)
            return
        except Exception as problem:
            logging.getLogger(__name__).exception(
                f"{self.label} failed for clip {self.clip_id}"
            )
            self.edit_failed.emit(self.clip_id, self.label, str(problem))
            return
        self.edit_ready.emit(self.clip_id, self.label, result)


def _put_in_split(result, wanted, path):
    if "split" not in result:
        return
    result["split"] = [
        (kind, path, {**fixed, "path": path})
        if kind == wanted
        else (kind, old, fixed)
        for kind, old, fixed in result["split"]
    ]


def _voiced_edges(vocal, audio):
    from korshmer.audio_processing import remix_structure as structure

    spans = structure.placed_spans(
        structure.file_spans(vocal),
        audio.start,
        audio.offset,
        audio.duration if audio.duration is not None else float("inf"),
    )
    return (spans[0][0], spans[-1][1]) if spans else None


def _remix_harmony(backing, vocal, audio, choice, seed=None):
    from korshmer.midi_generation import remix_harmony
    from korshmer.midi_generation.sung_lead import sung_notes

    if backing is None:
        return None
    try:
        end = (
            audio.offset + audio.duration
            if audio.duration is not None
            else float("inf")
        )
        lead = remix_harmony.placed_lead(
            sung_notes(vocal), audio.start - audio.offset, audio.offset, end
        )
        existing = backing["existing"] or pretty_midi.PrettyMIDI(
            initial_tempo=backing["bpm"]
        )
        existing = remix_harmony.with_placed_lead(existing, lead)
        return remix_harmony.plan_harmony(
            existing,
            choice,
            backing["bpm"],
            backing["tracks"],
            backing["grid_offset"],
            seed,
            _voiced_edges(vocal, audio),
        )
    except Exception as e:
        logging.warning(f"Could not plan the remix harmony: {e}")
        return None


class ArrangerTimeline(QWidget):
    recording_saved = Signal(str)
    editor_play_request = Signal(object)
    tempo_changed = Signal(float)
    midi_exported = Signal(str)
    export_mix_requested = Signal()
    export_clip_requested = Signal()
    tracks_changed = Signal()
    clip_edit_status = Signal(str)
    remix_ready = Signal(int, object, object)
    music_ready = Signal()
    music_from_records = False
    finished_clip_id = None
    _tempo_leader = None
    time_signature_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.vm = ArrangerViewModel()
        self._waveform_workers = []
        self._pending_waveform_ids = set()
        self._unreadable_waveforms = set()
        self._clip_edit_workers = []
        self._followed = {}
        self._clip_edit_files = set()
        self._version_takes = {}
        self._music = None
        self._music_jobs = 0
        self.notes_audio = notes_audio
        self._saved_clip_files = set()
        layout = QVBoxLayout(self)

        self.piano_roll = InteractivePianoRoll()
        self.model = self.piano_roll.model
        self.track_panel = TrackPanel(self.model)
        self.piano_roll.viewport_changed.connect(self._start_visible_waveforms)
        self.piano_roll.tempo_followed.connect(self._on_tempo_followed)
        self._tempo_follow_timer = QTimer(self)
        self._tempo_follow_timer.setSingleShot(True)
        self._tempo_follow_timer.setInterval(TEMPO_FOLLOW_DELAY_MS)
        self._tempo_follow_timer.timeout.connect(self.stretch_clips_to_tempo)

        self._build_transport_toolbar(layout)
        self._build_edit_toolbar(layout)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.track_panel)
        self.splitter.addWidget(self.piano_roll)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([340, 820])

        self.lbl_placeholder = QLabel(
            "Drop MIDI or Audio Here, or pick it from My music",
            self.piano_roll,
        )
        self.lbl_placeholder.setWordWrap(True)
        self.lbl_placeholder.setAlignment(Qt.AlignCenter)
        self.lbl_placeholder.setStyleSheet(
            f"font-size: 18px; color: {TEXT_FAINT}; background: transparent;"
        )
        self.lbl_placeholder.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.piano_roll.installEventFilter(self)
        self._place_placeholder()

        self.piano_roll.notes_changed.connect(self.check_placeholder)
        self.piano_roll.notes_changed.connect(self.track_panel.update_status)
        self.piano_roll.model_changed.connect(self._on_model_changed)
        self.piano_roll.audio_dropped.connect(
            lambda paths: self._on_audio_dropped(*paths)
        )
        self.piano_roll.clips_changed.connect(self._queue_missing_waveforms)
        self.track_panel.tracks_changed.connect(self._on_tracks_edited)
        mix_changed = getattr(self.track_panel, "mix_changed", None)
        if mix_changed is not None:
            mix_changed.connect(self._update_history_buttons)
        self.track_panel.active_track_changed.connect(
            self._on_active_track_changed
        )
        self.track_panel.select_track_notes_requested.connect(
            self.piano_roll.select_track_notes
        )

        self._build_clip_edit_bar(layout)
        layout.addWidget(self.splitter, 1)
        self._update_history_buttons()

    def _build_clip_edit_bar(self, layout):
        self.clip_edit_bar = QWidget()
        row = QHBoxLayout(self.clip_edit_bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(TOOLBAR_SPACING)
        self.clip_edit_label = QLabel("")
        self.clip_edit_progress = QProgressBar()
        self.clip_edit_progress.setRange(0, 100)
        self.clip_edit_progress.setAccessibleName("Clip fix progress")
        self.btn_cancel_clip_edit = QPushButton("Cancel")
        self.btn_cancel_clip_edit.setToolTip(
            "Stop the clip fix that is running and leave the clip as it was"
        )
        self.btn_cancel_clip_edit.setAccessibleName("Cancel clip fix")
        self.btn_cancel_clip_edit.clicked.connect(self.cancel_clip_edits)
        row.addWidget(self.clip_edit_label)
        row.addWidget(self.clip_edit_progress, 1)
        row.addWidget(self.btn_cancel_clip_edit)
        self.clip_edit_bar.setVisible(False)
        layout.addWidget(self.clip_edit_bar)

    def _build_transport_toolbar(self, layout):
        toolbar = FlowLayout(spacing=TOOLBAR_SPACING)
        self._toolbar = toolbar

        self.btn_rec = QPushButton(RECORD_LABEL)
        self.btn_rec.setCheckable(True)
        self.btn_rec.setCursor(Qt.PointingHandCursor)
        self.btn_rec.setFixedHeight(30)
        self.btn_rec.setFixedWidth(80)
        self.btn_rec.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {SURFACE_CONTROL};
                color: {RECORD_INK};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 15px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: rgba(240, 84, 92, 0.18);
                border-color: {MAT_ERROR};
            }}
            QPushButton:checked {{
                background-color: {MAT_ERROR};
                border-color: {MAT_ERROR};
                color: white;
            }}
        """
        )
        self.btn_rec.clicked.connect(self.toggle_recording)
        self.recorder = None

        self.btn_perf = MaterialToggleButton("● Perform", MAT_ERROR)
        self.btn_perf.setFixedSize(92, 30)
        self.btn_perf.setToolTip(
            "Record the notes and controller moves of a connected MIDI "
            "device as a new editor track"
        )
        self.btn_perf.clicked.connect(self.toggle_performance_recording)
        self.performance = PerformanceRecorder()

        self.looper = None
        self.btn_loop = MaterialToggleButton("Loop", MAT_PRIMARY)
        self.btn_loop.setFixedSize(60, 30)
        self.btn_loop.setToolTip(
            "Send the recording into the looper: bars of the master BPM, "
            "endless overdub layers"
        )
        self.btn_layer = MaterialButton("+ Layer", "tonal")
        self.btn_layer.setToolTip("Record another layer at the next loop start")
        self.btn_layer.clicked.connect(self.add_loop_layer)
        self.btn_layer_undo = MaterialButton("Undo layer", "tonal")
        self.btn_layer_undo.clicked.connect(self.undo_loop_layer)
        self.btn_loop_clear = MaterialButton("Clear loop", "error")
        self.btn_loop_clear.clicked.connect(self.clear_loop_layers)
        self.btn_loop.toggled.connect(self._show_loop_controls)
        self._show_loop_controls(self.btn_loop.isChecked())
        self._perf_port = None

        self.btn_clear = MaterialButton("✕︎ Clear", "error")
        self.btn_clear.clicked.connect(self.clear_editor)
        self.btn_merge = MaterialButton("✚︎ Import/Merge MIDI", "tonal")
        self.btn_merge.setToolTip(
            "Open a MIDI file, or add its tracks to the ones in the editor"
        )
        self.btn_merge.clicked.connect(self.import_merge_midi)
        self.btn_sync_play = MaterialButton("▶︎ Play Editor", "primary")
        self.btn_sync_play.clicked.connect(self.sync_and_play)
        self.btn_follow = MaterialToggleButton("Follow", MAT_PRIMARY)
        self.btn_follow.setFixedSize(64, 30)
        self.btn_follow.setToolTip(FOLLOW_HELP)
        self.btn_follow.setChecked(True)
        self.btn_follow.toggled.connect(self.piano_roll.set_follow_playhead)
        self.btn_export_midi = MaterialButton("⬇︎ Export MIDI", "tonal")
        self.btn_export_midi.clicked.connect(self.export_midi)
        self.btn_export_mix = MaterialButton("♫ Export Mix", "success")
        self.btn_export_mix.setToolTip(
            "Render the editor MIDI together with the audio clips"
        )
        self.btn_export_mix.clicked.connect(self.export_mix_requested.emit)
        self.btn_export_clip = MaterialButton("🎬 Export Clip", "success")
        self.btn_export_clip.setToolTip(
            "Export a video clip with the notes, waveform, instruments and "
            "technical specs, over the mastered MIDI audio"
        )
        self.btn_export_clip.clicked.connect(self.export_clip_requested.emit)

        self.btn_monitor = MaterialToggleButton("Monitor", MAT_PRIMARY)
        self.btn_monitor.setFixedSize(76, 30)
        self.btn_monitor.setToolTip(
            "Hear the input live while recording. Use headphones to avoid "
            "feedback. The saved recording stays dry."
        )

        self.btn_make_music = MaterialButton(MAKE_MUSIC_LABEL, "primary")
        self.btn_make_music.setToolTip(MAKE_MUSIC_TIP)
        self.btn_make_music.setAccessibleName(MAKE_MUSIC_LABEL)
        self.btn_make_music.clicked.connect(lambda: self.make_music())

        toolbar.addWidget(self.btn_rec)
        toolbar.addWidget(self.btn_make_music)
        toolbar.addWidget(self.btn_monitor)
        toolbar.addWidget(self.btn_perf)
        toolbar.addWidget(self.btn_loop)
        toolbar.addWidget(self.btn_layer)
        toolbar.addWidget(self.btn_layer_undo)
        toolbar.addWidget(self.btn_loop_clear)
        self.live_waveform = LiveWaveformStrip()
        for button in (
            self.btn_layer,
            self.btn_layer_undo,
            self.btn_loop_clear,
        ):
            button.setMinimumWidth(button.sizeHint().width())
        self._toolbar_names = (
            (self.btn_sync_play, self.btn_sync_play.text(), "▶︎ Play"),
            (self.btn_merge, self.btn_merge.text(), "✚︎ MIDI"),
            (self.btn_export_midi, self.btn_export_midi.text(), "⬇︎ MIDI"),
            (self.btn_export_mix, self.btn_export_mix.text(), "♫ Mix"),
            (self.btn_export_clip, self.btn_export_clip.text(), "🎬 Clip"),
            (self.btn_clear, self.btn_clear.text(), "✕︎"),
        )
        self._toolbar_widths = {}
        for button, name, _short in self._toolbar_names:
            button.setAccessibleName(name.split(maxsplit=1)[1])
        self.btn_clear.setToolTip("Clear the editor")
        self.btn_sync_play.setToolTip("Play the notes of the editor")
        self.btn_export_midi.setToolTip("Save the notes as a MIDI file")
        self._name_toolbar(0)
        for button in (
            self.btn_sync_play,
            self.btn_follow,
            self.btn_merge,
            self.btn_clear,
            self.btn_export_midi,
            self.btn_export_mix,
            self.btn_export_clip,
        ):
            toolbar.addWidget(button)
        layout.addLayout(toolbar)

    def _build_edit_toolbar(self, _layout):
        toolbar = self._toolbar

        self.btn_undo = MaterialButton("↶ Undo", "default")
        self.btn_undo.setToolTip("Undo (Ctrl+Z)")
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo = MaterialButton("↷ Redo", "default")
        self.btn_redo.setToolTip("Redo (Ctrl+Y)")
        self.btn_redo.clicked.connect(self.redo)
        for button in (self.btn_undo, self.btn_redo):
            button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
            button.setMinimumWidth(button.sizeHint().width())

        self.btn_snap = MaterialToggleButton("Snap", MAT_PRIMARY)
        self.btn_snap.setFixedSize(60, 30)
        self.btn_snap.setToolTip(SNAP_HELP)
        self.btn_snap.setChecked(True)
        self.btn_snap.toggled.connect(self.set_snap)

        self.btn_even_bpm = MaterialToggleButton("Even BPM", MAT_PRIMARY)
        self.btn_even_bpm.setFixedSize(90, 30)
        self.btn_even_bpm.setToolTip(EVEN_BPM_HELP)
        self.btn_even_bpm.setChecked(True)
        self.btn_even_bpm.toggled.connect(self.set_even_bpm)
        self._tempo_problem = None
        self.piano_roll.clips_changed.connect(self._retry_even_bpm)

        lbl_grid = QLabel("Grid")
        lbl_grid.setStyleSheet(f"color: {MAT_TEXT};")
        lbl_grid.setFixedHeight(30)
        self.combo_grid = QComboBox()
        self.combo_grid.addItems(list(GRID_RESOLUTIONS.keys()))
        self.combo_grid.setCurrentText(DEFAULT_GRID_LABEL)
        self.combo_grid.setToolTip(HELP_TEXTS.get("grid", "Grid resolution"))
        self.combo_grid.currentTextChanged.connect(self.set_grid)
        self.piano_roll.set_grid_divisions(GRID_RESOLUTIONS[DEFAULT_GRID_LABEL])

        self.btn_zoom_out = MaterialButton("−", "default")
        self.btn_zoom_out.setToolTip("Zoom out (Ctrl+Wheel)")
        self.btn_zoom_out.setFixedWidth(36)
        self.btn_zoom_out.clicked.connect(
            lambda: self.piano_roll.zoom(1.0 / ZOOM_STEP, 1.0)
        )
        self.btn_zoom_in = MaterialButton("+", "default")
        self.btn_zoom_in.setToolTip("Zoom in (Ctrl+Wheel)")
        self.btn_zoom_in.setFixedWidth(36)
        self.btn_zoom_in.clicked.connect(
            lambda: self.piano_roll.zoom(ZOOM_STEP, 1.0)
        )
        self.btn_zoom_fit = MaterialButton("Fit", "default")
        self.btn_zoom_fit.setToolTip(ZOOM_FIT_HELP)
        self.btn_zoom_fit.setAccessibleName(ZOOM_FIT_HELP)
        self.btn_zoom_fit.setFixedWidth(
            max(
                40,
                self.btn_zoom_fit.fontMetrics().horizontalAdvance(
                    self.btn_zoom_fit.text()
                )
                + 12,
            )
        )
        self.btn_zoom_fit.clicked.connect(self.piano_roll.zoom_to_fit)

        self.combo_time_signature = QComboBox()
        self.combo_time_signature.addItems(list(TIME_SIGNATURES))
        self.combo_time_signature.setCurrentText(DEFAULT_TIME_SIGNATURE)
        self.combo_time_signature.setToolTip(TIME_SIGNATURE_HELP)
        self.combo_time_signature.setAccessibleName("Time signature")
        self.combo_time_signature.currentTextChanged.connect(
            self.set_time_signature
        )

        toolbar.addWidget(self.btn_undo)
        toolbar.addWidget(self.btn_redo)
        toolbar.addWidget(self.btn_snap)
        toolbar.addWidget(self.btn_even_bpm)
        toolbar.addWidget(lbl_grid)
        toolbar.addWidget(self.combo_grid)
        toolbar.addWidget(self.combo_time_signature)
        toolbar.addWidget(self.btn_zoom_out)
        toolbar.addWidget(self.btn_zoom_in)
        toolbar.addWidget(self.btn_zoom_fit)
        toolbar.addWidget(self.live_waveform)

    def eventFilter(self, obj, event):
        if obj is self.piano_roll and event.type() == QEvent.Resize:
            self._place_placeholder()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_toolbar()
        self._place_placeholder()

    def _name_toolbar(self, shorter):
        for button, name, short_name in self._toolbar_names:
            names = (name, short_name, short_name.split(maxsplit=1)[0])
            button.setText(names[shorter])
            button.setMinimumWidth(0)
            button.setMinimumWidth(button.sizeHint().width())

    def _toolbar_fits(self):
        width = self._toolbar.geometry().width()
        return self._toolbar.heightForWidth(width) <= TWO_ROWS_HEIGHT

    def _fit_toolbar(self):
        for widget, (least, most) in self._toolbar_widths.items():
            widget.setMinimumWidth(least)
            widget.setMaximumWidth(most)
        self._toolbar_widths = {}
        self.layout().activate()
        for shorter in range(3):
            self._name_toolbar(shorter)
            if self._toolbar_fits():
                return
        if self._toolbar.geometry().width() < TWO_ROWS_FROM_WIDTH:
            self._name_toolbar(1)
            return
        self._squeeze_toolbar()

    def _squeeze_toolbar(self):
        items = map(self._toolbar.itemAt, range(self._toolbar.count()))
        widths = {
            item.widget(): item.sizeHint().width()
            for item in items
            if not item.isEmpty()
        }
        self._toolbar_widths = {
            widget: (widget.minimumWidth(), widget.maximumWidth())
            for widget in widths
        }
        for share in TOOLBAR_SQUEEZES:
            for widget, width in widths.items():
                widget.setFixedWidth(int(width * share))
            if self._toolbar_fits():
                return

    def _place_placeholder(self):
        label = getattr(self, "lbl_placeholder", None)
        if label is None:
            return
        area = self.piano_roll.rect()
        width = max(120, area.width() - 2 * PLACEHOLDER_MARGIN)
        label.setFixedWidth(width)
        label.setFixedHeight(label.heightForWidth(width))
        label.move(
            area.center().x() - label.width() // 2,
            area.center().y() - label.height() // 2,
        )

    def check_placeholder(self):
        self.lbl_placeholder.setVisible(not self.piano_roll.has_content())

    def _update_history_buttons(self):
        self.btn_undo.setEnabled(self.model.can_undo())
        self.btn_redo.setEnabled(self.model.can_redo())

    def _on_model_changed(self):
        if self.track_panel.refresh():
            self.tracks_changed.emit()
        self._update_history_buttons()
        self.check_placeholder()
        self._drop_unused_clip_files()

    def _on_tracks_edited(self):
        self.piano_roll.sync_with_model()
        self._update_history_buttons()
        self.check_placeholder()
        self.tracks_changed.emit()

    def _on_active_track_changed(self, track_id):
        self.piano_roll.current_track_id = track_id

    def _on_audio_dropped(self, *paths):
        self.add_audio_clips(paths)

    def add_audio_clips(self, paths):
        added, problems = [], []
        for path in paths:
            try:
                clip = self.add_audio_clip(
                    path, find_tempo=True, snapshot=not added
                )
            except (AudioFormatError, InvalidFileError, OSError) as problem:
                problems.append(str(problem))
                continue
            added.append(clip)
        if problems:
            QMessageBox.warning(self, "Audio Clip", "\n".join(problems))
        return added

    def set_song_folder(self, folder):
        from korshmer.project_management.song_folder import set_open_song_folder

        self.vm.song_folder = str(folder) if folder else None
        set_open_song_folder(folder)

    def repoint_clips(self, old_folder, new_folder):
        old_root = os.path.abspath(str(old_folder))
        for clip in self.model.clips:
            paths = [clip.path] + ([clip.source[0]] if clip.source else [])
            moved = []
            for path in paths:
                inside = os.path.abspath(path).startswith(old_root + os.sep)
                moved.append(
                    os.path.join(
                        str(new_folder), os.path.relpath(path, old_root)
                    )
                    if inside
                    else path
                )
            clip.path = moved[0]
            if clip.source:
                clip.source = (moved[1], *clip.source[1:])
            if clip.tempo_base:
                base = clip.tempo_base[0]
                if os.path.abspath(base).startswith(old_root + os.sep):
                    base = os.path.join(
                        str(new_folder), os.path.relpath(base, old_root)
                    )
                clip.tempo_base = (base, clip.tempo_base[1])

    def keep_clips_in(self, song_folder):
        from korshmer.project_management.song_folder import kept_in_song

        self.piano_roll.sync_model_from_scene()
        self.set_song_folder(song_folder)
        moved = 0
        for clip in self.model.clips:
            kept = kept_in_song(clip.path, song_folder)
            moved += kept != clip.path
            clip.path = kept
            if clip.tempo_base is not None:
                clip.tempo_base = (
                    kept_in_song(clip.tempo_base[0], song_folder),
                    clip.tempo_base[1],
                )
            if clip.source is not None:
                clip.source = (
                    kept_in_song(clip.source[0], song_folder),
                    *clip.source[1:],
                )
        return moved

    def missing_clip_names(self):
        return [
            clip.name
            for clip in self.model.clips
            if not os.path.isfile(clip.path)
        ]

    def clear_editor(self):
        self.cancel_waveforms()
        self.model.snapshot()
        self.model.clear()
        self.set_time_signature(DEFAULT_TIME_SIGNATURE)
        self.piano_roll.load_model()
        self.piano_roll.focus_notes()
        self._on_model_changed()

    def import_merge_midi(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import MIDI", "", "MIDI Files (*.mid *.midi)"
        )
        if path:
            try:
                self.load_midi_file(path, replace=False)
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Import failed: {e}")

    def load_midi_file(
        self,
        path,
        replace=True,
        tempo=None,
        file_tempo=True,
        merge_instruments=False,
    ):
        sanitize_path(path)
        declared = midi_file_tempo(path) if file_tempo else None
        if declared:
            tempo = declared
        evened = self.model.normalized is not None and not replace
        if tempo and float(tempo) > 0 and not evened:
            self.piano_roll.set_tempo(validate_bpm(tempo))
            self.tempo_changed.emit(float(self.piano_roll.tempo))
        base_tempo = float(self.piano_roll.tempo)
        pm = pretty_midi.PrettyMIDI(str(path), initial_tempo=base_tempo)
        return self.load_midi_object(
            pm, replace=replace, merge_instruments=merge_instruments
        )

    def load_midi_object(
        self, pm, replace=True, name_prefix=None, merge_instruments=False
    ):
        self.piano_roll.sync_model_from_scene()
        was_empty = not self.model.notes
        self.model.snapshot()
        created = self.model.load_midi(
            pm,
            replace=replace,
            name_prefix=name_prefix,
            merge_instruments=merge_instruments,
        )
        if created and (
            replace or self.piano_roll.current_track_id not in self.model.tracks
        ):
            self.piano_roll.current_track_id = created[0].id
            self.track_panel.active_track_id = created[0].id
        if replace:
            self.piano_roll.detect_grid_offset(pm)
        self.piano_roll.load_model()
        if replace or was_empty:
            self.piano_roll.focus_notes()
        self._on_model_changed()
        self._tempo_problem = None
        self.apply_even_bpm()
        return created

    def _aligned_clip(self, clip, tempo_map, bpm):
        from korshmer.audio_processing.tempo_align import align_clip_to_tempo

        folder = os.path.dirname(os.path.abspath(clip.path))
        if os.path.basename(folder) != STEMS_FOLDER:
            folder = os.path.join(str(DATA_DIR), ALIGNED_CLIPS_DIR)
        origin = getattr(clip, "origin", clip.start)
        return align_clip_to_tempo(
            clip.path, max(0.0, origin), tempo_map, bpm, folder
        )

    def aligned_song_audio(self, path):
        state = self.model.normalized
        if state is None:
            return path
        from korshmer.audio_processing.tempo_align import align_clip_to_tempo

        aligned, _duration = align_clip_to_tempo(
            path,
            0.0,
            state["map"],
            state["bpm"],
            os.path.join(str(DATA_DIR), ALIGNED_CLIPS_DIR),
        )
        return aligned

    def _after_tempo_switch(self):
        self.piano_roll.tempo = self.model.tempo
        self.piano_roll.load_model()
        for clip in self.model.clips:
            if not clip.waveform:
                self._queue_waveform(clip)
        self._start_visible_waveforms()
        self.tempo_changed.emit(float(self.model.tempo))
        self._on_model_changed()

    def _report_tempo_problem(self, text):
        if text == self._tempo_problem:
            return
        self._tempo_problem = text
        logging.getLogger(__name__).error(text)
        QMessageBox.warning(self, "Even BPM", text)

    def apply_even_bpm(self):
        if not self.btn_even_bpm.isChecked() or self.model.tempo_map is None:
            return False
        self.piano_roll.sync_model_from_scene()
        try:
            self.model.normalize_tempo(self._aligned_clip)
        except TempoNormalizeError as problem:
            self._report_tempo_problem(str(problem))
            return False
        except Exception as problem:
            self._report_tempo_problem(
                f"Even BPM was not applied: {problem}. Turn off Even BPM "
                "to keep the tempo changes of the song."
            )
            return False
        self._tempo_problem = None
        self._after_tempo_switch()
        return True

    def align_clip_to_song(self, clip):
        if clip is None or self.model.normalized is None:
            return False
        try:
            if not self.model.normalize_clip(clip, self._aligned_clip):
                return False
        except TempoNormalizeError as problem:
            self._report_tempo_problem(str(problem))
            return False
        except Exception as problem:
            self._report_tempo_problem(
                f"The clip '{clip.name}' was not moved onto the even "
                f"tempo: {problem}. Turn off Even BPM or remove that clip."
            )
            return False
        self.piano_roll.sync_with_model()
        self._queue_waveform(clip)
        self._start_visible_waveforms()
        self._on_model_changed()
        return True

    def _retry_even_bpm(self):
        if self._tempo_problem is not None:
            self.apply_even_bpm()

    def set_even_bpm(self, enabled):
        if enabled:
            return self.apply_even_bpm()
        self._tempo_problem = None
        self.piano_roll.sync_model_from_scene()
        if not self.model.restore_tempo():
            return False
        self._after_tempo_switch()
        return True

    def to_editor_time(self, seconds):
        return self.model.to_editor_time(seconds)

    def get_midi_from_editor(self):
        self.piano_roll.sync_model_from_scene()
        return self.model.to_pretty_midi(
            tempo=self.piano_roll.tempo, respect_mute_solo=True
        )

    def sync_and_play(self):
        pm = self.get_midi_from_editor()
        self.piano_roll.is_monitoring = True
        self.editor_play_request.emit(pm)

    def export_midi(self):
        pm = self.get_midi_from_editor()
        if not any(inst.notes for inst in pm.instruments):
            QMessageBox.information(self, "Export MIDI", "Editor is empty.")
            return None
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export MIDI",
            self.vm.export_midi_filename(),
            "MIDI Files (*.mid)",
        )
        if not path:
            return None
        path = self.vm.ensure_midi_suffix(path)
        try:
            sanitize_path(path)
            os.makedirs(os.path.dirname(path) or str(DATA_DIR), exist_ok=True)
            pm.write(path)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Export failed: {e}")
            return None
        self.midi_exported.emit(path)
        return path

    def add_audio_clip(
        self,
        path,
        start_sec=0.0,
        name=None,
        kind="audio",
        gain=1.0,
        find_tempo=False,
        snapshot=True,
    ):
        sanitize_path(path)
        path = usable_audio_path(path)
        self.piano_roll.sync_model_from_scene()
        if snapshot:
            self.model.snapshot()
        clip = self.model.add_clip(
            path,
            start=start_sec,
            name=name,
            kind=kind,
            gain=gain,
            balanced=True,
        )
        self.piano_roll.add_clip(clip)
        self._queue_waveform(clip)
        self._start_visible_waveforms()
        self._on_model_changed()
        if find_tempo:
            if self._plays_alone(clip):
                self._tempo_leader = clip.id
            self.find_clip_tempo(clip.id)
        return clip

    def _follows_one_tempo(self):
        return self.model.tempo_map is None and self.model.normalized is None

    def find_clip_tempo(self, clip_id):
        from korshmer.audio_processing import clip_polish

        clip = self.model.clip_by_id(clip_id)
        if clip is None or not self._follows_one_tempo():
            return None
        path = clip.path

        def job(report, cancelled):
            if cancelled():
                raise clip_polish.ClipFixCancelled(CLIP_TEMPO_LABEL)
            report(CLIP_TEMPO_LABEL, 0, 1)
            return {
                "tempo_found": clip_polish.clip_file_tempo(path),
                "tempo_path": path,
                "made": [],
            }

        return self._start_clip_edit(clip_id, CLIP_TEMPO_LABEL, ("tempo",), job)

    def _plays_alone(self, clip):
        return not self.model.notes and all(
            other.id == clip.id for other in self.model.clips
        )

    def _apply_found_tempo(self, clip, result):
        bpm = result["tempo_found"]
        path = result["tempo_path"]
        self._refresh_clip_edit_bar()
        if (
            bpm is None
            or clip.source is not None
            or not self._follows_one_tempo()
            or (clip.tempo_base is not None and clip.tempo_base[0] != path)
        ):
            return
        bpm = validate_bpm(bpm)
        clip.tempo_base = (path, bpm)
        song_bpm = float(self.model.tempo)
        if abs(bpm - song_bpm) < SAME_BPM:
            return
        leads = clip.id == self._tempo_leader and not self.model.notes
        if leads or self._plays_alone(clip):
            self._tempo_leader = None
            self.piano_roll.set_tempo(bpm)
            self.tempo_changed.emit(float(self.piano_roll.tempo))
            self.clip_edit_status.emit(
                f"'{clip.name}' plays at {bpm:g} BPM, "
                "so the editor now runs at its tempo"
            )
            return
        self.clip_edit_status.emit(
            f"'{clip.name}' plays at {bpm:g} BPM, so it follows "
            f"the editor's {song_bpm:g} BPM"
        )
        self.stretch_clips_to_tempo()

    def _best_tempo_clips(self, clip):
        return [
            other
            for other in self.model.clips
            if other.source is None and (other.id == clip.id or not other.muted)
        ]

    @staticmethod
    def _pick_best_tempo(choices):
        return choices.best

    def find_best_tempo(self, clip_id, choose=None):
        from korshmer.audio_processing import best_tempo, clip_polish

        self.piano_roll.sync_model_from_scene()
        clip = self.model.clip_by_id(clip_id)
        if clip is None:
            return None
        if not self._follows_one_tempo():
            self.clip_edit_status.emit(
                f"{CLIP_BEST_TEMPO_LABEL}: {BEST_TEMPO_SONG_MAP}"
            )
            return None
        known = []
        unknown = []
        for other in self._best_tempo_clips(clip):
            if other.tempo_base is not None:
                known.append(
                    (other.tempo_base[0], other.tempo_base[1], other.duration)
                )
            else:
                unknown.append((other.id, other.path, other.duration))

        def _range(path, bpm):
            try:
                return clip_polish.clip_file_range(path, bpm)
            except Exception:
                return None

        def job(report, cancelled):
            measured = {}
            tempos = [(bpm, duration) for _path, bpm, duration in known]
            heard = [(path, bpm) for path, bpm, _duration in known]
            for index, (other_id, path, duration) in enumerate(unknown):
                if cancelled():
                    raise clip_polish.ClipFixCancelled(BEST_TEMPO_STAGE)
                report(BEST_TEMPO_STAGE, index, len(unknown))
                bpm = clip_polish.clip_file_tempo(path)
                if bpm is not None:
                    measured[other_id] = (path, float(bpm))
                    tempos.append((bpm, duration))
                    heard.append((path, float(bpm)))
            ranges = []
            for path, bpm in heard:
                if cancelled():
                    raise clip_polish.ClipFixCancelled(BEST_TEMPO_STAGE)
                found = _range(path, bpm)
                if found is None:
                    ranges = []
                    break
                ranges.append(found)
            return {
                "best_tempo": best_tempo.tempo_choices(tempos, ranges),
                "measured": measured,
                "choose": choose or self._pick_best_tempo,
                "made": [],
            }

        return self._start_clip_edit(
            clip_id, CLIP_BEST_TEMPO_LABEL, ("best_tempo",), job
        )

    def _apply_best_tempo(self, clip, result):
        from korshmer.audio_processing.best_tempo import same_pulse

        self._refresh_clip_edit_bar()
        choices = result["best_tempo"]
        if choices is None:
            self.clip_edit_status.emit(
                f"{CLIP_BEST_TEMPO_LABEL}: {BEST_TEMPO_NO_BEAT}"
            )
            return
        if not self._follows_one_tempo():
            self.clip_edit_status.emit(
                f"{CLIP_BEST_TEMPO_LABEL}: {BEST_TEMPO_SONG_MAP}"
            )
            return
        bpm = result["choose"](choices)
        if bpm is None:
            return
        bpm = validate_bpm(bpm)
        for other_id, (path, found) in result["measured"].items():
            other = self.model.clip_by_id(other_id)
            if (
                other is not None
                and other.source is None
                and other.tempo_base is None
                and other.path == path
            ):
                other.tempo_base = (path, validate_bpm(found))
        for other in self.model.clips:
            if other.source is None and other.tempo_base is not None:
                base_path, recorded = other.tempo_base
                other.tempo_base = (
                    base_path,
                    same_pulse(recorded, choices.balanced),
                )
        self.piano_roll.set_tempo(bpm)
        self.tempo_changed.emit(float(self.piano_roll.tempo))
        self.clip_edit_status.emit(
            f"{CLIP_BEST_TEMPO_LABEL}: the editor now runs at {bpm:g} BPM, "
            f"the one that bends the clips least "
            f"(from {choices.slowest:g} through {choices.slower:g}, "
            f"{choices.balanced:g} and {choices.faster:g} to "
            f"{choices.fastest:g})"
        )
        self.stretch_clips_to_tempo()

    def clip_menu_actions(self, position=None):
        return self.clip_actions(self.piano_roll.clip_id_for_menu(position))

    def clip_actions(self, clip_id):
        if clip_id is None or self.model.clip_by_id(clip_id) is None:
            return []
        return [
            (label, lambda _=False, run=run: run(clip_id))
            for label, run in (
                (CLIP_ALIGN_LABEL, self.align_clip_to_beat),
                (CLIP_NOISE_LABEL, self.remove_clip_noise),
                (CLIP_QUALITY_LABEL, self.improve_clip_quality),
                (CLIP_ALL_LABEL, self.fix_clip_automatically),
                (CLIP_TUNE_LABEL, self.tune_clip_voice),
                (CLIP_EARLIER_LABEL, self.move_clip_one_beat_earlier),
                (CLIP_LATER_LABEL, self.move_clip_one_beat_later),
                (CLIP_BEST_TEMPO_LABEL, self.find_best_tempo),
                (CLIP_GLITCH_LABEL, self.make_glitch_version),
                (CLIP_SCRATCH_LABEL, self.make_scratch_version),
            )
        ]

    def music_running(self):
        return self._music is not None

    def _chosen_material(self):
        roll = self.piano_roll
        tracks = {note.id: note.track_id for note in self.model.notes}
        for clips, chosen in (
            (
                self.track_panel.selected_clip_ids(),
                self.track_panel.selected_track_ids(),
            ),
            (
                roll._selected_clip_ids(),
                [tracks[i] for i in roll._selected_note_ids() if i in tracks],
            ),
        ):
            played = set(chosen) & set(tracks.values())
            if clips and len(clips) + bool(played) > 1:
                return list(clips), played
        return None

    def _music_material(self):
        from korshmer.audio_processing.remix_bed import BED

        clips, tracks = self._all_music_material()
        songs = [i for i in clips if self.model.clip_by_id(i).kind != BED]
        return songs, tracks

    def _all_music_material(self):
        chosen = self._chosen_material()
        if chosen is not None:
            return chosen
        model = self.model
        noted = {note.track_id for note in model.notes}
        before = [
            clip
            for clip in model.clips
            if clip.muted and clip.in_mashup and not clip.is_mashup
        ]
        noted_before = {
            ident
            for ident, track in model.tracks.items()
            if track.muted and track.in_mashup and ident in noted
        }
        heard = [
            clip
            for clip in model.clips
            if not clip.muted
            and not (clip.is_mashup and (before or noted_before))
        ]
        tracks = {track.id for track in model.active_tracks()} & noted
        songs = sorted([*before, *heard], key=lambda c: (c.start, c.id))
        return [clip.id for clip in songs], tracks | noted_before

    def _waits_for_clip_work(self):
        return self.clip_edit_running() and any(
            worker.label not in QUIET_CLIP_WORK
            for worker in self._clip_edit_workers
        )

    def make_music(self):
        self.piano_roll.sync_model_from_scene()
        songs, tracks = self._music_material()
        songs = [
            ident for ident in songs if self.model.clip_by_id(ident) is not None
        ]
        if not songs:
            self.clip_edit_status.emit(f"{MAKE_MUSIC_LABEL}: {MUSIC_NO_CLIP}")
            return False
        if self._music is not None or self._waits_for_clip_work():
            self.clip_edit_status.emit(f"{MAKE_MUSIC_LABEL}: {MUSIC_BUSY}")
            return False
        notes = [
            note.id for note in self.model.notes if note.track_id in tracks
        ]
        lone = self.model.clip_by_id(songs[0])
        short = len(songs) == 1 and lone.duration < SHORT_RECORDING_S
        if len(songs) > 1 or notes or short:
            steps = [
                *([] if notes or not short else [self._music_write_song]),
                self._music_mashup,
                self._music_to_start,
                self._music_tempo,
            ]
        else:
            steps = self._remix_steps()
        self._music = {
            "clip": songs[0],
            "songs": songs,
            "notes": notes,
            "tracks": tracks,
            "steps": [*steps, self._music_done],
        }
        self.remix_ready.connect(self._music_heard_vocal)
        self._music_next()
        return True

    def _remix_steps(self):
        return [
            self._music_remix,
            self._music_fix,
            self._music_level,
            self._music_to_start,
            self._music_tempo,
        ]

    def _music_tick(self):
        self._music_jobs = max(0, self._music_jobs - 1)
        if self._music is not None:
            QTimer.singleShot(0, self._music_next)

    def _music_next(self):
        while (
            self._music is not None
            and not self._music_jobs
            and not self.clip_edit_running()
        ):
            step = self._music["steps"].pop(0)
            if step() is False:
                self._music_stop()

    def _music_stop(self):
        if self._music is None:
            return
        why = self._music.get("why")
        self._music = None
        self.remix_ready.disconnect(self._music_heard_vocal)
        reason = f"{why}; {MUSIC_STOPPED}" if why else MUSIC_STOPPED
        self.clip_edit_status.emit(f"{MAKE_MUSIC_LABEL}: {reason}")

    def _music_heard_vocal(self, clip_id, _choice, _plan):
        if self._music is not None:
            self._music["clip"] = clip_id
            self._music["vocal"] = True

    def _music_mashup(self):
        songs = self._music["songs"]
        self._music["clips_before"] = {clip.id for clip in self.model.clips}
        notes = {}
        if self._music["notes"]:
            notes["tracks"] = self._music["tracks"]
        if not self.make_mashup(self._music["clip"], songs, **notes):
            return False
        self._music["steps"].insert(0, self._music_mixed)
        return True

    def _music_mixed(self):
        before = self._music["clips_before"]
        made = [clip.id for clip in self.model.clips if clip.id not in before]
        if not made:
            if self._music["notes"] and len(self._music["songs"]) == 1:
                return self._music_beside_notes()
            alone = self._music.get("why") == MASHUP_PROBLEMS["music"]
            if self._music["notes"] or not alone:
                return False
            self._music["why"] = None
            self._music["steps"][:0] = [
                self._music_write_song,
                self._music_mashup,
            ]
            return True
        self._music["clip"] = made[-1]
        self._music["mashup"] = made[-1]
        self._mute_beds()
        if self._music["notes"] and not self._music.get("notes_mixed"):
            self._music["steps"][:0] = [self._music_key]
            self._music["steps"].insert(-1, self._music_length)
        return True

    def _mute_beds(self):
        from korshmer.midi_generation.heard_music import beds_of

        for bed in beds_of(self.model.clips):
            bed.muted = True
        self.piano_roll.sync_with_model()

    def _music_beside_notes(self):
        self._music["why"] = None
        if not self._music.get("notes_mixed"):
            steps = [self._music_key, *self._remix_steps()]
        else:
            self.clip_edit_status.emit(
                f"{MAKE_MUSIC_LABEL}: {MUSIC_NOTES_ASIDE}"
            )
            steps = [
                self._music_key,
                self._music_to_start,
                self._music_tempo,
            ]
        self._music["steps"] = [*steps, self._music_length, self._music_done]
        return True

    def _song_bars(self, clips):
        bar_s, _origin = self._remix_bars()
        rounds = max(1, 4 - len(clips))
        bars = SONG_EDGE_BARS + sum(
            rounds
            * (
                SONG_TURN_BARS
                + max(SONG_VOICE_BARS, math.ceil(clip.duration / bar_s))
            )
            for clip in clips
        )
        least, most = SONG_BARS
        return min(most, max(least, 8 * math.ceil(bars / 8)))

    def _music_write_song(self):
        from korshmer.audio_processing.stem_session import detect_session_key

        clips = [
            clip
            for clip in map(self.model.clip_by_id, self._music["songs"])
            if clip is not None
        ]
        if not clips:
            return False
        longest = max(clips, key=lambda clip: (clip.duration, -clip.id))
        path = longest.path
        bars = self._song_bars(clips)
        bpm = float(self.model.tempo)
        offset = float(self.model.grid_offset)
        taken = len(self.model.tracks)

        def job(report, _cancelled):
            from korshmer.midi_generation import ComposeOptions, compose

            report(MUSIC_KEY_STAGE, 0, 2)
            root, scale = detect_session_key(path)
            report(MUSIC_SONG_STAGE, 1, 2)
            song = compose(
                ComposeOptions(
                    root=root,
                    scale=scale,
                    bpm=bpm,
                    bars=bars,
                    existing_tracks=taken,
                    grid_offset=offset if offset > 0 else None,
                )
            )
            written = pretty_midi.PrettyMIDI(initial_tempo=bpm)
            written.instruments = [t for t in song.tracks if t.notes]
            return {"song_notes": written, "made": []}

        return bool(
            self._start_clip_edit(
                longest.id, MAKE_MUSIC_LABEL, ("song_notes",), job
            )
        )

    def _apply_song_notes(self, result):
        self._refresh_clip_edit_bar()
        if self._music is None:
            return
        before = {note.id for note in self.model.notes}
        self.load_midi_object(
            result["song_notes"], replace=False, merge_instruments=True
        )
        made = [note for note in self.model.notes if note.id not in before]
        self._music["notes"] = [note.id for note in made]
        self._music["tracks"] = {note.track_id for note in made}
        self.clip_edit_status.emit(f"{MAKE_MUSIC_LABEL}: {MUSIC_SONG_WRITTEN}")

    def _music_remix(self):
        from korshmer.audio_processing.remix_structure import RemixChoice

        return bool(self.make_remix(self._music["clip"], RemixChoice()))

    def _music_own_notes(self):
        own = set(self._music["notes"])
        drums = {
            ident for ident, track in self.model.tracks.items() if track.is_drum
        }
        notes = [note for note in self.model.notes if note.id in own]
        return notes, [n for n in notes if n.track_id not in drums]

    def _music_key(self):
        from korshmer.audio_processing.stem_session import detect_session_key

        clip = self.model.clip_by_id(self._music["clip"])
        if clip is None or self.piano_roll.vm.divisions_per_octave != 12:
            return True
        path = clip.path

        def job(report, _cancelled):
            report(MUSIC_KEY_STAGE, 0, 1)
            return {"notes_key": detect_session_key(path), "made": []}

        started = self._start_clip_edit(
            clip.id, MAKE_MUSIC_LABEL, ("notes_key",), job
        )
        return bool(started)

    def _apply_notes_key(self, result):
        from korshmer.midi_generation import note_fit

        self._refresh_clip_edit_bar()
        if self._music is None:
            return
        _all, tuned = self._music_own_notes()
        if not tuned:
            return
        root, scale = result["notes_key"]
        _shift, pitches = note_fit.fitted_pitches(
            [(note.pitch, note.duration) for note in tuned], root, scale
        )
        moved = {
            note.id: pitch
            for note, pitch in zip(tuned, pitches, strict=True)
            if pitch != note.pitch
        }
        if not moved:
            return

        def retune():
            for note in self.model.notes:
                if note.id in moved:
                    note.pitch = clamp_pitch(moved[note.id])

        self.piano_roll._apply_edit(retune)
        self._on_model_changed()
        self.clip_edit_status.emit(
            f"{MAKE_MUSIC_LABEL}: {MUSIC_NOTES_KEY} ({root} {scale})"
        )

    def _music_length(self):
        from korshmer.midi_generation import note_fit

        self.piano_roll.sync_model_from_scene()
        own, _tuned = self._music_own_notes()
        heard = [clip for clip in self.model.clips if not clip.muted]
        if not own or not heard:
            return True
        end = max(clip.start + clip.duration for clip in heard)
        bar_s, origin = self._remix_bars()
        offsets = note_fit.loop_offsets(
            min(note.start for note in own),
            max(note.start + note.duration for note in own),
            end,
            bar_s,
            origin,
        )
        late = [note.id for note in own if note.start >= end]
        if not offsets and not late:
            return True

        def fit():
            self.model.remove_notes(late)
            for offset in offsets:
                for note in own:
                    start = note.start + offset
                    if start < end:
                        self.model.add_note(
                            note.track_id,
                            note.pitch,
                            start,
                            note.duration,
                            note.velocity,
                        )

        self.piano_roll._apply_edit(fit)
        self._on_model_changed()
        self.clip_edit_status.emit(f"{MAKE_MUSIC_LABEL}: {MUSIC_NOTES_LENGTH}")
        return True

    def _music_fix(self):
        self.piano_roll.sync_model_from_scene()
        made = len(self.model.notes) > len(self._music["notes"])
        if not self._music.get("vocal") or not made:
            self._music["why"] = MUSIC_NO_BACKING
            return False
        if self._music.get("on_grid"):
            self._start_clip_edit(
                self._music["clip"], CLIP_ALL_LABEL, REMIX_FIX_STEPS
            )
        else:
            self.fix_clip_automatically(self._music["clip"])
        return True

    def _music_level(self):
        from korshmer.audio_processing.clip_stems import VOCALS
        from korshmer.audio_processing.remix_bed import BED

        self.piano_roll.sync_model_from_scene()
        bpm = float(self.model.tempo)
        for clip in self.model.clips:
            if clip.muted or clip.kind not in (VOCALS, BED):
                continue
            if clip.kind == VOCALS:
                _level_remix_vocal(clip)
            if clip.source is None and self._follows_one_tempo():
                clip.tempo_base = (clip.path, bpm)
        self.piano_roll.sync_with_model()
        self._on_model_changed()
        return True

    def _music_to_start(self):
        self.piano_roll.sync_model_from_scene()
        starts = [clip.start for clip in self.model.clips if not clip.muted]
        starts += [note.start for note in self.model.notes]
        if not starts:
            return True
        bar_s, origin = self._remix_bars()
        shift = math.floor((min(starts) - origin) / bar_s + 1e-6) * bar_s
        if shift <= 0:
            return True

        def move():
            for clip in self.model.clips:
                clip.start = max(0.0, clip.start - shift)
            self.model.shift_notes(
                [note.id for note in self.model.notes], -shift
            )

        self.piano_roll._apply_edit(move)
        self._on_model_changed()
        return True

    def _music_tempo(self):
        clip = self.model.clip_by_id(self._music["clip"])
        if clip is None or clip.muted:
            heard = [found for found in self.model.clips if not found.muted]
            clip = heard[0] if heard else None
        if clip is not None:
            self.find_best_tempo(clip.id)
        return True

    def _music_done(self):
        made = self._music.get("mashup")
        whole = made is not None and (
            not self._music["notes"] or self._music.get("notes_mixed")
        )
        self.music_from_records = made is not None
        self.finished_clip_id = made if whole else None
        self._music = None
        self.remix_ready.disconnect(self._music_heard_vocal)
        self.clip_edit_status.emit(f"{MAKE_MUSIC_LABEL}: {MUSIC_MASTERING}")
        self.music_ready.emit()
        return True

    def make_glitch_version(self, clip_id):
        from korshmer.audio_processing.clip_versions import GLITCH

        return self._start_clip_version(clip_id, CLIP_GLITCH_LABEL, GLITCH)

    def make_scratch_version(self, clip_id):
        from korshmer.audio_processing.clip_versions import SCRATCH

        return self._start_clip_version(clip_id, CLIP_SCRATCH_LABEL, SCRATCH)

    def make_remix(self, clip_id, choice):
        from korshmer.audio_processing.clip_stems import VOCALS

        self.piano_roll.sync_model_from_scene()
        clip = self.model.clip_by_id(clip_id)
        if clip is None or self.clip_edit_running(clip_id):
            return None
        changes_vocal = choice.new_tune or choice.structure
        if clip.kind == VOCALS and not changes_vocal:
            self.model.snapshot()
            _level_remix_vocal(clip)
            self.remix_ready.emit(clip.id, choice, None)
            return True
        return self._start_clip_edit(
            clip_id,
            CLIP_REMIX_LABEL,
            ("remix",),
            self._remix_job(clip, choice, self._remix_seed(clip)),
        )

    def mashup_clip_ids(self, clip_id):
        for chosen in (
            self.track_panel.selected_clip_ids(),
            self.piano_roll._selected_clip_ids(),
        ):
            if clip_id in chosen and len(chosen) > 1:
                return list(chosen)
        return [clip_id]

    def make_mashup(self, clip_id, clip_ids=None, tracks=()):
        self.piano_roll.sync_model_from_scene()
        clip = self.model.clip_by_id(clip_id)
        if clip is None or self.clip_edit_running(clip_id):
            return None
        chosen = [
            self.model.clip_by_id(ident)
            for ident in clip_ids or self.mashup_clip_ids(clip_id)
        ]
        missing = [
            c.name
            for c in chosen
            if c is not None and not os.path.isfile(c.path)
        ]
        if missing:
            names = ", ".join(f"'{name}'" for name in missing)
            self.clip_edit_status.emit(
                f"{CLIP_MASHUP_LABEL}: {MASHUP_FILE_MISSING} {names}"
            )
            return False
        clips = sorted(
            (c for c in chosen if c is not None and os.path.isfile(c.path)),
            key=lambda c: (c.start, c.id),
        )
        notes = self._mashup_notes(tracks)
        if len(clips) + (notes is not None) < 2:
            self.clip_edit_status.emit(
                f"{CLIP_MASHUP_LABEL}: {MASHUP_SELECT_MORE} "
                f"(only '{clip.name}' is selected)"
            )
            return False
        return self._start_clip_edit(
            clip_id,
            CLIP_MASHUP_LABEL,
            (MASHUP_NAME,),
            self._mashup_job(clips, notes),
        )

    def _mashup_notes(self, tracks):
        played = [t for i, t in self.model.tracks.items() if i in tracks]
        noted = {note.track_id for note in self.model.notes}
        used = sorted(track.id for track in played if track.id in noted)
        if not used:
            return None
        bar_s, origin = self._remix_bars()
        return {
            "midi": self.model.to_pretty_midi(
                tempo=self.piano_roll.tempo, tracks=played
            ),
            "bpm": float(self.model.tempo),
            "bar_s": bar_s,
            "origin": origin,
            "tracks": used,
        }

    @staticmethod
    def _as_recorded(clip):
        base = clip.tempo_base[0] if clip.tempo_base else None
        if (
            clip.source is not None
            or base in (None, clip.path)
            or not os.path.isfile(base)
        ):
            return clip.path, clip.offset, clip.duration
        ratio = probe_audio_duration(base) / max(clip.length, 1e-9)
        return base, clip.offset * ratio, clip.duration * ratio

    def _mashup_job(self, clips, notes=None):
        from korshmer.audio_processing import (
            clip_polish,
            clip_stems,
            mashup,
            mashup_notes,
        )
        from korshmer.audio_processing.separation_engine import VOCALS_END

        sources = []
        for clip in clips:
            path, offset, length = self._as_recorded(clip)
            sources.append(
                (clip.id, path, clip.kind, clip.name, offset, length)
            )
        bar_beats = self.piano_roll.beats_per_bar

        def parts_of(path, kind, cancelled, progress):
            if kind in clip_stems.KINDS:
                return {kind: path}

            def separate(source, folder):
                return clip_stems.separate_clip_file(
                    source,
                    folder=folder,
                    progress=progress,
                    should_stop=cancelled,
                    quality=mashup.STEM_QUALITY,
                )

            try:
                return mashup.cached_stems(path, separate)
            except clip_stems.ClipSeparationUnavailable:
                return {}

        def job(report, cancelled):
            def step(stage, done, total):
                if cancelled():
                    raise clip_polish.ClipFixCancelled(stage)
                report(stage, done, total)

            total = len(sources) + (notes is not None)
            made, takes, played = [], [], []
            for number, (_id, path, kind, name, offset, length) in enumerate(
                sources
            ):
                step(MASHUP_LISTEN_STAGE, number, total)
                song = mashup.song_of(path)
                step(CLIP_SPLIT_STAGE, number, total)

                def split(fraction, text, number=number):
                    done = number + min(1.0, fraction / VOCALS_END)
                    report(split_stage(text), done, total)

                parts = parts_of(path, kind, cancelled, split)
                takes.append(
                    mashup.Take(
                        name,
                        song,
                        parts.get(clip_stems.VOCALS),
                        parts.get(clip_stems.MUSIC),
                        offset,
                        length,
                    )
                )
            if notes is not None:
                step(MASHUP_NOTES_STAGE, total - 1, total)
                take = mashup_notes.notes_take(
                    notes["midi"],
                    notes["bpm"],
                    notes["bar_s"],
                    notes["origin"],
                    cancelled=cancelled,
                    key=(takes[0].song.root, takes[0].song.scale),
                )
                step(MASHUP_NOTES_STAGE, total, total)
                if take is not None:
                    made.append(take.music)
                    takes.append(take)
                    played = notes["tracks"]
            result = mashup.build_mashup(
                takes,
                bar_beats,
                step=lambda done, count: step(MASHUP_MATCH_STAGE, done, count),
            )
            step(MASHUP_MIX_STAGE, 1, 1)
            if result.path is None:
                return {
                    "mashup": None,
                    "made": made,
                    "why": result.why,
                    "tracks": played,
                }
            made.append(result.path)
            return {
                "mashup": result.path,
                "made": made,
                "clips": [ident for ident, *_rest in sources],
                "tracks": played,
                "summary": mashup.summary(result),
                "bpm": result.report.get("bpm"),
            }

        return job

    def _apply_mashup(self, clip, result):
        from korshmer.audio_processing.mashup_notes import NOTES_NAME

        path = result["mashup"]
        if self._music is not None:
            self._music["notes_mixed"] = bool(result.get("tracks"))
        if path is None:
            why = MASHUP_PROBLEMS.get(result["why"], result["why"])
            if self._music is not None:
                self._music["why"] = why
            self.clip_edit_status.emit(f"{CLIP_MASHUP_LABEL}: {why}")
            self._drop_unused_clip_files()
            self._refresh_clip_edit_bar()
            return
        used = [
            found
            for found in map(self.model.clip_by_id, result["clips"])
            if found is not None
        ] or [clip]
        self.model.snapshot()
        names = [original.name for original in used]
        for earlier in self.model.clips:
            if earlier.is_mashup and not earlier.muted:
                earlier.muted = True
        for original in used:
            original.muted = original.in_mashup = True
        tracks = [
            self.model.tracks[ident]
            for ident in result.get("tracks", ())
            if ident in self.model.tracks
        ]
        for track in tracks:
            track.muted = track.in_mashup = True
        if tracks:
            names.append(NOTES_NAME)
        name = " x ".join(names)
        made = self.model.add_clip(
            path,
            start=min(original.start for original in used),
            name=f"{name} ({MASHUP_NAME})",
        )
        made.color = clip.color
        made.is_mashup = True
        if result.get("bpm"):
            made.tempo_base = (path, validate_bpm(result["bpm"]))
        self._queue_waveform(made)
        self.piano_roll.sync_with_model()
        self._start_visible_waveforms()
        self._on_model_changed()
        self._drop_unused_clip_files()
        self._refresh_clip_edit_bar()
        self.clip_edit_status.emit(
            f"{CLIP_MASHUP_LABEL}: '{made.name}' is ready: "
            f"{result['summary']}; the original clips "
            f"{'and notes ' if tracks else ''}are muted"
        )

    def _remix_seed(self, clip):
        from korshmer.audio_processing.clip_versions import version_seed

        take = self._version_takes.get((clip.id, REMIX_TAKE), 0) + 1
        self._version_takes[(clip.id, REMIX_TAKE)] = take
        return version_seed(clip.path, REMIX_TAKE, take)

    def _remix_bars(self):
        bar_s = 60.0 * self.piano_roll.beats_per_bar / float(self.model.tempo)
        return bar_s, float(self.model.grid_offset)

    def _remix_backing(self, choice):
        try:
            existing = self.get_midi_from_editor()
        except Exception as e:
            logging.warning(f"Could not read the editor for the remix: {e}")
            existing = None
        offset = float(self.model.grid_offset)
        return {
            "existing": existing,
            "bpm": float(self.model.tempo),
            "tracks": len(self.model.tracks),
            "grid_offset": offset if offset > 0 else None,
        }

    def _remix_job(self, clip, choice, seed):
        from korshmer.audio_processing import (
            clip_polish,
            clip_stems,
            remix_bed,
            remix_grid,
            remix_structure as structure,
            remix_vocal,
        )
        from korshmer.midi_generation import heard_music

        audio = clip_polish.ClipAudio(
            clip.path, clip.start, clip.offset, clip.duration
        )
        already_vocal = clip.kind == clip_stems.VOCALS
        bar_s, origin = self._remix_bars()
        backing = self._remix_backing(choice) if choice.new_tune else None
        steady = self._follows_one_tempo()
        bpm = float(self.model.tempo)
        bar_beats = self.piano_roll.beats_per_bar

        def on_grid(stems):
            if not steady:
                return None
            try:
                return remix_grid.on_song_grid(
                    stems, audio, bpm, bar_beats, origin
                )
            except Exception as e:
                logging.warning(f"Could not place the remix on the beat: {e}")
                return None

        def separate(cancelled, progress):
            if already_vocal:
                return [(clip_stems.VOCALS, audio.path)]
            try:
                return clip_stems.separate_clip_file(
                    audio.path, progress=progress, should_stop=cancelled
                )
            except clip_stems.ClipSeparationUnavailable:
                return []

        def job(report, cancelled):
            def progress(fraction, text):
                if cancelled():
                    raise clip_polish.ClipFixCancelled(CLIP_SPLIT_STAGE)
                report(split_stage(text), int(100 * fraction), 100)

            report(CLIP_SPLIT_STAGE, 0, 100)
            parts = separate(cancelled, progress)
            made = [path for _kind, path in parts if path != audio.path]
            found = dict(parts)
            if clip_stems.VOCALS not in found:
                return {"remix": False, "made": made}
            result = {"remix": True, "made": made, "choice": choice}
            if len(parts) > 1:
                result["split"] = [
                    (kind, path, {"path": path}) for kind, path in parts
                ]
            place = audio
            if clip_stems.MUSIC in found:
                report(REMIX_GRID_STAGE, 0, 1)
                placed = on_grid(
                    (found[clip_stems.VOCALS], found[clip_stems.MUSIC])
                )
                if cancelled():
                    raise clip_polish.ClipFixCancelled(REMIX_GRID_STAGE)
                if placed is not None:
                    found = {
                        clip_stems.VOCALS: placed.vocal,
                        clip_stems.MUSIC: placed.music,
                    }
                    made += found.values()
                    result["split"] = [
                        (kind, path, {"path": path, "placed": placed.start})
                        for kind, path in found.items()
                    ]
                    result["on_grid"] = True
                    place = clip_polish.ClipAudio(
                        placed.vocal, placed.start, 0.0, placed.length
                    )
            vocal = found[clip_stems.VOCALS]
            sung = vocal
            if choice.new_tune:
                report(REMIX_TUNE_STAGE, 0, 1)
                harmony = _remix_harmony(backing, vocal, place, choice, seed)
                if harmony is not None:
                    result["choice"] = replace(choice, harmony=harmony)
                path, tune = remix_vocal.tune_lead_file(
                    vocal, seed, cancelled, harmony=harmony
                )
                if cancelled():
                    raise clip_polish.ClipFixCancelled(REMIX_TUNE_STAGE)
                if path is not None:
                    made.append(path)
                    result["tune"] = (path, tune)
                    vocal = path
                    _put_in_split(result, clip_stems.VOCALS, vocal)
            elif clip_stems.MUSIC in found:
                report(REMIX_BED_STAGE, 0, 1)
                bed = remix_bed.bed_file(found[clip_stems.MUSIC], cancelled)
                if cancelled():
                    raise clip_polish.ClipFixCancelled(REMIX_BED_STAGE)
                if bed is not None:
                    made.append(bed)
                    result["bed"] = bed
                    _put_in_split(result, clip_stems.MUSIC, bed)
                    heard = heard_music.chords_in(
                        found[clip_stems.MUSIC],
                        heard_music.first_bar(
                            place.start - place.offset, bar_s, origin
                        ),
                        bar_s,
                    )
                    result["choice"] = replace(choice, heard=heard)
            if choice.structure:
                report(REMIX_STRUCTURE_STAGE, 0, 1)
                spans = structure.placed_spans(
                    structure.file_spans(sung),
                    place.start,
                    place.offset,
                    place.duration
                    if place.duration is not None
                    else float("inf"),
                )
                profile = structure.file_profile(
                    sung, place.start, place.offset
                )
                result["plan"] = structure.plan_structure(
                    spans, bar_s, origin, profile=profile
                )
            return result

        return job

    def _apply_remix(self, clip, result):
        from korshmer.audio_processing.clip_stems import VOCALS
        from korshmer.audio_processing.remix_bed import BED, BED_NAME

        if not result["remix"]:
            self.clip_edit_status.emit(
                f"{CLIP_REMIX_LABEL}: {REMIX_NO_VOCAL} in '{clip.name}'"
            )
            self._drop_unused_clip_files()
            self._refresh_clip_edit_bar()
            return
        if "split" in result:
            parts = self._apply_split(clip, result)
        else:
            self.model.snapshot()
            clip.kind = VOCALS
            parts = [clip]
        for part in parts:
            if part.kind == VOCALS:
                continue
            if "bed" in result:
                part.kind = BED
                part.name = f"{clip.name} ({BED_NAME})"
                part.gain = 1.0
                part.balanced = False
            else:
                part.muted = True
        vocal = next(part for part in parts if part.kind == VOCALS)
        _level_remix_vocal(vocal)
        if self._music is not None:
            self._music["on_grid"] = result.get("on_grid", False)
        if "tune" in result:
            path, _tune = result["tune"]
            if vocal.path != path:
                vocal.path = path
                self._queue_waveform(vocal)
            vocal.tempo_base = None
            vocal.name = f"{vocal.name} ({REMIX_TUNE_NAME})"
        plan = result.get("plan")
        if plan is not None:
            parts = self._restructured(parts, plan)
        self.piano_roll.sync_with_model()
        self._start_visible_waveforms()
        self._on_model_changed()
        self._drop_unused_clip_files()
        self._refresh_clip_edit_bar()
        self.remix_ready.emit(vocal.id, result.get("choice"), plan)

    def _restructured(self, parts, plan):
        pieces = []
        for part in parts:
            start, end = part.start, part.end
            overlaps = [
                (
                    max(start, piece.src_from),
                    min(end, piece.src_to),
                    piece.shift,
                )
                for piece in plan.pieces
                if min(end, piece.src_to) - max(start, piece.src_from)
                > REMIX_SHORTEST_PIECE_S
            ]
            if not overlaps:
                pieces.append(part)
                continue
            whole = part.copy()
            for number, (low, high, shift) in enumerate(overlaps):
                piece = part
                if number:
                    piece = whole.copy()
                    piece.id = self.model._allocate_clip_id()
                    self.model.clips.append(piece)
                piece.trim(low, high)
                piece.start = low + shift
                pieces.append(piece)
        return pieces

    def _start_clip_version(self, clip_id, label, style):
        self.piano_roll.sync_model_from_scene()
        clip = self.model.clip_by_id(clip_id)
        if clip is None or self.clip_edit_running(clip_id):
            return None
        return self._start_clip_edit(
            clip_id, label, (style,), self._clip_version_job(clip, style)
        )

    def _clip_version_job(self, clip, style):
        from korshmer.audio_processing import clip_polish, clip_versions

        take = self._version_takes.get((clip.id, style), 0) + 1
        self._version_takes[(clip.id, style)] = take
        audio = clip_polish.ClipAudio(
            clip.path, clip.start, clip.offset, clip.duration
        )
        beats_at = self._clip_beats_at()
        bar_beats = self.piano_roll.beats_per_bar
        seed = clip_versions.version_seed(clip.path, style, take)

        def job(report, cancelled):
            return clip_versions.make_version(
                audio, style, beats_at, bar_beats, seed, report, cancelled
            )

        return job

    def move_clip_one_beat_earlier(self, clip_id):
        return self.move_clip_by_beats(clip_id, -1.0)

    def move_clip_one_beat_later(self, clip_id):
        return self.move_clip_by_beats(clip_id, 1.0)

    def move_clip_by_beats(self, clip_id, beats):
        self.piano_roll.sync_model_from_scene()
        clip = self.model.clip_by_id(clip_id)
        if clip is None:
            return False
        start = self._shifted_clip_start(clip, beats)
        if start < 0.0:
            self.clip_edit_status.emit(
                f"'{clip.name}' is at the start of the song and cannot move earlier"
            )
            return False
        self.model.snapshot()
        clip.start = start
        self.piano_roll.sync_with_model()
        self._on_model_changed()
        self.clip_edit_status.emit(
            f"'{clip.name}' moved one beat "
            f"{'later' if beats > 0 else 'earlier'}"
        )
        return True

    def _clip_beats_at(self):
        tempo_map = self.model.tempo_map
        if tempo_map is not None:
            return tempo_map.beats_at
        tempo = float(self.model.tempo)
        origin = float(self.model.grid_offset)
        return lambda seconds: (seconds - origin) * tempo / 60.0

    def _clip_edit_job(self, clip, steps):
        from korshmer.audio_processing import clip_polish

        audio = clip_polish.ClipAudio(
            clip.path,
            clip.start,
            clip.offset,
            clip.duration,
            clip.source[0] if clip.source is not None else None,
        )
        beats_at = self._clip_beats_at()
        steady = self.model.tempo_map is None and self.model.normalized is None
        song_bpm = float(self.model.tempo) if steady else None

        song = (
            self.get_midi_from_editor()
            if {"quality", "tune"} & set(steps)
            else None
        )
        key = None
        if "tune" in steps:
            from korshmer.audio_processing.vocal_tuning import song_key

            key = song_key(song)
        grid_steps = self.current_grid_divisions()
        bar_beats = self.piano_roll.beats_per_bar
        tempo = float(self.piano_roll.tempo)
        render = self.notes_audio
        heard = {}

        def notes(sample_rate):
            if sample_rate not in heard:
                heard[sample_rate] = render(song, tempo, sample_rate)
            return heard[sample_rate]

        fix = (
            clip_polish.fix_clip_parts
            if set(steps) == {"noise", "tune", "quality", "align"}
            else clip_polish.fix_clip
        )

        def fixed(piece, wanted, kind, report, cancelled):
            return fix(
                piece,
                wanted,
                beats_at,
                song_bpm,
                report,
                cancelled,
                notes=notes if song is not None else None,
                grid_steps=grid_steps,
                kind=kind,
                key=key,
                bar_beats=bar_beats,
            )

        def job(report, cancelled):
            if not self._splits(clip, steps):
                return fixed(audio, steps, clip.kind, report, cancelled)
            return self._split_and_fix(
                audio, steps, (beats_at, grid_steps), fixed, report, cancelled
            )

        return job

    def _splits(self, clip, steps):
        from korshmer.audio_processing.clip_stems import KINDS

        return (
            bool({"noise", "tune", "quality"} & set(steps))
            and clip.kind not in KINDS
            and clip.source is None
        )

    @staticmethod
    def _split_and_fix(audio, steps, song, fixed, report, cancelled):
        from korshmer.audio_processing import clip_polish, clip_stems

        beats_at, grid_steps = song

        def progress(fraction, text):
            if cancelled():
                raise clip_polish.ClipFixCancelled(CLIP_SPLIT_STAGE)
            report(split_stage(text), int(100 * fraction), 100)

        report(CLIP_SPLIT_STAGE, 0, 100)
        from korshmer.audio_processing import stem_quality

        rated = {}
        try:
            parts = clip_stems.separate_clip_file(
                audio.path,
                progress=progress,
                should_stop=cancelled,
                rated=rated,
            )
        except clip_stems.ClipSeparationUnavailable:
            parts = []
        if len(parts) < 2:
            kind = parts[0][0] if parts else None
            result = fixed(audio, steps, kind, report, cancelled)
            if kind is not None:
                result["kind"] = kind
            return result
        together = tuple(step for step in steps if step != "align")
        split = []
        for number, (kind, path) in enumerate(parts, 1):
            piece = clip_polish.ClipAudio(
                path, audio.start, audio.offset, audio.duration
            )

            def part_report(stage, done, total, number=number):
                report(stage, (number - 1) * total + done, len(parts) * total)

            split.append(
                (
                    kind,
                    path,
                    fixed(piece, together, kind, part_report, cancelled),
                )
            )
        result = {
            "split": split,
            "made": [path for _kind, path in parts],
            "stem_quality": {
                kind: found.told()
                for kind, found in rated.items()
                if found.label != stem_quality.CLEAN
            },
        }
        if "align" in steps:
            result["shift"] = clip_polish.clip_file_beat_shift(
                audio.path,
                beats_at,
                audio.start,
                audio.offset,
                audio.duration,
                grid_steps,
            )
        return result

    def _start_clip_edit(self, clip_id, label, steps, job=None):
        self.piano_roll.sync_model_from_scene()
        clip = self.model.clip_by_id(clip_id)
        if clip is None or self.clip_edit_running(clip_id):
            return None
        if job is None:
            job = self._clip_edit_job(clip, steps)
        worker = ClipEditWorker(clip_id, label, job)
        worker.edit_ready.connect(self._on_clip_edit_ready)
        worker.edit_failed.connect(self._on_clip_edit_failed)
        worker.edit_cancelled.connect(self._on_clip_edit_cancelled)
        worker.edit_progress.connect(self._on_clip_edit_progress)
        worker.finished.connect(self._refresh_clip_edit_bar)
        worker.finished.connect(self._music_tick)
        self._clip_edit_workers.append(worker)
        self._music_jobs += 1
        self.clip_edit_status.emit(f"{label}: working on '{clip.name}'")
        self._show_clip_edit_progress(label, clip.name, "Starting", 0)
        worker.start()
        return worker

    def _show_clip_edit_progress(self, label, name, stage, percent):
        self.clip_edit_label.setText(f"{label} on '{name}': {stage}")
        self.clip_edit_progress.setValue(percent)
        self.clip_edit_bar.setVisible(True)

    def _on_clip_edit_progress(self, clip_id, label, stage, percent):
        clip = self.model.clip_by_id(clip_id)
        name = clip.name if clip is not None else "the clip"
        self._show_clip_edit_progress(label, name, stage, percent)

    def _refresh_clip_edit_bar(self):
        self.clip_edit_bar.setVisible(self.clip_edit_running())

    def cancel_clip_edits(self):
        for worker in self._clip_edit_workers:
            worker.requestInterruption()

    def _on_clip_edit_cancelled(self, clip_id, label):
        clip = self.model.clip_by_id(clip_id)
        name = clip.name if clip is not None else "the clip"
        self.clip_edit_status.emit(
            f"{label}: cancelled, '{name}' was left as it was"
        )
        self._music_stop()
        self._refresh_clip_edit_bar()

    def _on_tempo_followed(self, earlier_bpm, bpm):
        if earlier_bpm <= 0 or not self.model.clips_to_follow_tempo(
            earlier_bpm
        ):
            return
        self._tempo_follow_timer.start()

    def stretch_clips_to_tempo(self):
        from korshmer.audio_processing import clip_polish

        self._tempo_follow_timer.stop()
        if (
            self.model.tempo_map is not None
            or self.model.normalized is not None
        ):
            return []
        bpm = float(self.model.tempo)
        started = []
        for clip in list(self.model.clips):
            if clip.tempo_base is None or clip.source is not None:
                continue
            if self.clip_edit_running(clip.id):
                self._tempo_follow_timer.start()
                continue
            base_path, recorded_bpm = clip.tempo_base
            if self._followed.get(clip.id) == (clip.path, base_path, bpm):
                continue
            if not os.path.isfile(base_path):
                continue
            if not (
                clip_polish.SLOWEST_FOLLOW
                <= recorded_bpm / bpm
                <= clip_polish.FASTEST_FOLLOW
            ):
                self.clip_edit_status.emit(
                    f"{CLIP_FOLLOW_LABEL}: '{clip.name}' was recorded at "
                    f"{recorded_bpm:g} BPM, too far from {bpm:g} BPM to stretch, "
                    "so it keeps its recorded speed"
                )
                continue

            def job(
                report,
                cancelled,
                base_path=base_path,
                recorded_bpm=recorded_bpm,
            ):
                report(clip_polish.FOLLOW_STAGE, 0, 1)
                path, length = clip_polish.follow_tempo_file(
                    base_path, recorded_bpm, bpm
                )
                return {
                    "follow": bpm,
                    "path": path,
                    "length": length,
                    "made": [path] if path != base_path else [],
                }

            worker = ClipEditWorker(clip.id, CLIP_FOLLOW_LABEL, job)
            worker.edit_ready.connect(self._on_clip_edit_ready)
            worker.edit_failed.connect(self._on_clip_edit_failed)
            worker.edit_progress.connect(self._on_clip_edit_progress)
            worker.finished.connect(self._refresh_clip_edit_bar)
            worker.finished.connect(self._music_tick)
            self._clip_edit_workers.append(worker)
            self._music_jobs += 1
            self._show_clip_edit_progress(
                CLIP_FOLLOW_LABEL, clip.name, "Starting", 0
            )
            worker.start()
            started.append(worker)
        return started

    def _apply_tempo_follow(self, clip, result):
        if abs(result["follow"] - float(self.model.tempo)) > 1e-6:
            self._tempo_follow_timer.start()
            return
        if not self.model.retune_clip(
            clip.id, result["path"], result["length"]
        ):
            return
        self._followed[clip.id] = (
            clip.path,
            clip.tempo_base[0],
            float(self.model.tempo),
        )
        self.piano_roll.sync_with_model()
        self._queue_waveform(clip)
        self._start_visible_waveforms()
        self._on_model_changed()
        self._refresh_clip_edit_bar()
        self.clip_edit_status.emit(
            f"{CLIP_FOLLOW_LABEL}: '{clip.name}' now plays at "
            f"{float(self.model.tempo):g} BPM"
        )

    def _stop_reading_waveform(self, path):
        for worker in list(self._waveform_workers):
            if worker.path == path and worker.isRunning():
                worker.cancel()
                worker.wait()

    def _drop_unused_clip_files(self):
        in_use = self.model.clip_files_in_use() | self._saved_clip_files
        for path in sorted(self._clip_edit_files - in_use):
            self._stop_reading_waveform(path)
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as problem:
                logging.getLogger(__name__).warning(
                    f"Could not remove the unused clip file {path}: {problem}"
                )
                continue
            self._clip_edit_files.discard(path)

    def clip_edit_running(self, clip_id=None):
        self._clip_edit_workers = [
            worker
            for worker in self._clip_edit_workers
            if worker.isRunning() or not worker.isFinished()
        ]
        return any(
            clip_id is None or worker.clip_id == clip_id
            for worker in self._clip_edit_workers
        )

    def wait_for_clip_edits(self, timeout_ms=600000):
        for worker in list(self._clip_edit_workers):
            worker.wait(timeout_ms)
        QApplication.processEvents()

    def align_clip_to_beat(self, clip_id):
        return self._start_clip_edit(clip_id, CLIP_ALIGN_LABEL, ("align",))

    def remove_clip_noise(self, clip_id):
        return self._start_clip_edit(clip_id, CLIP_NOISE_LABEL, ("noise",))

    def improve_clip_quality(self, clip_id):
        return self._start_clip_edit(clip_id, CLIP_QUALITY_LABEL, ("quality",))

    def fix_clip_automatically(self, clip_id):
        return self._start_clip_edit(
            clip_id, CLIP_ALL_LABEL, ("noise", "tune", "quality", "align")
        )

    def tune_clip_voice(self, clip_id):
        return self._start_clip_edit(clip_id, CLIP_TUNE_LABEL, ("tune",))

    def _moved_by_beats(self, seconds, beats):
        if not beats:
            return seconds
        tempo_map = self.model.tempo_map
        if tempo_map is not None:
            return tempo_map.seconds_at(tempo_map.beats_at(seconds) + beats)
        return seconds + beats * 60.0 / float(self.model.tempo)

    def _shifted_clip_start(self, clip, beats):
        return self._moved_by_beats(clip.start, beats)

    def _beat_shift(self, clip, result):
        beats = result.get("shift") or 0.0
        if beats and self._shifted_clip_start(clip, beats) < 0.0:
            return beats + 1.0
        return beats

    def _fixed_clip_start(self, clip, result):
        beats = self._beat_shift(clip, result)
        return self._shifted_clip_start(clip, beats) if beats else clip.start

    def _clip_fix_notes(self, result, seconds, moved):
        from korshmer.audio_processing import clip_level

        notes = []
        if "summary" in result:
            notes.append(result["summary"])
        if "tuning" in result:
            from korshmer.audio_processing.vocal_tuning import summary

            notes.append(summary(result["tuning"]))
        if "readings" in result:
            notes.append(clip_level.summary(result["readings"]))
        if "tempo" in result:
            notes.append(
                "tempo matched from {:.1f} to {:.1f} BPM".format(
                    *result["tempo"]
                )
            )
        placement = self._clip_placement_text(result, seconds, moved)
        if placement:
            notes.append(placement)
        if "on_grid" in result:
            count, largest = result["on_grid"]
            notes.append(
                f"{count} sounds inside it were stretched onto the "
                f"{self.combo_grid.currentText()} grid "
                f"(largest move {largest * 1000.0:.0f} ms)"
            )
        return notes

    def _apply_split(self, clip, result):
        self.model.snapshot()
        beats = self._beat_shift(clip, result)
        self.model.remove_clip(clip.id)
        added = []
        for kind, _path, fixed in result["split"]:
            self._clip_edit_files.update(fixed.get("made", ()))
            name = f"{clip.name} ({kind})"
            if "parts" in fixed:
                for number, piece in enumerate(fixed["parts"], 1):
                    part = self._split_part(
                        clip, piece, piece["start"], f"{name} {number}", kind
                    )
                    part.start = self._moved_by_beats(part.start, beats)
                    added.append(part)
                continue
            placed = fixed.get("placed")
            start = clip.start if placed is None else placed
            part = self._split_part(clip, fixed, start, name, kind)
            if placed is None:
                part.offset = clip.offset
                part.duration = clip.duration
            if "trim" in fixed:
                part.trim(*fixed["trim"])
            part.start = self._moved_by_beats(part.start, beats)
            added.append(part)
        for part in added:
            self._queue_waveform(part)
        self.piano_roll.sync_with_model()
        self._start_visible_waveforms()
        self._on_model_changed()
        self._drop_unused_clip_files()
        self._refresh_clip_edit_bar()
        rough = result.get("stem_quality")
        if rough:
            told = ", ".join(f"{kind} {text}" for kind, text in rough.items())
            self.clip_edit_status.emit(
                f"'{clip.name}': the {told} came out less than clean, so "
                "the pauses there were turned down"
            )
        return added

    def _split_part(self, clip, fixed, start, name, kind):
        from korshmer.audio_processing import clip_level

        readings = fixed.get("readings")
        improved = bool(readings) and not clip_level.unchanged(readings)
        placed = {"pan": clip.pan} if hasattr(clip, "pan") else {}
        part = self.model.add_clip(
            fixed["path"],
            start=start,
            name=name,
            kind=kind,
            gain=1.0 if improved else clip.gain,
            balanced=clip.balanced and not improved,
            **placed,
        )
        part.color = clip.color
        part.muted = clip.muted
        part.solo = clip.solo
        return part

    def _replace_with_parts(self, clip, label, result, kind=None):
        from korshmer.audio_processing import clip_level

        self.model.snapshot()
        self.model.remove_clip(clip.id)
        said = []
        for number, fixed in enumerate(result["parts"], 1):
            readings = fixed.get("readings")
            improved = bool(readings) and not clip_level.unchanged(readings)
            placed = {"pan": clip.pan} if hasattr(clip, "pan") else {}
            part = self.model.add_clip(
                fixed["path"],
                start=fixed["start"],
                name=f"{clip.name} {number}",
                kind=kind or clip.kind,
                gain=1.0 if improved else clip.gain,
                balanced=clip.balanced and not improved,
                **placed,
            )
            part.color = clip.color
            part.muted = clip.muted
            start = self._fixed_clip_start(part, fixed)
            moved = abs(start - part.start) >= CLIP_MOVE_TOLERANCE_S
            notes = self._clip_fix_notes(fixed, start - part.start, moved)
            part.start = start
            self._queue_waveform(part)
            said.append(f"part {number}: " + "; ".join(notes))
        self.piano_roll.sync_with_model()
        self._start_visible_waveforms()
        self._on_model_changed()
        self._drop_unused_clip_files()
        self._refresh_clip_edit_bar()
        self.clip_edit_status.emit(
            f"{label}: '{clip.name}' was split into {len(said)} parts and "
            "each was fixed on its own. " + " | ".join(said)
        )

    def _on_clip_edit_ready(self, clip_id, label, result):
        from korshmer.audio_processing import clip_level

        self._clip_edit_files.update(result.get("made", ()))
        self.piano_roll.sync_model_from_scene()
        clip = self.model.clip_by_id(clip_id)
        if clip is None:
            self._drop_unused_clip_files()
            return
        if "follow" in result:
            self._apply_tempo_follow(clip, result)
            return
        if "mashup" in result:
            self._apply_mashup(clip, result)
            return
        if "notes_key" in result:
            self._apply_notes_key(result)
            return
        if "song_notes" in result:
            self._apply_song_notes(result)
            return
        if "remix" in result:
            self._apply_remix(clip, result)
            return
        if "split" in result:
            self._apply_split(clip, result)
            return
        if "tempo_found" in result:
            self._apply_found_tempo(clip, result)
            return
        if "best_tempo" in result:
            self._apply_best_tempo(clip, result)
            return
        kind = result.get("kind", clip.kind)
        if "parts" in result:
            self._replace_with_parts(clip, label, result, kind)
            return
        trimmed = "trim" in result
        if trimmed:
            self.model.snapshot()
            clip.trim(*result["trim"])
        start = self._fixed_clip_start(clip, result)
        moved = abs(start - clip.start) >= CLIP_MOVE_TOLERANCE_S
        notes = self._clip_fix_notes(result, start - clip.start, moved)
        if trimmed:
            notes.insert(0, "silence at its ends was trimmed off")
        new_path = result["path"]
        if (
            new_path == clip.path
            and not moved
            and not trimmed
            and kind == clip.kind
        ):
            self.clip_edit_status.emit(
                f"{label}: nothing changed in '{clip.name}': "
                + "; ".join(notes)
            )
            self._refresh_clip_edit_bar()
            return
        if not trimmed:
            self.model.snapshot()
        clip.kind = kind
        if new_path != clip.path:
            clip.path = new_path
            clip.waveform = []
            clip.tempo_base = None
            if clip.source is not None and "source" in result:
                clip.source = (result["source"], *clip.source[1:])
            if "length" in result:
                clip.rescale(result["length"])
            readings = result.get("readings")
            if readings and not clip_level.unchanged(readings):
                clip.gain = 1.0
        if moved:
            clip.start = start
        self.piano_roll.sync_with_model()
        if not clip.waveform:
            self._queue_waveform(clip)
            self._start_visible_waveforms()
        self._on_model_changed()
        self._drop_unused_clip_files()
        self._refresh_clip_edit_bar()
        ready = f"{label}: '{clip.name}' is ready"
        self.clip_edit_status.emit(
            f"{ready}: {'; '.join(notes)}" if notes else ready
        )

    @staticmethod
    def _clip_placement_text(result, seconds, moved):
        from korshmer.audio_processing import clip_polish

        anchor = result.get("anchor")
        if anchor is None:
            return ""
        if anchor == clip_polish.SILENT:
            return "it is silent, so it stayed where it was"
        if not moved:
            return "it is already on the beat"
        if anchor == clip_polish.ON_NEIGHBOUR:
            return (
                f"it is too short to read a beat from, so it moved "
                f"{seconds:+.3f} s together with the part next to it"
            )
        if anchor == clip_polish.ON_SOUNDS:
            return (
                f"it has no steady beat, so its sounds were moved "
                f"{seconds:+.3f} s onto the nearest grid lines"
            )
        if anchor == clip_polish.ON_FIRST_SOUND:
            return (
                f"it has no steady beat, so its first sound was moved "
                f"{seconds:+.3f} s onto the nearest grid line"
            )
        return f"it was moved {seconds:+.3f} s onto the beat"

    def _on_clip_edit_failed(self, clip_id, label, problem):
        clip = self.model.clip_by_id(clip_id)
        name = clip.name if clip is not None else "the clip"
        text = f"{label} could not finish for '{name}': {problem}"
        if label not in QUIET_CLIP_WORK:
            self._music_stop()
        self._refresh_clip_edit_bar()
        self.clip_edit_status.emit(text)
        if label != CLIP_FOLLOW_LABEL:
            QMessageBox.warning(self, label, text)

    def _queue_waveform(self, clip):
        self._pending_waveform_ids.add(clip.id)

    @staticmethod
    def _file_mark(path):
        try:
            found = os.stat(path)
        except OSError:
            return None
        return path, found.st_size, found.st_mtime_ns

    def _queue_missing_waveforms(self):
        loading = {
            (worker.clip_id, worker.path)
            for worker in self._waveform_workers
            if not worker.cancelled
        }
        for clip in self.model.clips:
            if clip.waveform or (clip.id, clip.path) in loading:
                continue
            mark = self._file_mark(clip.path)
            if mark is not None and mark not in self._unreadable_waveforms:
                self._queue_waveform(clip)
        self._start_visible_waveforms()

    def cancel_waveforms(self):
        for worker in self._waveform_workers:
            worker.cancel()
        self._pending_waveform_ids = set()
        self._unreadable_waveforms = set()

    def _start_visible_waveforms(self):
        if not self._pending_waveform_ids:
            return
        self._pending_waveform_ids = {
            clip_id
            for clip_id in self._pending_waveform_ids
            if self.model.clip_by_id(clip_id) is not None
        }
        if self.piano_roll.isVisible():
            ready = set(self.piano_roll.visible_clip_ids())
        else:
            ready = set(self._pending_waveform_ids)
        for clip_id in sorted(self._pending_waveform_ids & ready):
            self._start_waveform_worker(self.model.clip_by_id(clip_id))
        self._pending_waveform_ids -= ready

    def _start_waveform_worker(self, clip):
        self._prune_finished_workers()
        worker = ClipWaveformWorker(clip.id, clip.path)
        worker.waveform_ready.connect(self._on_waveform_ready)
        worker.finished.connect(self._prune_finished_workers)
        self._waveform_workers.append(worker)
        worker.start()
        return worker

    def _prune_finished_workers(self):
        still_running = []
        for worker in self._waveform_workers:
            if worker.isRunning():
                still_running.append(worker)
            else:
                worker.deleteLater()
        finished = len(still_running) < len(self._waveform_workers)
        self._waveform_workers = still_running
        if finished:
            self._drop_unused_clip_files()

    def _on_waveform_ready(self, clip_id, waveform, duration):
        worker = self.sender()
        if getattr(worker, "cancelled", False):
            return
        clip = self.model.clip_by_id(clip_id)
        if clip is None:
            return
        measured = getattr(worker, "path", clip.path)
        if measured != clip.path:
            self._queue_waveform(clip)
            self._start_visible_waveforms()
            return
        if not waveform:
            self._unreadable_waveforms.add(self._file_mark(clip.path))
        self.model.set_clip_waveform(clip_id, waveform, duration)
        self.piano_roll.refresh_clip(clip_id)
        self.track_panel.update_status()

    def stop_workers(self, timeout_ms=10000):
        self._tempo_follow_timer.stop()
        self.cancel_waveforms()
        self.cancel_clip_edits()
        for worker in [*self._waveform_workers, *self._clip_edit_workers]:
            if worker.wait(timeout_ms):
                continue
            logging.getLogger(__name__).warning(
                f"Waiting for '{getattr(worker, 'label', 'a waveform')}' "
                "to finish before the editor closes"
            )
            worker.wait()

    def closeEvent(self, event):
        self.stop_workers()
        super().closeEvent(event)

    def wait_for_waveforms(self, timeout_ms=5000):
        for worker in list(self._waveform_workers):
            worker.wait(timeout_ms)
        QApplication.processEvents()

    def mix_content(self):
        self.piano_roll.sync_model_from_scene()
        track_ids = self.track_panel.selected_track_ids()
        note_ids = self.piano_roll._selected_note_ids()
        clip_ids = [
            *self.track_panel.selected_clip_ids(),
            *self.piano_roll._selected_clip_ids(),
        ]
        chosen = bool(track_ids or note_ids or clip_ids)
        tracks, notes, clips = (
            self.model.chosen_mix(track_ids, note_ids, clip_ids)
            if chosen
            else self.model.full_mix()
        )
        midi = self.model.to_pretty_midi(
            tempo=self.piano_roll.tempo, tracks=tracks, notes=notes
        )
        names = [item.name for item in (*tracks, *clips)]
        return midi, [clip.to_dict() for clip in clips], names, chosen

    def get_audio_clips(self):
        self.piano_roll.sync_model_from_scene()
        return self.model.active_clips()

    def get_all_clips(self):
        self.piano_roll.sync_model_from_scene()
        return [clip.to_dict() for clip in self.model.clips]

    def undo(self):
        return self.piano_roll.undo()

    def redo(self):
        return self.piano_roll.redo()

    def select_all(self):
        return self.piano_roll.select_all()

    def delete_selected(self):
        return self.piano_roll.delete_selected()

    def copy_selected(self):
        return self.piano_roll.copy_selected()

    def paste(self):
        return self.piano_roll.paste()

    def duplicate_selected(self):
        return self.piano_roll.duplicate_selected()

    def transpose_selected(self, semitones):
        return self.piano_roll.transpose_selected(semitones)

    def quantize_selected(self, grid_div=None, strength=1.0):
        divisions = grid_div or self.current_grid_divisions()
        return self.piano_roll.quantize_selected(divisions, strength)

    def humanize_selected(self, t=0.01, v=8):
        return self.piano_roll.humanize_selected(t, v)

    def selected_slide_count(self):
        return self.piano_roll.selected_slide_count()

    def remove_slide_selected(self):
        return self.piano_roll.remove_slide_selected()

    def set_snap(self, enabled):
        self.piano_roll.set_snap(enabled)
        if self.btn_snap.isChecked() != bool(enabled):
            self.btn_snap.blockSignals(True)
            self.btn_snap.setChecked(bool(enabled))
            self.btn_snap.blockSignals(False)

    def set_grid(self, name):
        if name not in GRID_RESOLUTIONS:
            return
        self.piano_roll.set_grid_divisions(GRID_RESOLUTIONS[name])
        if self.combo_grid.currentText() != name:
            self.combo_grid.blockSignals(True)
            self.combo_grid.setCurrentText(name)
            self.combo_grid.blockSignals(False)
        self.piano_roll.viewport().update()

    def set_time_signature(self, name):
        if name not in TIME_SIGNATURES:
            name = DEFAULT_TIME_SIGNATURE
        beats = TIME_SIGNATURES[name]
        changed = beats != self.piano_roll.beats_per_bar
        self.piano_roll.set_beats_per_bar(beats)
        if self.combo_time_signature.currentText() != name:
            self.combo_time_signature.blockSignals(True)
            self.combo_time_signature.setCurrentText(name)
            self.combo_time_signature.blockSignals(False)
        if changed:
            self.time_signature_changed.emit(beats)

    def current_grid_divisions(self):
        return GRID_RESOLUTIONS.get(
            self.combo_grid.currentText(), GRID_RESOLUTIONS[DEFAULT_GRID_LABEL]
        )

    def to_project_dict(self):
        self.piano_roll.sync_model_from_scene()
        data = self.model.to_dict()
        self._saved_clip_files |= {clip.path for clip in self.model.clips}
        self._saved_clip_files |= {
            clip.source[0] for clip in self.model.clips if clip.source
        }
        data["snap"] = self.piano_roll.snap_enabled
        data["grid"] = self.combo_grid.currentText()
        data["time_signature"] = self.combo_time_signature.currentText()
        data["current_track_id"] = self.piano_roll.current_track_id
        return data

    def load_project_dict(self, data):
        self.cancel_waveforms()
        self.model.load_state(data or {})
        self.piano_roll.tempo = self.model.tempo
        self.set_snap(bool((data or {}).get("snap", True)))
        self.set_grid((data or {}).get("grid", DEFAULT_GRID_LABEL))
        self.set_time_signature(
            (data or {}).get("time_signature", DEFAULT_TIME_SIGNATURE)
        )
        wanted = (data or {}).get("current_track_id")
        self.piano_roll.current_track_id = (
            wanted
            if wanted in self.model.tracks
            else self.model.first_track_id()
        )
        self.track_panel.active_track_id = self.piano_roll.current_track_id
        self.piano_roll.load_model()
        self.piano_roll.focus_notes()
        self._pending_waveform_ids = set()
        for clip in self.model.clips:
            if os.path.exists(clip.path):
                self._queue_waveform(clip)
        self._start_visible_waveforms()
        self.tempo_changed.emit(float(self.model.tempo))
        self._on_model_changed()

    def toggle_performance_recording(self):
        if self.btn_perf.isChecked():
            self.performance.start()
            try:
                self._perf_port = open_input_port(self.performance)
            except RuntimeError as e:
                self.performance.stop()
                self.btn_perf.setChecked(False)
                QMessageBox.warning(self, "Error", str(e))
            return
        port, self._perf_port = self._perf_port, None
        if port is not None:
            port.close()
        self.performance.stop()
        pm = self.performance.to_pretty_midi(tempo=float(self.piano_roll.tempo))
        if any(inst.notes for inst in pm.instruments):
            self.load_midi_object(pm, replace=False, name_prefix="Performance")

    def _show_loop_controls(self, shown):
        for button in (
            self.btn_layer,
            self.btn_layer_undo,
            self.btn_loop_clear,
        ):
            button.setVisible(shown)
        if hasattr(self, "_toolbar_names"):
            self._fit_toolbar()

    def add_loop_layer(self):
        if self.looper is None or self.recorder is None:
            QMessageBox.information(
                self, "Looper", "Start REC with Loop on first."
            )
            return
        self.looper.arm_record()
        try:
            self.looper.start_output()
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Loop playback failed: {e}")

    def undo_loop_layer(self):
        if self.looper is not None:
            self.looper.undo_layer()

    def clear_loop_layers(self):
        if self.looper is not None:
            self.looper.clear()

    def toggle_recording(self):
        if self.btn_rec.isChecked():
            try:
                sd.query_devices(kind="input")
            except Exception:
                self.btn_rec.setChecked(False)
                QMessageBox.warning(self, "Error", "No input device found.")
                return

            fname = self.vm.recording_filename()
            self.recorder = AudioRecorderThread(
                fname,
                monitoring=self.btn_monitor.isChecked(),
                looper=self.looper if self.btn_loop.isChecked() else None,
            )
            self.recorder.recording_finished.connect(self.on_rec_finished)
            self.recorder.recording_failed.connect(self.on_rec_failed)
            self.live_waveform.clear()
            self.live_waveform.setVisible(True)
            self.recorder.level_ready.connect(self.live_waveform.push_level)
            self.recorder.start()
            self.btn_rec.setText(RECORD_STOP_LABEL)
        else:
            self._stop_recorder()

    def _stop_recorder(self):
        if self.recorder:
            self.recorder.stop()
            self.recorder.wait()
            self.recorder = None
        self.live_waveform.setVisible(False)
        self.btn_rec.setText(RECORD_LABEL)

    def on_rec_failed(self, problem):
        failed = self.sender()
        if failed is None or failed is self.recorder:
            self._stop_recorder()
            self.btn_rec.setChecked(False)
        text = f"Recording stopped: {problem}"
        self.clip_edit_status.emit(text)
        QMessageBox.warning(self, "Recording", text)

    def on_rec_finished(self, path):
        self.recording_saved.emit(path)
        QMessageBox.information(
            self, "Recorded", f"Saved: {os.path.basename(path)}"
        )
