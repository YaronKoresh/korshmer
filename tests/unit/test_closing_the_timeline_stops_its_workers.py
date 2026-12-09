import sys
import threading

import numpy as np
import soundfile as sf
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from korshmer.ui.widgets.arranger import timeline as timeline_module
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline


def _wav(tmp_path):
    path = tmp_path / "clip.wav"
    sf.write(str(path), np.zeros(4410, np.float32), 44100)
    return str(path)


def _slow_waveforms(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow(path, points=512):
        started.set()
        release.wait(2.0)
        return [0.0] * points, 0.1

    monkeypatch.setattr(timeline_module, "compute_clip_waveform", slow)
    return started, release


def test_closing_the_timeline_waits_for_a_waveform_still_loading(
    tmp_path, monkeypatch
):
    app = QApplication.instance() or QApplication(sys.argv)
    started, release = _slow_waveforms(monkeypatch)
    arranger = ArrangerTimeline()
    arranger.show()
    arranger.add_audio_clip(_wav(tmp_path), start_sec=0.0, name="Clip")
    assert started.wait(2.0)
    workers = list(arranger._waveform_workers)
    assert any(worker.isRunning() for worker in workers)

    threading.Timer(0.2, release.set).start()
    arranger.close()

    assert not any(worker.isRunning() for worker in workers)
    assert all(worker.cancelled for worker in workers)
    arranger.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_stop_workers_asks_running_clip_edits_to_stop(tmp_path, monkeypatch):
    QApplication.instance() or QApplication(sys.argv)
    arranger = ArrangerTimeline()
    asked = []

    class Edit:
        def requestInterruption(self):
            asked.append("stop")

        def wait(self, timeout_ms):
            asked.append("wait")
            return True

    arranger._clip_edit_workers = [Edit()]
    arranger.stop_workers()

    assert asked == ["stop", "wait"]
    arranger._clip_edit_workers = []


def test_closing_waits_for_a_tempo_measurement_slower_than_the_timeout(
    tmp_path, monkeypatch
):
    from korshmer.audio_processing import clip_polish

    app = QApplication.instance() or QApplication(sys.argv)
    started = threading.Event()

    def slow(_path):
        started.set()
        threading.Event().wait(0.5)
        return 90.0

    monkeypatch.setattr(clip_polish, "clip_file_tempo", slow)
    arranger = ArrangerTimeline()
    arranger.add_audio_clip(_wav(tmp_path), 0.0, find_tempo=True)
    assert started.wait(2.0)
    workers = list(arranger._clip_edit_workers)

    arranger.stop_workers(timeout_ms=10)

    assert workers and not any(worker.isRunning() for worker in workers)
    arranger.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_closing_stops_a_tempo_follow_still_waiting_to_start():
    QApplication.instance() or QApplication(sys.argv)
    arranger = ArrangerTimeline()
    arranger._tempo_follow_timer.start()

    arranger.stop_workers()

    assert not arranger._tempo_follow_timer.isActive()


def test_deleting_the_window_around_the_editor_leaves_clip_work_to_finish(
    tmp_path, monkeypatch
):
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    app = QApplication.instance() or QApplication(sys.argv)
    started = threading.Event()
    release = threading.Event()

    def slow(report, cancelled):
        started.set()
        release.wait(2.0)
        return {"made": []}

    window = QWidget()
    arranger = ArrangerTimeline()
    QVBoxLayout(window).addWidget(arranger)
    clip = arranger.add_audio_clip(_wav(tmp_path), 0.0)
    worker = arranger._start_clip_edit(clip.id, "Slow work", (), slow)
    assert started.wait(2.0)

    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    release.set()

    assert worker.wait(5000)
    app.processEvents()
    timeline_module.wait_for_unfinished_threads()
    assert not worker.isRunning()
