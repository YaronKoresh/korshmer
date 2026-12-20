import os
import sys
import threading
import time

import pytest
from PySide6.QtWidgets import QApplication

from korshmer.ui.widgets.arranger import timeline as timeline_module
from korshmer.ui.widgets.arranger.timeline import ArrangerTimeline


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


def test_a_file_still_in_use_is_removed_at_the_next_chance(
    qapp, tmp_path, monkeypatch
):
    timeline = ArrangerTimeline()
    unused = tmp_path / "voice_improved.wav"
    unused.write_bytes(b"sound")
    timeline._clip_edit_files.add(str(unused))
    remove = os.remove
    busy = [True]

    def remove_unless_busy(path):
        if busy[0]:
            raise PermissionError(32, "used by another process", path)
        remove(path)

    monkeypatch.setattr(timeline_module.os, "remove", remove_unless_busy)

    timeline._drop_unused_clip_files()
    kept_while_busy = unused.exists()
    busy[0] = False
    timeline._drop_unused_clip_files()

    assert kept_while_busy
    assert not unused.exists()
    assert str(unused) not in timeline._clip_edit_files
    timeline.close()


def test_a_file_that_is_already_gone_is_forgotten(qapp, tmp_path):
    timeline = ArrangerTimeline()
    gone = str(tmp_path / "gone.wav")
    timeline._clip_edit_files.add(gone)

    timeline._drop_unused_clip_files()

    assert gone not in timeline._clip_edit_files
    timeline.close()


def test_a_file_whose_waveform_is_being_read_is_removed_after_the_read(
    qapp, tmp_path, monkeypatch
):
    timeline = ArrangerTimeline()
    unused = tmp_path / "voice_improved.wav"
    unused.write_bytes(b"sound")
    timeline._clip_edit_files.add(str(unused))
    reading = threading.Event()
    held = []

    def slow_read(path, points):
        held.append(path)
        reading.set()
        time.sleep(0.3)
        held.remove(path)
        return [], 0.0

    monkeypatch.setattr(timeline_module, "compute_clip_waveform", slow_read)
    remove = os.remove

    def remove_unless_open(path):
        if path in held:
            raise PermissionError(32, "used by another process", path)
        remove(path)

    monkeypatch.setattr(timeline_module.os, "remove", remove_unless_open)
    worker = timeline_module.ClipWaveformWorker(1, str(unused))
    timeline._waveform_workers.append(worker)
    worker.start()
    assert reading.wait(5)

    timeline._drop_unused_clip_files()

    assert not unused.exists()
    timeline.close()
