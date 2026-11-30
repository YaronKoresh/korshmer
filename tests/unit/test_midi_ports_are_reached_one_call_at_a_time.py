import sys
import threading
import time
import types

import pytest

from korshmer.midi.controller_mapping import list_input_device_names
from korshmer.midi.controller_output import open_midi_output
from korshmer.midi.performance_recorder import (
    PerformanceRecorder,
    open_input_port,
)

THREADS = 8
CALLS = 5


class _Port:
    def send(self, message):
        pass

    def close(self):
        pass


@pytest.fixture
def fake_mido(monkeypatch):
    state = {"inside": 0, "most": 0}
    guard = threading.Lock()

    def busy(result):
        def call(*args, **kwargs):
            with guard:
                state["inside"] += 1
                state["most"] = max(state["most"], state["inside"])
            time.sleep(0.002)
            with guard:
                state["inside"] -= 1
            return result() if callable(result) else result

        return call

    module = types.ModuleType("mido")
    module.get_input_names = busy(["Keys"])
    module.get_output_names = busy(["Keys"])
    module.open_input = busy(_Port)
    module.open_output = busy(_Port)
    module.Message = dict
    monkeypatch.setitem(sys.modules, "mido", module)
    return state


def _together(*jobs):
    def repeat(job):
        for _ in range(CALLS):
            job()

    threads = [
        threading.Thread(target=repeat, args=(jobs[i % len(jobs)],))
        for i in range(THREADS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_device_listings_from_many_threads_never_overlap(fake_mido):
    _together(list_input_device_names)

    assert fake_mido["most"] == 1


def test_listing_opening_and_recording_ports_never_overlap(fake_mido):
    _together(
        list_input_device_names,
        lambda: open_midi_output("Keys"),
        lambda: open_input_port(PerformanceRecorder(), "Keys"),
    )

    assert fake_mido["most"] == 1
    assert list_input_device_names() == ["Keys"]
