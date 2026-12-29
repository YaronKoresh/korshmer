import sys

import numpy as np
import pytest

from korshmer import acceleration, gpu_process
from korshmer.audio_processing import mdx_vocals, separation_engine
from korshmer.ui.widgets.arranger import timeline

HELPER = """
import sys, time, types
from pathlib import Path
from korshmer import gpu_process
fake = types.ModuleType("fake_job")
def job(audio, arguments, progress):
    progress(0.5, "half")
    if arguments.get("wait"):
        Path(arguments["wait"]).write_text("x")
        time.sleep(60)
    if arguments.get("fail"):
        raise RuntimeError("no memory on the card")
    progress(1.0, "all")
    return audio * 2
fake.job = job
sys.modules["fake_job"] = fake
gpu_process.JOBS = dict.fromkeys(gpu_process.JOBS, ("fake_job", "job"))
sys.exit(gpu_process.work(sys.argv[2]))
"""


@pytest.fixture
def card(monkeypatch, tmp_path):
    script = tmp_path / "helper.py"
    script.write_text(HELPER)
    monkeypatch.setattr(
        "korshmer.acceleration_setup.program_command",
        lambda: [sys.executable, str(script)],
    )
    monkeypatch.setattr(acceleration, "waiting_parts", lambda: ["onnx"])
    monkeypatch.setattr(gpu_process, "_broken", set())


def _ask(told=None, stop=None, **arguments):
    audio = np.ones((2, 5), dtype=np.float32)
    return gpu_process.attempt(
        "vocals", ("onnx",), audio, arguments, told, stop
    )


def test_work_goes_to_a_program_that_uses_the_card(card):
    told = []

    result = _ask(lambda *step: told.append(step))

    assert np.array_equal(result, np.full((2, 5), 2.0))
    assert told == [(0.5, "half"), (1.0, "all")]


def test_the_vocal_model_asks_the_card_first(card):
    mix = np.full((2, 44100), 0.1, dtype=np.float32)
    result = mdx_vocals.separate_vocals(mix, 44100, "unused.onnx")
    assert np.allclose(result, 0.2)


def test_failed_work_is_left_to_the_processor_and_not_tried_again(card):
    assert _ask(fail=True) is gpu_process.MISSING
    assert _ask() is gpu_process.MISSING


def test_a_stop_ends_the_other_program(card, tmp_path):
    from korshmer import acceleration_setup

    started = tmp_path / "started"
    with pytest.raises(InterruptedError):
        _ask(stop=started.is_file, wait=str(started))
    assert acceleration_setup.running == []


def test_no_other_program_starts_when_nothing_waits(monkeypatch):
    monkeypatch.setattr(acceleration, "waiting_parts", lambda: [])
    monkeypatch.setattr(gpu_process, "_run", None)
    assert _ask() is gpu_process.MISSING


def test_every_kind_of_work_can_be_found():
    from importlib import import_module

    for module, name in gpu_process.JOBS.values():
        assert callable(getattr(import_module(module), name))
    assert callable(separation_engine.stem_job)


def test_the_progress_line_tells_when_the_card_works():
    on_card = timeline.split_stage(mdx_vocals.VOCALS_ON_CARD_TEXT)
    assert on_card == timeline.CLIP_SPLIT_ON_CARD_STAGE
    assert timeline.split_stage("other") == timeline.CLIP_SPLIT_STAGE
