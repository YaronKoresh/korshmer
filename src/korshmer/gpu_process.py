import json
import logging
import shutil
import subprocess
import tempfile
import time
from importlib import import_module
from pathlib import Path

import numpy as np

from korshmer import acceleration

_logger = logging.getLogger(__name__)

WORK_OPTION = "--gpu-work"
JOB_FILE = "job.json"
INPUT_FILE = "input.npy"
RESULT_FILE = "result.npy"
PROGRESS_FILE = "progress.txt"
LOG_FILE = "log.txt"
ASK_EVERY_S = 0.1
LOG_TAIL = 500
MISSING = object()
JOBS = {
    "vocals": ("korshmer.audio_processing.mdx_vocals", "vocals_job"),
    "stem": ("korshmer.audio_processing.separation_engine", "stem_job"),
    "demucs": ("korshmer.audio_processing.core_analysis", "demucs_job"),
}

_broken: set[str] = set()


def _told(folder, seen, progress):
    path = folder / PROGRESS_FILE
    if progress is None or not path.is_file():
        return seen
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    for line in lines[seen:]:
        fraction, text = json.loads(line)
        progress(fraction, text)
    return max(seen, len(lines))


def _wait(process, folder, progress, should_stop):
    seen = 0
    while process.poll() is None:
        if should_stop is not None and should_stop():
            raise InterruptedError("Stopped by user")
        seen = _told(folder, seen, progress)
        time.sleep(ASK_EVERY_S)
    _told(folder, seen, progress)
    return process.returncode


def _run(folder, progress, should_stop):
    from korshmer import acceleration_setup

    with open(folder / LOG_FILE, "wb") as log:
        process = subprocess.Popen(
            [
                *acceleration_setup.program_command(),
                WORK_OPTION,
                str(folder),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        acceleration_setup.running.append(process)
        try:
            return _wait(process, folder, progress, should_stop)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            acceleration_setup.running.remove(process)


def attempt(job, parts, audio, arguments, progress=None, should_stop=None):
    waiting = set(parts) & set(acceleration.waiting_parts())
    if not waiting or job in _broken:
        return MISSING
    folder = Path(tempfile.mkdtemp(prefix="korshmer-gpu-"))
    try:
        np.save(folder / INPUT_FILE, np.asarray(audio, dtype=np.float32))
        (folder / JOB_FILE).write_text(json.dumps([job, arguments]))
        code = _run(folder, progress, should_stop)
        if code == 0:
            return np.load(folder / RESULT_FILE)
        output = (folder / LOG_FILE).read_text("utf-8", "replace")
        _logger.warning(f"GPU work ended with {code}: {output[-LOG_TAIL:]}")
    except InterruptedError:
        raise
    except (OSError, ValueError) as exc:
        _logger.warning(f"GPU work was not done: {exc}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    _broken.add(job)
    return MISSING


def work(folder):
    from korshmer.patches import (
        _apply_demucs_patches,
        _apply_torchaudio_patches,
    )

    folder = Path(folder)
    job, arguments = json.loads((folder / JOB_FILE).read_text())
    _apply_torchaudio_patches()
    _apply_demucs_patches()

    def progress(fraction, text):
        with open(folder / PROGRESS_FILE, "a", encoding="utf-8") as file:
            file.write(json.dumps([fraction, text]) + "\n")

    module, name = JOBS[job]
    done = getattr(import_module(module), name)(
        np.load(folder / INPUT_FILE), arguments, progress
    )
    np.save(folder / RESULT_FILE, [] if done is None else done)
    return 0
