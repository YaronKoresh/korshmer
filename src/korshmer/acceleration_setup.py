import atexit
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from importlib import import_module

import psutil

from korshmer import acceleration
from korshmer.acceleration import BUILT

_logger = logging.getLogger(__name__)

TORCH_INDEX = "https://download.pytorch.org/whl/"
PYPI_INDEX = "https://pypi.org/simple/"
ONNX_PACKAGE = "onnxruntime-directml"
CHECK_OPTION = "--check-gpu"
SYSTEM = "win_amd64"
PAGE_TIMEOUT_S = 30
ASK_TIMEOUT_S = 30
CHECK_TIMEOUT_S = 600
OLDEST_CUDA = (11, 8)
NEWEST_CUDA_12 = (12, 9)
OLDEST_CARD_OF_CUDA_13 = 7.5
BLOCK_BYTES = 1024 * 1024
FREE_BYTES = {"torch": 8 * 1024**3, "onnx": 1024**3}
FAILED_FILE = "failed.txt"
LOADING_TEXT = "Setting up GPU acceleration: {done}%"
READY_TEXT = "GPU acceleration is ready and is used from now on"
RESTART_TEXT = "GPU acceleration is ready: restart KORSHMER to use it"

_running: list[subprocess.Popen] = []


def _run(command, timeout, folder=None):
    env = dict(os.environ)
    if folder is not None:
        env[acceleration.CHECK_FOLDER_VARIABLE] = str(folder)
    process = subprocess.Popen(
        command,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    _running.append(process)
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        output, _ = process.communicate()
    finally:
        _running.remove(process)
    return process.returncode, output or ""


@atexit.register
def stop_running():
    for process in list(_running):
        process.kill()


def cuda_driver():
    try:
        code, output = _run(["nvidia-smi"], ASK_TIMEOUT_S)
        _code, power = _run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            ASK_TIMEOUT_S,
        )
    except OSError:
        return None
    found = re.search(r"CUDA (?:\w+ )?Version\s*:\s*(\d+)\.(\d+)", output)
    if code != 0 or found is None:
        return None
    driver = int(found[1]), int(found[2])
    cards = [float(card) for card in re.findall(r"^\d+\.\d+", power, re.M)]
    if cards and max(cards) < OLDEST_CARD_OF_CUDA_13:
        return min(driver, NEWEST_CUDA_12)
    return driver


def cuda_builds(driver, page):
    builds = {
        (int(major), int(minor))
        for major, minor in re.findall(r"\bcu(\d\d)(\d)\b", page)
    }
    usable = (b for b in builds if OLDEST_CUDA <= b <= driver)
    return sorted(usable, reverse=True)


def _page(url):
    request = urllib.request.Request(url, headers={"User-Agent": "korshmer"})
    with urllib.request.urlopen(request, timeout=PAGE_TIMEOUT_S) as reply:
        return reply.read().decode("utf-8", "replace")


def _stands_alone(link):
    needs = re.findall(
        r"^Requires-Dist: (?:cuda|nvidia)-.*$", _page(f"{link}.metadata"), re.M
    )
    return all('"Linux"' in need for need in needs)


def newest_wheel(source):
    python = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    pattern = (
        rf'href="([^"#]+-(\d+(?:\.\d+)+)(?:%2B\w+|\+\w+)?'
        rf'-{python}-{python}-{SYSTEM}\.whl)#sha256=([0-9a-f]{{64}})"'
    )
    found = [
        (tuple(map(int, version.split("."))), link, digest)
        for link, version, digest in re.findall(pattern, _page(source))
    ]
    for version, link, digest in sorted(found, reverse=True):
        url = urllib.parse.urljoin(source, link)
        if _stands_alone(url):
            return version, url, digest
    return None


def _torch_wheels():
    if "+cu" in (acceleration.installed_version("torch") or ""):
        return []
    driver = cuda_driver()
    if driver is None:
        return []
    newest = {}
    for major, minor in cuda_builds(driver, _page(TORCH_INDEX)):
        wheel = newest_wheel(f"{TORCH_INDEX}cu{major}{minor}/torch/")
        if wheel and wheel[0] > newest.get(major, ((),))[0]:
            newest[major] = wheel
    return list(newest.values())


def _onnx_wheels():
    for package in (ONNX_PACKAGE, "onnxruntime-gpu"):
        if acceleration.installed_version(package) is not None:
            return []
    wheel = newest_wheel(f"{PYPI_INDEX}{ONNX_PACKAGE}/")
    return [wheel] if wheel else []


WHEELS = {"torch": _torch_wheels, "onnx": _onnx_wheels}


def _download(url, digest, path, on_status):
    seen = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "korshmer"})
    with (
        urllib.request.urlopen(request, timeout=PAGE_TIMEOUT_S) as reply,
        open(path, "wb") as file,
    ):
        total = int(reply.headers.get("Content-Length") or 0)
        done, shown = 0, None
        while block := reply.read(BLOCK_BYTES):
            file.write(block)
            seen.update(block)
            done += len(block)
            percent = min(100, 100 * done // total) if total else 0
            if percent != shown:
                shown = percent
                on_status(LOADING_TEXT.format(done=percent))
    if seen.hexdigest() != digest:
        raise OSError(f"{url} did not arrive whole")


def _fetch(url, digest, folder, on_status):
    folder.mkdir(parents=True)
    packed = folder / "package.zip"
    _download(url, digest, packed, on_status)
    with zipfile.ZipFile(packed) as archive:
        archive.extractall(folder)
    packed.unlink()


def program_command():
    if "__compiled__" in globals():
        return [os.path.abspath(sys.argv[0])]
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, "-m", "korshmer"]


def _works(part, folder):
    command = [*program_command(), CHECK_OPTION, part]
    code, output = _run(command, CHECK_TIMEOUT_S, folder)
    if code != 0:
        _logger.info(f"GPU check of {part} failed: {output.strip()[-300:]}")
    return code == 0


def _check_torch():
    import torch

    import_module("torchaudio")

    sound = torch.randn(2, 65536, device="cuda")
    window = torch.hann_window(4096, device="cuda")
    spectrum = torch.stft(sound, 4096, window=window, return_complex=True)
    layer = torch.nn.Conv1d(2, 8, 9).cuda()
    return bool(
        torch.isfinite(spectrum.abs()).all()
        and torch.isfinite(layer(sound)).all()
    )


def _check_onnx():
    import numpy as np
    import onnxruntime

    from korshmer.audio_processing.mdx_vocals import DIRECTML
    from korshmer.lazy_imports import _onnx_model_path

    session = onnxruntime.InferenceSession(
        str(_onnx_model_path()), providers=[DIRECTML]
    )
    if session.get_providers()[0] != DIRECTML[0]:
        return False
    name = session.get_inputs()[0].name
    silence = np.zeros((1, 43844, 1), dtype=np.float32)
    return all(np.isfinite(x).all() for x in session.run(None, {name: silence}))


CHECKS = {"torch": _check_torch, "onnx": _check_onnx}


def check(part):
    return 0 if CHECKS[part]() else 1


def _remove_leftovers(target):
    kind, _dash, version = target.name.rpartition("-")
    for folder in target.parent.glob(f"{kind}-*"):
        name, _dot, owner = folder.name.partition(".pid")
        if owner.isdigit():
            if psutil.pid_exists(int(owner)):
                continue
        elif name == target.name or BUILT in (version, name.rsplit("-")[-1]):
            continue
        shutil.rmtree(folder, ignore_errors=True)


def _set_up_part(part, target, on_status):
    wheels = WHEELS[part]()
    staged = target.with_name(f"{target.name}.pid{os.getpid()}")
    try:
        for _version, url, digest in wheels:
            shutil.rmtree(staged, ignore_errors=True)
            _fetch(url, digest, staged, on_status)
            if _works(part, staged):
                (staged / acceleration.READY_FILE).write_text(url)
                shutil.rmtree(target, ignore_errors=True)
                staged.rename(target)
                _remove_leftovers(target)
                return True
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    if wheels:
        target.mkdir(parents=True, exist_ok=True)
        (target / FAILED_FILE).write_text(part)
    return False


def missing_parts():
    if sys.platform != "win32":
        return {}
    targets = {p: acceleration.part_folder(p) for p in acceleration.PARTS}
    return {
        part: target
        for part, target in targets.items()
        if not acceleration.is_ready(target)
        and not (target / FAILED_FILE).exists()
    }


def set_up(on_status=print):
    added = []
    for part, target in missing_parts().items():
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(target.parent).free
            if free < FREE_BYTES[part]:
                _logger.warning(f"No disk space for GPU support of {part}")
                continue
            if _set_up_part(part, target, on_status):
                added.append(part)
        except OSError as exc:
            _logger.warning(f"GPU support of {part} was not set up: {exc}")
    if added:
        now = acceleration.activate()
        everything = set(added) <= set(now)
        on_status(READY_TEXT if everything else RESTART_TEXT)
    return added


if __name__ == "__main__":
    set_up()
