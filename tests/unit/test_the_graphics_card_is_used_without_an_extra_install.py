import hashlib
import io
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

from korshmer import __main__ as app, acceleration, acceleration_setup as setup
from korshmer.audio_processing import mdx_vocals
from korshmer.processing import device

PYTHON = f"cp{sys.version_info[0]}{sys.version_info[1]}"


def _link(version, build="", python=PYTHON, system="win_amd64", digest="a"):
    name = f"pack-{version}{build}-{python}-{python}-{system}.whl"
    return f'<a href="https://host/{name}#sha256={digest * 64}" x="y">z</a>'


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(acceleration, "installed_version", lambda _p: "2.0+cpu")
    monkeypatch.setitem(acceleration.PARTS, "torch", ("gpu_pack",))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(acceleration, "_in_use", set())
    yield acceleration.gpu_folder()
    sys.modules.pop("gpu_pack", None)


def _served(monkeypatch, broken=False):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("gpu_pack/__init__.py", "KIND = 'gpu'\n")
    data = packed.getvalue()
    digest = "0" * 64 if broken else hashlib.sha256(data).hexdigest()

    def opened(_request, timeout):
        reply = io.BytesIO(data)
        reply.headers = {"Content-Length": str(len(data))}
        return reply

    monkeypatch.setattr(setup.urllib.request, "urlopen", opened)
    monkeypatch.setattr(
        setup.shutil,
        "disk_usage",
        lambda _path: types.SimpleNamespace(free=2**40),
    )
    monkeypatch.setattr(
        setup,
        "WHEELS",
        {"torch": lambda: [((2, n), f"https://x/{n}", digest) for n in (2, 1)]},
    )
    monkeypatch.delitem(acceleration.PARTS, "onnx")


def test_the_download_is_checked_and_then_used_at_once(monkeypatch, folder):
    _served(monkeypatch)
    monkeypatch.setattr(setup, "_works", lambda _part, _folder: True)
    texts = []

    assert setup.set_up(texts.append) == ["torch"]

    import gpu_pack

    assert gpu_pack.KIND == "gpu"
    assert Path(gpu_pack.__file__).is_relative_to(folder)
    assert texts == [setup.LOADING_TEXT.format(done=100), setup.READY_TEXT]
    assert [f.name for f in folder.iterdir()] == [
        acceleration.part_folder("torch").name
    ]
    assert setup.missing_parts() == {}


def test_a_package_in_use_waits_for_the_next_work(monkeypatch, folder):
    _served(monkeypatch)
    monkeypatch.setattr(setup, "_works", lambda _part, _folder: True)
    monkeypatch.setitem(sys.modules, "gpu_pack", types.ModuleType("gpu_pack"))
    texts = []

    setup.set_up(texts.append)

    assert texts[-1] == setup.READY_TEXT
    assert acceleration.waiting_parts() == ["torch"]


def test_a_card_that_fails_the_check_is_not_tried_at_every_start(
    monkeypatch, folder
):
    _served(monkeypatch)
    tried = []
    monkeypatch.setattr(setup, "_works", lambda *a: tried.append(a) and False)

    assert setup.set_up(lambda _text: None) == []

    assert len(tried) == 2
    assert acceleration.activate() == []
    assert setup.missing_parts() == {}


def test_a_damaged_download_is_dropped_and_tried_again_later(
    monkeypatch, folder
):
    _served(monkeypatch, broken=True)

    assert setup.set_up(lambda _text: None) == []

    assert list(setup.missing_parts()) == ["torch"]
    assert acceleration.activate() == []


def test_the_newest_fitting_package_that_stands_alone_is_picked(monkeypatch):
    page = "\n".join(
        [
            _link("2.9.1", "%2Bcu132", digest="b"),
            _link("2.14.0", "%2Bcu132", digest="c"),
            _link("2.16.0", "%2Bcu132", digest="f"),
            _link("2.17.0", "%2Bcu132", python="cp39", digest="d"),
            _link("2.18.0", "%2Bcu132", system="linux_x86_64", digest="e"),
        ]
    )

    def served(url):
        if not url.endswith(".metadata"):
            return page
        system = "Windows" if "2.16.0" in url else "Linux"
        return f'Requires-Dist: cuda-toolkit; platform_system == "{system}"'

    monkeypatch.setattr(setup, "_page", served)

    version, link, digest = setup.newest_wheel("https://x/torch/")

    assert version == (2, 14, 0)
    assert "2.14.0" in link and digest == "c" * 64
    monkeypatch.setattr(setup, "_page", lambda _url: "nothing")
    assert setup.newest_wheel("https://x/torch/") is None


def test_one_package_of_every_cuda_generation_is_tried(monkeypatch):
    versions = {"cu132": (2, 14), "cu130": (2, 15), "cu128": (2, 11)}
    versions["cu126"] = (2, 14)
    monkeypatch.setattr(setup, "cuda_driver", lambda: (13, 2))
    monkeypatch.setattr(setup, "_page", lambda _url: " ".join(versions))
    monkeypatch.setattr(
        setup, "newest_wheel", lambda url: (versions[url.split("/")[-3]], url)
    )
    monkeypatch.setattr(acceleration, "installed_version", lambda _p: None)

    found = [url.split("/")[-3] for _version, url in setup._torch_wheels()]

    assert found == ["cu130", "cu126"]


@pytest.mark.parametrize(
    ("output", "power", "driver", "builds"),
    [
        ("CUDA Version: 13.3", "8.6", (13, 3), [(13, 2), (12, 6), (11, 8)]),
        ("CUDA Version: 13.3", "6.1", (12, 9), [(12, 6), (11, 8)]),
        ("CUDA UMD Version: 12.6", "", (12, 6), [(12, 6), (11, 8)]),
        ("no card", "", None, None),
    ],
)
def test_the_build_follows_the_driver_and_the_card(
    monkeypatch, output, power, driver, builds
):
    monkeypatch.setattr(
        setup,
        "_run",
        lambda command, _time: (0, output if len(command) == 1 else power),
    )
    page = "cu118 cu126 cu132 cu135 cu92 cu117 cpu rocm7.2"

    assert setup.cuda_driver() == driver
    if driver:
        assert setup.cuda_builds(driver, page) == builds


def test_a_computer_without_the_tool_of_the_card_has_no_driver(monkeypatch):
    def missing(*_args):
        raise FileNotFoundError

    monkeypatch.setattr(setup, "_run", missing)

    assert setup.cuda_driver() is None


def test_a_built_program_checks_the_card_by_starting_itself(monkeypatch):
    assert setup.program_command() == [sys.executable, "-m", "korshmer"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert setup.program_command() == [sys.executable]
    monkeypatch.setitem(setup.CHECKS, "torch", lambda: False)

    with pytest.raises(SystemExit) as stopped:
        app.main([setup.CHECK_OPTION, "torch"])

    assert stopped.value.code == 1


def test_work_that_fails_on_the_card_is_done_on_the_processor(monkeypatch):
    manager = types.SimpleNamespace(select_device=lambda: "cuda")
    monkeypatch.setattr(device, "get_device_manager", lambda: manager)
    used = []

    def work(name):
        used.append(name)
        if name == "cuda":
            raise RuntimeError("out of memory")
        return "done"

    assert device.run_on_best_device(work) == "done"
    assert used == ["cuda", "cpu"]


def test_the_vocal_model_goes_on_without_the_card(monkeypatch):
    monkeypatch.setattr(
        mdx_vocals,
        "_default_providers",
        lambda: [mdx_vocals.DIRECTML, mdx_vocals.CPU_PROVIDER],
    )
    monkeypatch.setattr(mdx_vocals, "_open_session", lambda _m, p: p)

    def demix(mix, session, *_rest):
        if session != [mdx_vocals.CPU_PROVIDER]:
            raise RuntimeError("the card is gone")
        return mix

    monkeypatch.setattr(mdx_vocals, "_demix", demix)
    mix = np.ones((2, 100), dtype=np.float32) * 0.5

    vocals = mdx_vocals.separate_vocals(mix, 44100, "model.onnx")

    assert np.allclose(vocals, mix)


def test_a_built_program_gets_the_whole_python_library(
    monkeypatch, folder, tmp_path
):
    script = Path(__file__).resolve().parents[2] / "scripts"
    built = tmp_path / "built"
    subprocess.run(
        [sys.executable, script / "python_library.py", built], check=True
    )
    library = built / "pylib"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(acceleration, "PYTHON_LIBRARY", library)
    ready = acceleration.part_folder("torch")
    ready.mkdir(parents=True)
    (ready / acceleration.READY_FILE).write_text("yes")

    assert "torch" in acceleration.activate()

    assert sys.path[-1] == str(library)
    assert (library / "wave.py").is_file()
    assert (library / "typing_extensions.py").is_file()
    assert not (library / "site-packages").exists()
