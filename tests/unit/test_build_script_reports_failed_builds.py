import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_all.py"


@pytest.fixture
def build_all():
    spec = importlib.util.spec_from_file_location("build_all_failures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exit_code(build_all, monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["build_all.py", *flags])
    try:
        build_all.main()
    except SystemExit as stopped:
        return stopped.code
    return 0


def test_a_failed_executable_build_ends_with_an_error_code(
    build_all, monkeypatch
):
    monkeypatch.setattr(build_all, "build_pyinstaller", lambda: False)
    assert exit_code(build_all, monkeypatch, "--pyinstaller") == 1


def test_a_failed_wheel_build_ends_with_an_error_code(build_all, monkeypatch):
    monkeypatch.setattr(build_all, "build_wheel", lambda: False)
    assert exit_code(build_all, monkeypatch, "--wheel") == 1


def test_a_successful_build_ends_normally_as_a_safeguard(
    build_all, monkeypatch
):
    monkeypatch.setattr(build_all, "build_wheel", lambda: True)
    monkeypatch.setattr(build_all, "build_pyinstaller", lambda: True)
    assert exit_code(build_all, monkeypatch, "--wheel", "--pyinstaller") == 0


def test_the_pyinstaller_build_takes_in_the_modules_and_data_loaded_by_name(
    build_all,
):
    command = build_all.pyinstaller_command("korshmer")
    pairs = set(zip(command, command[1:], strict=False))
    for package in ("korshmer", "demucs"):
        assert ("--collect-submodules", package) in pairs
    for package in ("basic_pitch", "demucs", "sklearn.utils._repr_html"):
        assert ("--collect-data", package) in pairs
    assert "--noconfirm" in command and "--onefile" in command
    assert command[-1] == "src/korshmer/__main__.py"


def test_the_sounds_and_models_are_put_beside_the_program(build_all, tmp_path):
    root = tmp_path / "repo"
    (root / "fluidsynth").mkdir(parents=True)
    (root / "fluidsynth" / "soundfont.sf3").write_bytes(b"sf3")
    dist = tmp_path / "dist"
    dist.mkdir()
    assert build_all.copy_beside_executable(dist, root) == ["fluidsynth"]
    assert (dist / "fluidsynth" / "soundfont.sf3").read_bytes() == b"sf3"
    (root / "models").mkdir()
    (root / "models" / "vocals.onnx").write_bytes(b"onnx")
    assert build_all.copy_beside_executable(dist, root) == [
        "fluidsynth",
        "models",
    ]
    assert (dist / "models" / "vocals.onnx").is_file()


def test_a_failed_pyinstaller_run_copies_nothing(build_all, monkeypatch):
    copied = []
    monkeypatch.setattr(
        build_all.subprocess,
        "run",
        lambda *a, **k: build_all.subprocess.CompletedProcess(a, 1),
    )
    monkeypatch.setattr(
        build_all, "copy_beside_executable", lambda *a: copied.append(a)
    )
    assert build_all.build_pyinstaller() is False
    assert copied == []
