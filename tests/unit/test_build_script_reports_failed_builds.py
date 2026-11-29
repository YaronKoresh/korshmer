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
    monkeypatch.setattr(build_all, "build_pyinstaller", lambda **kw: False)
    assert exit_code(build_all, monkeypatch, "--pyinstaller") == 1


def test_a_failed_wheel_build_ends_with_an_error_code(build_all, monkeypatch):
    monkeypatch.setattr(build_all, "build_wheel", lambda: False)
    assert exit_code(build_all, monkeypatch, "--wheel") == 1


def test_a_successful_build_ends_normally_as_a_safeguard(
    build_all, monkeypatch
):
    monkeypatch.setattr(build_all, "build_wheel", lambda: True)
    monkeypatch.setattr(build_all, "build_pyinstaller", lambda **kw: True)
    assert exit_code(build_all, monkeypatch, "--wheel", "--pyinstaller") == 0


def test_the_pyinstaller_build_makes_a_folder_unless_one_file_is_asked_for(
    build_all,
):
    command = build_all.pyinstaller_command("korshmer")
    assert "--noconfirm" in command and "--onedir" in command
    assert "--onefile" not in command
    assert command[-1] == "src/korshmer/__main__.py"
    single = build_all.pyinstaller_command("korshmer", onefile=True)
    assert "--onefile" in single and "--onedir" not in single


def test_the_pyinstaller_build_leaves_out_what_the_program_never_loads(
    build_all,
):
    command = build_all.pyinstaller_command("korshmer")
    pairs = set(zip(command, command[1:], strict=False))
    for module in ("torch._inductor", "triton", "numba.cuda", "pytest"):
        assert ("--exclude-module", module) in pairs
    assert ("--hidden-import", "numba._devicearray") in pairs
    for module in build_all.PYINSTALLER_EXCLUDES:
        assert not any(
            module == kept or kept.startswith(module + ".")
            for kept in build_all.PYINSTALLER_HIDDEN
        )


def test_the_pyinstaller_build_takes_in_the_modules_and_data_loaded_by_name(
    build_all,
):
    for onefile in (False, True):
        command = build_all.pyinstaller_command("korshmer", onefile=onefile)
        pairs = set(zip(command, command[1:], strict=False))
        for package in ("korshmer", "demucs"):
            assert ("--collect-submodules", package) in pairs
        for package in (
            "basic_pitch",
            "demucs",
            "librosa",
            "sklearn.utils._repr_html",
        ):
            assert ("--collect-data", package) in pairs
        for package in build_all.PYINSTALLER_MODULES:
            assert package not in build_all.PYINSTALLER_EXCLUDES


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


@pytest.mark.parametrize("onefile", [False, True])
def test_a_built_program_gets_the_sounds_and_models_in_its_own_folder(
    build_all, monkeypatch, onefile
):
    copied = []
    monkeypatch.setattr(
        build_all.subprocess,
        "run",
        lambda *a, **k: build_all.subprocess.CompletedProcess(a, 0),
    )
    monkeypatch.setattr(
        build_all, "copy_beside_executable", lambda *a: copied.append(a)
    )
    assert build_all.build_pyinstaller("app", onefile=onefile) is True
    expected = build_all.executable_path("app", onefile=onefile).parent
    assert copied == [(expected,)]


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


def test_a_folder_build_keeps_the_program_inside_its_own_folder(build_all):
    folder = build_all.executable_path("app", "Windows")
    single = build_all.executable_path("app", "Windows", onefile=True)
    assert folder.parent.name == "app" and folder.name == "app.exe"
    assert single.parent.name == "dist" and single.name == "app.exe"


def test_the_onefile_choice_reaches_the_build_and_the_signing(
    build_all, monkeypatch
):
    seen = []
    monkeypatch.setattr(
        build_all,
        "build_pyinstaller",
        lambda onefile=False: seen.append(("build", onefile)) or True,
    )
    monkeypatch.setattr(
        build_all,
        "sign_executable",
        lambda path: seen.append(("sign", path)) or True,
    )
    flags = ("--pyinstaller", "--onefile", "--sign")
    assert exit_code(build_all, monkeypatch, *flags) == 0
    assert seen[0] == ("build", True)
    assert seen[1] == ("sign", build_all.executable_path(onefile=True))
    seen.clear()
    assert exit_code(build_all, monkeypatch, "--pyinstaller") == 0
    assert seen == [("build", False)]
    assert exit_code(build_all, monkeypatch, "--onefile") == 2
