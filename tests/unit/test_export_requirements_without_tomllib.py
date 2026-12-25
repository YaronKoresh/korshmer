import importlib.util
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "export_requirements.py"
)


def _script():
    spec = importlib.util.spec_from_file_location("export_requirements", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_requirements_are_listed_without_tomllib(monkeypatch, tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "[project]\n"
        'name = "demo"\n'
        "dependencies = [\n"
        '    "numpy>=1.24.0",\n'
        '    "lib @ git+https://example.com/lib.git",\n'
        "    \"pywin32; sys_platform == 'win32'\",\n"
        "]\n\n"
        "[project.optional-dependencies]\n"
        'test = ["pytest"]\n',
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "tomllib", None)
    script = _script()
    assert script.runtime_requirements(pyproject) == [
        "numpy>=1.24.0",
        "pywin32; sys_platform == 'win32'",
    ]


def test_requirements_match_with_and_without_tomllib(monkeypatch):
    pyproject = SCRIPT.parents[1] / "pyproject.toml"
    expected = _script().runtime_requirements(pyproject)
    monkeypatch.setitem(sys.modules, "tomllib", None)
    assert _script().runtime_requirements(pyproject) == expected
