import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement

tomllib = pytest.importorskip("tomllib")
yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
WORKFLOW = yaml.safe_load(
    (ROOT / ".github" / "workflows" / "check-quality.yml").read_text("utf-8")
)


def _numpy(requirements):
    return [
        Requirement(requirement)
        for requirement in requirements
        if re.match(r"numpy\b", requirement)
    ]


def _tested_pythons():
    return [
        version
        for job in WORKFLOW["jobs"].values()
        for version in job.get("strategy", {})
        .get("matrix", {})
        .get("python-version", [])
    ]


def test_the_type_check_tools_pin_one_exact_numpy_version():
    pinned = _numpy(PROJECT["optional-dependencies"]["lint"])

    assert len(pinned) == 1
    assert re.fullmatch(r"==\d+\.\d+\.\d+", str(pinned[0].specifier))


def test_the_pin_holds_on_every_python_the_checks_run_on():
    pinned = _numpy(PROJECT["optional-dependencies"]["lint"])[0]
    tested = _tested_pythons()

    assert tested
    for version in tested:
        assert pinned.marker is None or pinned.marker.evaluate(
            {"python_version": version}
        )


def test_a_python_too_new_for_the_pin_installs_numpy_freely():
    pinned = _numpy(PROJECT["optional-dependencies"]["lint"])[0]

    assert pinned.marker is not None
    assert not pinned.marker.evaluate({"python_version": "3.14"})


def test_the_pinned_numpy_satisfies_the_runtime_requirement():
    pinned = _numpy(PROJECT["optional-dependencies"]["lint"])[0]
    runtime = _numpy(PROJECT["dependencies"])[0]
    version = next(iter(pinned.specifier)).version

    assert runtime.specifier.contains(version)
