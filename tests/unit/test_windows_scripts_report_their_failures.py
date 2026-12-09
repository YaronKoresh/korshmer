from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def lines_of(name):
    return (SCRIPTS / name).read_bytes().decode("utf-8").split("\r\n")


def line_after(lines, text):
    index = next(i for i, line in enumerate(lines) if line.startswith(text))
    return lines[index + 1]


def test_the_check_script_ends_with_the_result_of_the_check():
    lines = lines_of("check.bat")
    assert line_after(lines, "python -m poethepoet check") == (
        "set CHECK_RESULT=%errorlevel%"
    )
    assert "exit /B %CHECK_RESULT%" in lines
    assert "exit /B 0" not in lines


def test_a_failed_install_stops_before_it_reports_success():
    lines = lines_of("install.bat")
    for step in (
        'python -m pip install -e "..[dev]"',
        "python -m poethepoet hook",
    ):
        assert line_after(lines, step) == "if %errorlevel% neq 0 ("
