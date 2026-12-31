import pytest

from korshmer import __main__ as studio, __version__


def _studio_must_not_open(monkeypatch):
    def opened(*args, **kwargs):
        raise AssertionError("the studio was opened")

    monkeypatch.setattr(studio, "install_crash_handler", opened)
    monkeypatch.setattr(studio, "MainWindow", opened)


def test_version_is_printed_without_opening_the_studio(monkeypatch, capsys):
    _studio_must_not_open(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        studio.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"KORSHMER {__version__}"


def test_help_is_printed_without_opening_the_studio(monkeypatch, capsys):
    _studio_must_not_open(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        studio.main(["--help"])
    assert stop.value.code == 0
    assert "--version" in capsys.readouterr().out


def test_version_is_printed_without_log_lines(monkeypatch, capsys):
    _studio_must_not_open(monkeypatch)

    def logged():
        raise AssertionError("logging started before --version")

    monkeypatch.setattr(studio, "initialize_logging", logged)
    with pytest.raises(SystemExit) as stop:
        studio.main(["--version"])
    assert stop.value.code == 0
    out = capsys.readouterr()
    assert out.out.strip() == f"KORSHMER {__version__}"
    assert out.err == ""


def test_an_option_that_does_not_exist_is_named(monkeypatch, capsys):
    _studio_must_not_open(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        studio.main(["--versoin"])
    assert stop.value.code == 2
    assert "unknown option: --versoin" in capsys.readouterr().err


@pytest.mark.parametrize("words", [[], ["song.kproj"], ["-psn_0_1"]])
def test_words_that_a_system_adds_do_not_stop_the_studio(words):
    assert studio.read_command_line(words) is None
