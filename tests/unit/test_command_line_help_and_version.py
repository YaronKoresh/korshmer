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
