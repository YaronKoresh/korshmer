import pytest

from korshmer import mashup_lab


def test_the_help_explains_the_beats_in_a_bar(capsys):
    with pytest.raises(SystemExit):
        mashup_lab.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "beats in one bar of the songs" in out
    assert "(default: 4)" in out


def test_a_bar_of_less_than_one_beat_is_refused(capsys):
    with pytest.raises(SystemExit) as stop:
        mashup_lab.main(["a.mp3", "b.mp3", "--bar-beats", "0"])
    assert stop.value.code == 2
    assert "--bar-beats must be 1 or more" in capsys.readouterr().err
