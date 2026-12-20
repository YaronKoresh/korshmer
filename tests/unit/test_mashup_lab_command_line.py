import pytest

from korshmer import mashup_lab


def test_the_help_explains_the_beats_in_a_bar(capsys):
    with pytest.raises(SystemExit):
        mashup_lab.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "beats in one bar of the songs" in out
    assert "(default: 4)" in out
