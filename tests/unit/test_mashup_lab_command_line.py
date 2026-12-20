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


def test_a_missing_song_file_is_named_in_a_short_error(tmp_path, capsys):
    song = tmp_path / "song.mp3"
    song.write_bytes(b"")
    missing = tmp_path / "missing.mp3"
    with pytest.raises(SystemExit) as stop:
        mashup_lab.main([str(song), str(missing), "--out", str(tmp_path)])
    assert stop.value.code == 2
    assert f"song file not found: {missing}" in capsys.readouterr().err


def test_an_out_path_that_is_a_file_is_refused(tmp_path, capsys):
    song = tmp_path / "song.mp3"
    song.write_bytes(b"")
    taken = tmp_path / "taken.txt"
    taken.write_text("x")
    with pytest.raises(SystemExit) as stop:
        mashup_lab.main([str(song), str(song), "--out", str(taken)])
    assert stop.value.code == 2
    assert f"--out is a file, not a folder: {taken}" in capsys.readouterr().err


def test_a_stems_path_that_is_a_file_is_refused(tmp_path, capsys):
    song = tmp_path / "song.mp3"
    song.write_bytes(b"")
    taken = tmp_path / "taken.txt"
    taken.write_text("x")
    with pytest.raises(SystemExit) as stop:
        mashup_lab.main(
            [
                str(song),
                str(song),
                "--out",
                str(tmp_path),
                "--stems",
                str(taken),
            ]
        )
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert f"--stems is a file, not a folder: {taken}" in err
