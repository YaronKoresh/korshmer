import pytest

from korshmer import mashup_lab
from korshmer.audio_processing import mashup
from korshmer.audio_processing.mashup_problems import MASHUP_PROBLEMS


def _songs(tmp_path, *names):
    paths = []
    for name in names:
        path = tmp_path / name
        path.write_bytes(b"")
        paths.append(str(path))
    return paths


def test_one_song_is_refused_at_once(tmp_path, capsys):
    (song,) = _songs(tmp_path, "one.mp3")
    with pytest.raises(SystemExit) as stop:
        mashup_lab.main([song, "--out", str(tmp_path)])
    assert stop.value.code == 2
    assert "a mashup needs two or more songs" in capsys.readouterr().err


def test_a_file_that_is_not_audio_is_named_in_one_line(tmp_path, capsys):
    text, empty = _songs(tmp_path, "notes.txt", "empty.mp3")
    (tmp_path / "notes.txt").write_text("not a song")
    with pytest.raises(SystemExit) as stop:
        mashup_lab.main([text, empty, "--out", str(tmp_path / "out")])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert f"not an audio file: {text}" in err
    assert "Traceback" not in err


def _built(monkeypatch, steps, left_out=(), why="tempo"):
    monkeypatch.setattr(
        mashup_lab, "takes_of", lambda paths, folder=None: list(paths)
    )
    monkeypatch.setattr(mashup_lab, "is_audio", lambda path: True)

    def build(takes, bar_beats, folder=None, step=None, split=None):
        for done, total in steps:
            step(done, total)
        return mashup.MashupResult(None, left_out=left_out, why=why)

    monkeypatch.setattr(mashup, "build_mashup", build)


def test_a_song_too_far_in_tempo_is_named(tmp_path, monkeypatch, capsys):
    songs = _songs(tmp_path, "slow.mp3", "calm.mp3", "fast.mp3")
    _built(monkeypatch, [], left_out=("fast",))
    assert mashup_lab.main([*songs, "--out", str(tmp_path / "o")]) == 1
    assert "left out, too far in tempo: fast.mp3" in capsys.readouterr().err


@pytest.mark.parametrize("why", ["tempo", "vocal", "music", "short"])
def test_a_missing_mashup_is_explained_in_words(
    tmp_path, monkeypatch, capsys, why
):
    songs = _songs(tmp_path, "a.mp3", "b.mp3")
    _built(monkeypatch, [], why=why)
    assert mashup_lab.main([*songs, "--out", str(tmp_path / "o")]) == 1
    err = capsys.readouterr().err
    assert f"no mashup: {MASHUP_PROBLEMS[why]}\n" in err
    assert "selected songs" in MASHUP_PROBLEMS[why]


def test_progress_is_printed_in_percent(tmp_path, monkeypatch, capsys):
    songs = _songs(tmp_path, "a.mp3", "b.mp3")
    _built(monkeypatch, [(0, 4), (1, 4), (3, 6), (6, 6)])
    mashup_lab.main([*songs, "--out", str(tmp_path / "o")])
    lines = capsys.readouterr().err.splitlines()
    shown = [line for line in lines if line.startswith("working: ")]
    assert shown == [
        "working: 0%",
        "working: 25%",
        "working: 50%",
        "working: 100%",
    ]
    assert not any(line.startswith("mixing") for line in lines)
