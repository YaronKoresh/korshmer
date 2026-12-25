import builtins
import io

import pretty_midi
import pytest

from korshmer import analysis, midi_processors

NAME = "שיר 曲"


@pytest.fixture
def windows_encoding(monkeypatch):
    real_open = io.open

    def western_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and not args and kwargs.get("encoding") is None:
            kwargs["encoding"] = "cp1252"
        return real_open(file, mode, *args, **kwargs)

    for module in (analysis, midi_processors):
        monkeypatch.setattr(module, "open", western_open, raising=False)
    assert builtins.open is real_open


@pytest.mark.parametrize(
    "report",
    [
        midi_processors.process_chord_detection,
        midi_processors.process_scale_detection,
        midi_processors.process_stats,
    ],
)
def test_a_report_is_written_for_any_song_name(
    tmp_path, windows_encoding, report
):
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0)
    for pitch in (60, 64, 67):
        piano.notes.append(pretty_midi.Note(90, pitch, 0.0, 1.0))
    midi.instruments.append(piano)
    path = tmp_path / f"{NAME}.mid"
    midi.write(str(path))

    with open(report(str(path)), encoding="utf-8") as f:
        assert f.read().strip()
