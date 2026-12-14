import os
import sys

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox

from korshmer.audio_processing import remix_structure
from korshmer.audio_processing.remix_structure import RemixChoice
from korshmer.midi_generation import sung_lead
from korshmer.midi_generation.remix_harmony import REMIX_ROLES

if not QApplication.instance():
    QApplication(sys.argv)

try:
    from korshmer.__main__ import MainWindow
except Exception as import_error:
    MainWindow = None
    MAIN_IMPORT_ERROR = str(import_error)
else:
    MAIN_IMPORT_ERROR = ""

pytestmark = pytest.mark.integration

TUNE = [69, 71, 72, 74, 76, 74, 72, 71, 69, 67, 69, 72, 74, 72, 71, 69]
LINE = tuple(
    (0.5 * i, 0.5 * i + 0.4, pitch, 90)
    for bar in range(2)
    for i, pitch in enumerate(TUNE, start=16 * bar)
)


@pytest.fixture
def window(monkeypatch, tmp_path):
    if MainWindow is None:
        pytest.skip(f"MainWindow unavailable here: {MAIN_IMPORT_ERROR}")
    from korshmer.mixins.actions import editor

    monkeypatch.setattr(editor, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.Discard),
    )
    shown = []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QMessageBox,
            name,
            staticmethod(lambda *a, **k: shown.append(a[2])),
        )
    win = MainWindow()
    win.spin_bpm.setValue(120)
    win.shown = shown
    yield win
    win.close()
    QApplication.processEvents()


def _vocal(window, tmp_path, line=LINE, monkeypatch=None):
    path = tmp_path / "voice.wav"
    sf.write(str(path), np.zeros((44100 * 16, 1), np.float32), 44100)
    monkeypatch.setattr(sung_lead, "_transcribe", lambda _path: line)
    return window.arranger.add_audio_clip(str(path), 0.0, kind="vocals")


def _pick(window, monkeypatch, choice):
    monkeypatch.setattr(window.arranger, "_ask_remix_choice", lambda: choice)


def test_a_remix_adds_a_backing_in_the_chosen_style_under_the_vocal(
    window, tmp_path, monkeypatch
):
    clip = _vocal(window, tmp_path, monkeypatch=monkeypatch)
    _pick(window, monkeypatch, RemixChoice(style="Pop"))

    assert window.arranger.make_remix(clip.id) is True

    model = window.arranger.model
    names = [track.name for track in model.tracks.values()]
    assert len(names) >= 3 and model.note_count() > 50
    assert sung_lead.SUNG_LEAD_NAME not in names
    assert len(names) <= len(REMIX_ROLES)
    assert [c.id for c in model.clips] == [clip.id]
    assert not model.clip_by_id(clip.id).muted
    assert window.shown == []


def test_a_remixed_vocal_sits_above_its_new_backing(
    window, tmp_path, monkeypatch
):
    from korshmer.ui.widgets.arranger.timeline import REMIX_VOCAL_LIFT_DB

    clip = _vocal(window, tmp_path, monkeypatch=monkeypatch)
    clip.gain, clip.balanced = 0.5, False
    _pick(window, monkeypatch, RemixChoice(style="Pop"))

    window.arranger.make_remix(clip.id)

    vocal = window.arranger.model.clip_by_id(clip.id)
    assert vocal.balanced
    assert vocal.gain == pytest.approx(10 ** (REMIX_VOCAL_LIFT_DB / 20))


def test_closing_the_style_choice_changes_nothing(
    window, tmp_path, monkeypatch
):
    clip = _vocal(window, tmp_path, monkeypatch=monkeypatch)
    _pick(window, monkeypatch, None)

    window.arranger.make_remix(clip.id)

    assert window.arranger.model.note_count() == 0


def test_a_vocal_without_a_melody_gets_no_backing_and_a_reason(
    window, tmp_path, monkeypatch
):
    clip = _vocal(window, tmp_path, line=(), monkeypatch=monkeypatch)
    _pick(window, monkeypatch, RemixChoice(style="EDM"))

    window.arranger.make_remix(clip.id)

    assert window.arranger.model.note_count() == 0
    assert any("no sung melody" in text for text in window.shown)


def test_a_remix_can_add_a_lead_and_a_new_structure(
    window, tmp_path, monkeypatch
):
    clip = _vocal(window, tmp_path, monkeypatch=monkeypatch)
    phrases = [(0.0, 7.9), (8.0, 15.9)]
    monkeypatch.setattr(remix_structure, "file_spans", lambda _path: phrases)
    plan = remix_structure.plan_structure(phrases, 2.0)
    monkeypatch.setattr(
        remix_structure, "plan_structure", lambda *_a, **_k: plan
    )
    seen = []
    from korshmer.midi_generation import composer

    real = composer.compose

    def compose(options, existing=None):
        seen.append((options, existing.get_end_time()))
        return real(options, existing)

    monkeypatch.setattr(composer, "compose", compose)
    import korshmer.midi_generation as generation

    monkeypatch.setattr(generation, "compose", compose)
    choice = RemixChoice(style="Pop", lead=True, structure=True)
    _pick(window, monkeypatch, choice)

    window.arranger.make_remix(clip.id)
    window.arranger.wait_for_clip_edits()
    QApplication.processEvents()

    options, end = seen[0]
    assert "counter" in options.roles and not options.skip_empty_edges
    assert end == pytest.approx(plan.end_s)
    assert window.arranger.model.note_count() > 50
    assert window.shown == []


def _sung_line(path, seconds=16.0, rate=22050):
    t = np.arange(int(0.45 * rate)) / rate
    fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.02)
    pieces = []
    for index in range(int(seconds / 0.5)):
        if index % 8 == 7:
            pieces.append(np.zeros(int(0.5 * rate)))
            continue
        hz = 440.0 * 2 ** ((TUNE[index % len(TUNE)] - 81) / 12)
        tone = sum(0.3 / k * np.sin(2 * np.pi * k * hz * t) for k in (1, 2, 3))
        pieces += [tone * fade, np.zeros(int(0.05 * rate))]
    sf.write(str(path), np.concatenate(pieces).astype(np.float32), rate)
    return str(path)


def test_new_chords_around_a_sung_vocal_are_still_followed_by_the_backing(
    window, tmp_path, monkeypatch
):
    from korshmer.audio_processing import clip_polish, mdx_vocals

    monkeypatch.setattr(clip_polish, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(mdx_vocals, "ensure_mdx_model", lambda **_kw: None)
    voice = _sung_line(tmp_path / "voice.wav")
    clip = window.arranger.add_audio_clip(voice, 0.0, kind="vocals")
    _pick(window, monkeypatch, RemixChoice(style="Pop", new_tune=True))

    window.arranger.make_remix(clip.id)
    window.arranger.wait_for_clip_edits()
    QApplication.processEvents()

    sung = window.arranger.model.clip_by_id(clip.id)
    assert os.path.isfile(sung.path)
    assert window.shown == []
    assert window.arranger.model.note_count() > 50
