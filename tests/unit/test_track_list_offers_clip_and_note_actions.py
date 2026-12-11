import sys
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

if not QApplication.instance():
    app = QApplication(sys.argv)

from korshmer.mixins.window_ui_setup import MainWindowUiSetupMixin
from korshmer.ui.managers.context_menu import (
    TRACK_NOTE_ACTIONS,
    ContextMenuManager,
)
from korshmer.ui.viewmodels.editor_vm import EditorModel
from korshmer.ui.widgets.arranger.timeline import (
    CLIP_LATER_LABEL,
    CLIP_REMIX_LABEL,
    ArrangerTimeline,
)
from korshmer.ui.widgets.arranger.track_panel import (
    ClipRow,
    TrackPanel,
    TrackRow,
)
from korshmer.ui.widgets.midi.piano_roll import InteractivePianoRoll

CTRL = Qt.ControlModifier


@pytest.fixture
def studio():
    model = EditorModel()
    for number in range(3):
        track = model.add_track(f"Part {number + 1}", program=number)
        if number < 2:
            model.add_note(track.id, 60 + number, 0.0, 0.5)
    for number in range(2):
        model.add_clip(
            f"take{number}.wav", name=f"Take {number + 1}", duration=1.0
        )
    panel = TrackPanel(model)
    panel.resize(760, 600)
    panel.show()
    QApplication.processEvents()
    yield panel, model
    panel.close()


def click_row(row, modifiers=Qt.NoModifier):
    QTest.mouseClick(
        row, Qt.LeftButton, modifiers, QPoint(2, row.height() // 2)
    )


def texts(menu):
    return [action.text() for action in menu.actions() if action.text()]


def submenu(menu, title):
    action = next(a for a in menu.actions() if a.text() == title)
    return action.menu()


def test_a_clip_row_offers_the_actions_of_that_clip(studio):
    panel, model = studio
    ran = []
    panel.clip_actions = lambda clip_id: [
        ("Make a Remix", lambda _=False: ran.append(clip_id))
    ]
    second = panel.findChildren(ClipRow)[1]

    menu = panel.selection_menu(second.row_key)
    next(a for a in menu.actions() if a.text() == "Make a Remix").trigger()

    assert texts(menu)[0] == "Make a Remix"
    assert "Mute selected" not in texts(menu)
    assert ran == [model.clips[1].id]


def test_a_track_row_offers_note_actions_for_its_notes(studio):
    panel, model = studio
    asked = []
    panel.note_actions = lambda tracks: (
        asked.append(tracks) or [("Quantize", lambda _=False: None)]
    )
    first = panel.findChildren(TrackRow)[0]

    notes = submenu(panel.selection_menu(first.row_key), "Notes of Part 1")

    assert notes.isEnabled()
    assert texts(notes) == ["Quantize"]
    assert asked == [[first.track_id]]


def test_note_actions_cover_every_selected_track(studio):
    panel, _model = studio
    asked = []
    panel.note_actions = lambda tracks: asked.append(tracks) or []
    rows = panel.findChildren(TrackRow)
    click_row(rows[0])
    click_row(rows[1], CTRL)

    menu = panel.selection_menu(rows[1].row_key)

    assert "Notes of 2 tracks" in texts(menu)
    assert asked == [[rows[0].track_id, rows[1].track_id]]


def test_note_actions_are_off_for_a_track_without_notes(studio):
    panel, _model = studio
    panel.note_actions = lambda tracks: []
    empty = panel.findChildren(TrackRow)[2]

    notes = submenu(panel.selection_menu(empty.row_key), "Notes of Part 3")

    assert not notes.isEnabled()


def test_the_menu_keeps_its_selection_actions_without_hooks(studio):
    panel, _model = studio
    row = panel.findChildren(ClipRow)[0]
    click_row(row)

    labels = texts(panel.selection_menu(row.row_key))

    assert labels[0] == "Mute selected"
    assert not any(label.startswith("Notes of") for label in labels)


def test_note_actions_select_the_notes_then_run_the_editor_action():
    calls = []
    window = SimpleNamespace(on_piano_roll_quantize=lambda: calls.append("q"))

    actions = ContextMenuManager().track_note_actions(
        window, lambda: calls.append("select")
    )
    dict(actions)["Quantize"]()

    assert [label for label, _run in actions] == list(TRACK_NOTE_ACTIONS)
    assert calls == ["select", "q"]


def test_the_piano_roll_selects_the_notes_of_chosen_tracks_only():
    roll = InteractivePianoRoll()
    tracks = [roll.model.add_track(f"T{n}") for n in range(3)]
    for track in tracks:
        roll.model.add_note(track.id, 60, 0.0, 0.5)
        roll.model.add_note(track.id, 64, 1.0, 0.5)
    roll.sync_with_model()

    count = roll.select_tracks_notes([tracks[0].id, tracks[2].id])
    chosen = {item.track_id for item in roll.scene.selectedItems()}

    assert count == 4
    assert chosen == {tracks[0].id, tracks[2].id}


def test_overlapping_clips_each_get_their_own_actions(monkeypatch):
    timeline = ArrangerTimeline()
    first = timeline.model.add_clip("a.wav", name="A", duration=2.0)
    second = timeline.model.add_clip("b.wav", name="B", duration=2.0)
    moved = []
    monkeypatch.setattr(timeline, "move_clip_one_beat_later", moved.append)

    actions = dict(timeline.clip_actions(second.id))
    actions[CLIP_LATER_LABEL]()

    assert CLIP_REMIX_LABEL in actions
    assert [label for label, _run in timeline.clip_actions(first.id)] == list(
        actions
    )
    assert moved == [second.id]
    assert timeline.clip_actions(None) == []
    assert timeline.clip_actions(9999) == []
    timeline.close()


def test_the_window_hooks_the_track_list_to_the_editor_actions():
    panel = SimpleNamespace(clip_actions=None, note_actions=None)
    roll = SimpleNamespace(
        setContextMenuPolicy=lambda _policy: None,
        customContextMenuRequested=SimpleNamespace(connect=lambda _f: None),
    )
    window = SimpleNamespace(
        arranger=SimpleNamespace(piano_roll=roll, track_panel=panel),
        _show_piano_roll_context_menu=None,
        _track_panel_clip_actions="clips",
        _track_panel_note_actions="notes",
    )

    MainWindowUiSetupMixin._setup_context_menus(window)

    assert panel.clip_actions == "clips"
    assert panel.note_actions == "notes"


def test_the_window_runs_track_list_actions_like_the_editor_menu():
    from korshmer.__main__ import MainWindow

    picked = []
    ran = []
    roll = SimpleNamespace(select_tracks_notes=picked.append)
    window = SimpleNamespace(
        context_menu_manager=ContextMenuManager(),
        arranger=SimpleNamespace(
            piano_roll=roll,
            clip_actions=lambda clip_id: [
                ("Go", lambda _=False: ran.append(clip_id))
            ],
        ),
        on_piano_roll_octave_up=lambda: ran.append("octave"),
    )

    dict(MainWindow._track_panel_clip_actions(window, 7))["Go"]()
    dict(MainWindow._track_panel_note_actions(window, [3, 4]))["Octave Up"]()

    assert ran == [7, "octave"]
    assert picked == [[3, 4]]
