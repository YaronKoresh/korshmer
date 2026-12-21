import sys

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from korshmer.ui.viewmodels.editor_vm import EditorModel
from korshmer.ui.widgets.arranger.track_panel import TrackPanel, TrackRow


@pytest.fixture
def studio():
    app = QApplication.instance() or QApplication(sys.argv)
    model = EditorModel()
    for number in range(3):
        model.add_track(f"Part {number + 1}", program=number)
    panel = TrackPanel(model)
    panel.resize(760, 400)
    panel.show()
    app.processEvents()
    yield panel, model
    panel.close()


def test_a_click_on_the_handle_selects_the_track(studio):
    panel, model = studio
    rows = panel.findChildren(TrackRow)
    QTest.mouseClick(rows[1].handle, Qt.LeftButton)
    assert panel.selected_track_ids() == [rows[1].track_id]


def test_a_ctrl_click_on_another_handle_adds_its_track(studio):
    panel, model = studio
    rows = panel.findChildren(TrackRow)
    QTest.mouseClick(rows[0].handle, Qt.LeftButton)
    QTest.mouseClick(rows[2].handle, Qt.LeftButton, Qt.ControlModifier)
    assert panel.selected_track_ids() == [rows[0].track_id, rows[2].track_id]


def test_the_handle_comes_first_in_the_row(studio):
    panel, _model = studio
    row = panel.findChildren(TrackRow)[0]
    assert row.layout().itemAt(0).widget() is row.handle
