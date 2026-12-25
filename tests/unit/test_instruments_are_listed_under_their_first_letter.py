import sys

import pytest
from PySide6.QtWidgets import QApplication

from korshmer.ui.viewmodels.editor_vm import EditorModel
from korshmer.ui.widgets.arranger.track_panel import TrackPanel, TrackRow
from korshmer.utils.track_layout import DRUMS_NAME, PROGRAM_NAMES


@pytest.fixture
def combo():
    app = QApplication.instance() or QApplication(sys.argv)
    model = EditorModel()
    model.add_track("Keys", program=4)
    panel = TrackPanel(model)
    panel.show()
    app.processEvents()
    yield panel.findChildren(TrackRow)[0].instrument_combo
    panel.close()


def _entries(combo):
    return [
        (combo.itemText(i), combo.model().item(i).isEnabled())
        for i in range(combo.count())
    ]


def test_each_letter_heads_the_instruments_that_start_with_it(combo):
    letter = None
    for text, enabled in _entries(combo):
        if not enabled:
            letter = text
            assert len(text) == 1
        else:
            assert text[:1].upper() == letter


def test_the_instruments_are_in_abc_order(combo):
    names = [text for text, enabled in _entries(combo) if enabled]
    assert names == sorted(names, key=str.casefold)
    assert sorted(names) == sorted([*PROGRAM_NAMES, DRUMS_NAME])


def test_a_letter_cannot_be_chosen_as_an_instrument(combo):
    headers = [i for i in range(combo.count()) if combo.itemData(i) is None]
    assert headers
    assert all(not combo.model().item(i).isSelectable() for i in headers)


def test_the_list_shows_the_instrument_of_the_track(combo):
    assert combo.currentData() == 4
    assert combo.currentText() == PROGRAM_NAMES[4]
