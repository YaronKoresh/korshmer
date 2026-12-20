import warnings

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from korshmer.ui.widgets.midi.piano_roll import InteractivePianoRoll


@pytest.fixture
def roll():
    QApplication.instance() or QApplication([])
    view = InteractivePianoRoll()
    view.resize(600, 400)
    view.show()
    QApplication.processEvents()
    yield view
    view.close()


def test_clicking_in_the_editor_raises_no_deprecation_warning(roll):
    spot = QPoint(200, 150)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        QTest.mouseClick(roll.viewport(), Qt.LeftButton, pos=spot)
        QTest.mouseDClick(roll.viewport(), Qt.LeftButton, pos=spot)
        QTest.mouseClick(roll.viewport(), Qt.RightButton, pos=spot)
        QApplication.processEvents()

    assert not [w for w in seen if w.category is DeprecationWarning]
