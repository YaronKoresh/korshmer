import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFontInfo
from PySide6.QtWidgets import QApplication

if not QApplication.instance():
    QApplication(sys.argv)

from korshmer.core import control_bar
from korshmer.core.control_bar import TimeLabel


def test_the_clock_digits_all_take_the_same_width():
    label = TimeLabel()
    metrics = label.fontMetrics()

    widths = {metrics.horizontalAdvance(digit) for digit in "0123456789"}

    assert len(widths) == 1
    assert QFontInfo(label.font()).fixedPitch()


def test_the_clock_is_lit_on_a_dark_panel():
    label = TimeLabel()

    assert label.styleSheet() == control_bar.LCD_STYLE
    assert "background" in label.styleSheet()
