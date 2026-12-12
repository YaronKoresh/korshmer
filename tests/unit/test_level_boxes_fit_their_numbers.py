import sys

import pytest
from PySide6.QtCore import QRect
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QProxyStyle,
    QStyle,
    QWidget,
)

if not QApplication.instance():
    app = QApplication(sys.argv)

from korshmer.ui.widgets.arranger.track_panel import make_level_box


@pytest.mark.parametrize("size", [12, 18, 24])
def test_the_widest_level_fits_in_the_box(size):
    holder = QWidget()
    holder.setStyleSheet(f"QWidget {{ font-size: {size}px; }}")
    box = make_level_box(100, 400, lambda _value: None)
    QHBoxLayout(holder).addWidget(box)
    holder.show()
    QApplication.processEvents()

    field = box.lineEdit()
    widest = field.fontMetrics().horizontalAdvance("400%")
    assert field.contentsRect().width() >= widest
    holder.close()


class _NarrowField(QProxyStyle):
    def subControlRect(self, control, option, sub, widget=None):
        rect = super().subControlRect(control, option, sub, widget)
        if (
            control == QStyle.ComplexControl.CC_SpinBox
            and sub == QStyle.SubControl.SC_SpinBoxEditField
        ):
            return QRect(0, rect.y(), 1, rect.height())
        return rect


def test_the_number_stays_visible_when_the_style_squeezes_the_field():
    holder = QWidget()
    box = make_level_box(100, 400, lambda _value: None)
    narrow = _NarrowField("Fusion")
    box.setStyle(narrow)
    QHBoxLayout(holder).addWidget(box)
    holder.show()
    QApplication.processEvents()

    field = box.lineEdit()
    assert field.width() >= field.fontMetrics().horizontalAdvance("400%")
    holder.close()
