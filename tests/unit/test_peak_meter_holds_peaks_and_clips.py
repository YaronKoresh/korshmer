import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

if not QApplication.instance():
    QApplication(sys.argv)

from korshmer.ui.widgets.audio import peak_meter
from korshmer.ui.widgets.audio.peak_meter import PeakMeter


@pytest.fixture
def meter():
    widget = PeakMeter()
    widget.resize(200, peak_meter.METER_HEIGHT)
    widget.show()
    yield widget
    widget.close()


def test_louder_sound_lights_more_segments(meter):
    meter.show_peak(-40.0)
    quiet = meter.lit_segments()
    meter.show_peak(-6.0)
    assert meter.lit_segments() > quiet > 0


def test_silence_lights_nothing(meter):
    meter.show_peak(-120.0)
    assert meter.lit_segments() == 0


def test_segments_go_green_then_yellow_then_red():
    colours = [
        peak_meter.segment_colour(i).name() for i in range(peak_meter.SEGMENTS)
    ]
    assert colours[0] == peak_meter.COOL.name()
    assert peak_meter.WARM.name() in colours
    assert colours[-1] == peak_meter.HOT.name()
    first_warm = colours.index(peak_meter.WARM.name())
    first_hot = colours.index(peak_meter.HOT.name())
    assert 0 < first_warm < first_hot


def test_the_peak_line_holds_then_falls(meter):
    meter.show_peak(-3.0)
    top = meter.hold_segment()
    for _ in range(peak_meter.HOLD_TICKS):
        meter.show_peak(-50.0)
    assert meter.hold_segment() == top
    for _ in range(10):
        meter.show_peak(-50.0)
    assert meter.hold_segment() < top
    assert meter.hold_segment() >= meter.lit_segments()


def test_the_clip_light_stays_on_until_clicked(meter):
    meter.show_peak(0.5, clipping=True)
    meter.show_peak(-30.0)
    assert meter.clip_lit
    QTest.mouseClick(meter, Qt.LeftButton, pos=QPoint(5, 5))
    assert not meter.clip_lit
    assert meter.lit_segments() == 0


def test_the_meter_paints_without_errors(meter):
    meter.show_peak(-2.0, clipping=True)
    image = meter.grab()
    assert not image.isNull()
