from PySide6.QtGui import QColor, QImage, QPainter

from korshmer.ui.viewmodels.editor_vm import ClipModel
from korshmer.ui.widgets.midi.audio_clip_item import AudioClipItem


def _label_pixels(name, seconds, zoom):
    clip = ClipModel(1, "song.wav", name, duration=seconds)
    item = AudioClipItem(clip, pixels_per_second=10, lane_top=0)
    width = int(item.rect().width() * zoom)
    image = QImage(width + 200, 60, QImage.Format_ARGB32)
    image.fill(QColor(0, 0, 0))
    painter = QPainter(image)
    painter.scale(zoom, 1.0)
    item.paint(painter, None)
    painter.end()
    pixels = [
        (x, y)
        for x in range(image.width())
        for y in range(20)
        if min(QColor(image.pixel(x, y)).getRgb()[:3]) > 200
    ]
    return pixels, width


def _span(pixels):
    columns = [x for x, _y in pixels]
    return min(columns), max(columns)


def test_a_clip_name_starts_at_the_left_edge_when_zoomed_in(qapp):
    pixels, _width = _label_pixels("Verse", 20, 4.0)
    left, _right = _span(pixels)
    assert left < 12


def test_a_clip_name_keeps_its_width_at_every_zoom(qapp):
    near, _width = _label_pixels("Verse", 20, 1.0)
    far, _width = _label_pixels("Verse", 20, 3.0)
    near_left, near_right = _span(near)
    far_left, far_right = _span(far)
    assert abs((far_right - far_left) - (near_right - near_left)) <= 2


class _RecordingPainter(QPainter):
    def __init__(self, device):
        super().__init__(device)
        self.texts = []

    def drawText(self, *args):
        self.texts.append(args[-1])
        return super().drawText(*args)


def test_a_long_clip_name_ends_in_dots_inside_its_clip(qapp):
    name = "A" * 200
    pixels, width = _label_pixels(name, 6, 1.0)
    _left, right = _span(pixels)
    assert right < width
    clip = ClipModel(1, "song.wav", name, duration=6)
    item = AudioClipItem(clip, pixels_per_second=10, lane_top=0)
    image = QImage(400, 60, QImage.Format_ARGB32)
    painter = _RecordingPainter(image)
    item.paint(painter, None)
    painter.end()
    drawn = [text for text in painter.texts if isinstance(text, str)]
    assert any(
        text.endswith("\u2026") and len(text) < len(name) for text in drawn
    )
