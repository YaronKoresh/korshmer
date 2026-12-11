from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

FLOOR_DB = -60.0
SEGMENTS = 30
WARM_DB = -12.0
HOT_DB = -3.0
HOLD_TICKS = 8
FALL_DB = 1.5
SEGMENT_GAP = 1.0
CLIP_LED_WIDTH = 10
CLIP_LED_GAP = 3
METER_HEIGHT = 10
BACKGROUND = QColor("#141619")
FRAME = QColor("#2B2F36")
COOL = QColor("#2ECC71")
WARM = QColor("#F1C40F")
HOT = QColor("#E74C3C")
UNLIT_ALPHA = 46
HOLD_COLOUR = QColor("#ECEFF4")
CLIP_HELP = (
    "Peak level with a held peak line. The red light stays on after the "
    "sound clips; click the meter to clear it."
)


def segment_floor_db(index):
    return FLOOR_DB + (-FLOOR_DB) * index / SEGMENTS


def segment_colour(index):
    level = segment_floor_db(index + 1)
    if level > HOT_DB:
        return HOT
    if level > WARM_DB:
        return WARM
    return COOL


def lit_count(level_db):
    if level_db <= FLOOR_DB:
        return 0
    share = (min(level_db, 0.0) - FLOOR_DB) / -FLOOR_DB
    return int(round(share * SEGMENTS))


class PeakMeter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.level_db = FLOOR_DB
        self.hold_db = FLOOR_DB
        self.hold_left = 0
        self.clip_lit = False
        self.setFixedHeight(METER_HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setToolTip(CLIP_HELP)
        self.setAccessibleName("Peak meter")

    def show_peak(self, peak_db, clipping=False):
        before = self.picture()
        level = max(FLOOR_DB, float(peak_db))
        if level >= self.hold_db:
            self.hold_db = level
            self.hold_left = HOLD_TICKS
        elif self.hold_left > 0:
            self.hold_left -= 1
        else:
            self.hold_db = max(level, self.hold_db - FALL_DB)
        self.level_db = level
        self.clip_lit = self.clip_lit or bool(clipping)
        if self.picture() != before:
            self.update()

    def picture(self):
        return self.lit_segments(), self.hold_segment(), self.clip_lit

    def lit_segments(self):
        return lit_count(self.level_db)

    def hold_segment(self):
        return lit_count(self.hold_db)

    def reset(self):
        self.level_db = self.hold_db = FLOOR_DB
        self.hold_left = 0
        self.clip_lit = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.reset()
        super().mousePressEvent(event)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        width = max(1.0, self.width() - CLIP_LED_WIDTH - CLIP_LED_GAP)
        height = float(self.height())
        painter.fillRect(QRectF(0, 0, width, height), BACKGROUND)
        step = width / SEGMENTS
        lit = self.lit_segments()
        hold = self.hold_segment() - 1
        for index in range(SEGMENTS):
            colour = QColor(segment_colour(index))
            if index >= lit and index != hold:
                colour.setAlpha(UNLIT_ALPHA)
            if index == hold and hold >= lit:
                colour = HOLD_COLOUR
            painter.fillRect(
                QRectF(
                    index * step + SEGMENT_GAP / 2,
                    1,
                    max(1.0, step - SEGMENT_GAP),
                    height - 2,
                ),
                colour,
            )
        led = QColor(HOT)
        if not self.clip_lit:
            led.setAlpha(UNLIT_ALPHA)
        painter.fillRect(
            QRectF(width + CLIP_LED_GAP, 0, CLIP_LED_WIDTH, height), led
        )
        painter.setPen(FRAME)
        painter.drawRect(QRectF(0, 0, width - 1, height - 1))
        painter.end()
