from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QWidget,
)

from korshmer.audio_processing.live_levels import (
    SILENCE_DB,
    Levels,
    measure_levels,
)
from korshmer.ui.styling import (
    LCD_BACKGROUND,
    LCD_TEXT,
    MONO_FONT_FAMILIES,
    TEXT_FAINT,
    css_font_families,
)
from korshmer.ui.widgets.audio.peak_meter import PeakMeter

REFRESH_MS = 120
PLAYING = 1
READOUTS = (
    ("momentary_lufs", "LUFS-M", "Loudness of the last 0.4 seconds"),
    ("short_term_lufs", "LUFS-S", "Loudness of the last 3 seconds"),
    ("rms_db", "RMS", "Average level of the last 0.4 seconds"),
    ("peak_db", "Peak", "Highest sample of the last 0.4 seconds"),
    ("crest_db", "Crest", "Peak minus RMS: how punchy the sound is"),
    (
        "correlation",
        "Stereo",
        "+1 is mono, 0 is wide, below 0 has phase trouble",
    ),
)
VALUE_STYLE = (
    f"font-family: {css_font_families(MONO_FONT_FAMILIES)}; "
    f"font-size: 11px; font-weight: bold; color: {LCD_TEXT}; "
    f"background: {LCD_BACKGROUND};"
)
READOUT_COLUMNS = 3
READOUT_GAP = 12
PAIR_GAP = 3
NAME_STYLE = f"font-size: 10px; color: {TEXT_FAINT};"


def format_reading(name, value):
    if name == "correlation":
        return f"{value:+.2f}"
    if value <= SILENCE_DB:
        return "-inf"
    return f"{value:.1f}"


class LiveMeters(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.engine = None
        self.levels = Levels()
        self.values = {}
        self.titles = {}
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setVerticalSpacing(1)
        self.meter = PeakMeter()
        layout.addWidget(self.meter, 0, 0, 1, READOUT_COLUMNS)
        layout.setHorizontalSpacing(READOUT_GAP)
        for index, (name, label, tip) in enumerate(READOUTS):
            cell = QWidget()
            cell.setToolTip(tip)
            pair = QHBoxLayout(cell)
            pair.setContentsMargins(0, 0, 0, 0)
            pair.setSpacing(PAIR_GAP)
            title = QLabel(label)
            title.setStyleSheet(NAME_STYLE)
            value = QLabel()
            value.setStyleSheet(VALUE_STYLE)
            value.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            pair.addWidget(title)
            pair.addWidget(value)
            pair.addStretch()
            layout.addWidget(
                cell, 1 + index // READOUT_COLUMNS, index % READOUT_COLUMNS
            )
            self.values[name] = value
            self.titles[name] = title
        self.show_levels(self.levels)
        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self.refresh)

    def set_engine(self, engine):
        if engine is self.engine:
            self.sync_refresh_timer()
            return
        self._follow_state_of(self.engine, False)
        self.engine = engine
        self._follow_state_of(engine, True)
        self.sync_refresh_timer()

    def _follow_state_of(self, engine, follow):
        state_changed = getattr(engine, "playbackStateChanged", None)
        if state_changed is None:
            return
        if follow:
            state_changed.connect(self.sync_refresh_timer)
        else:
            state_changed.disconnect(self.sync_refresh_timer)

    def is_metering(self):
        engine = self.engine
        return (
            engine is not None
            and self.isVisible()
            and engine.playbackState() == PLAYING
        )

    def sync_refresh_timer(self, _state=None):
        if not self.is_metering():
            self.timer.stop()
        elif not self.timer.isActive():
            self.timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_refresh_timer()

    def hideEvent(self, event):
        super().hideEvent(event)
        self.sync_refresh_timer()

    def refresh(self):
        engine = self.engine
        if engine is None or engine.playbackState() != PLAYING:
            self.timer.stop()
            return
        self.show_levels(measure_levels(engine.data, engine.fs, engine.idx))

    def show_levels(self, levels):
        self.levels = levels
        for name, label in self.values.items():
            label.setText(format_reading(name, getattr(levels, name)))
        self.meter.show_peak(levels.peak_db, levels.clipping)
