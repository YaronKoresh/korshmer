from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QPushButton, QSizePolicy

from korshmer.ui.styling import (
    ACCENT,
    ACCENT_HOVER,
    ACCENT_INK,
    ACCENT_PRESSED,
    ACCENT_SOFT,
    HAIRLINE_STRONG,
    MAT_HOVER,
    MAT_PRIMARY,
    MAT_TEXT,
    SURFACE_CONTROL,
    SURFACE_FIELD,
    TEXT_SOFT,
)

DISABLED_BG = "#23272D"
DISABLED_TEXT = "#8A929D"
DISABLED_BORDER = "#2C3138"

ROLE_COLORS = {
    "primary": (ACCENT, ACCENT_HOVER, ACCENT_PRESSED, ACCENT_INK, ACCENT),
    "success": ("#1D3528", "#24452F", "#173022", "#5FDB9A", "#2F6B4A"),
    "danger": ("#3A1F22", "#4A2629", "#301A1C", "#FF7A80", "#6B2F35"),
    "tonal": (
        SURFACE_CONTROL,
        MAT_HOVER,
        SURFACE_FIELD,
        MAT_TEXT,
        HAIRLINE_STRONG,
    ),
}
ROLE_COLORS["error"] = ROLE_COLORS["danger"]
DEFAULT_COLORS = ROLE_COLORS["tonal"]


class MaterialButton(QPushButton):
    def __init__(self, text, role="default", parent=None):
        super().__init__(text, parent)
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setCursor(Qt.PointingHandCursor)
        self.set_role(role)

    def set_role(self, role):
        self.role = role
        (
            self.bg_normal,
            self.bg_hover,
            bg_pressed,
            self.text_col,
            border,
        ) = ROLE_COLORS.get(role, DEFAULT_COLORS)
        weight = 600 if role == "primary" else 500

        self.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {self.bg_normal};
                color: {self.text_col};
                border: 1px solid {border};
                border-radius: 4px;
                padding: 0px 6px;
                font-weight: {weight};
            }}

            QPushButton:hover {{
                background-color: {self.bg_hover};
            }}

            QPushButton:pressed {{
                background-color: {bg_pressed};
            }}

            QPushButton:checked {{
                background-color: {ACCENT_SOFT};
                color: {ACCENT_HOVER};
                border-color: {ACCENT};
            }}

            QPushButton:disabled {{
                background-color: {DISABLED_BG};
                color: {DISABLED_TEXT};
                border-color: {DISABLED_BORDER};
            }}
        """
        )


class MaterialToggleButton(QPushButton):
    def __init__(self, text, color=MAT_PRIMARY, parent=None):
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setFixedSize(32, 32)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.setCursor(Qt.PointingHandCursor)
        self.active_color = color
        self.update_style()
        self.toggled.connect(self.update_style)

    def update_style(self):
        if self.isChecked():
            fg = QColor(self.active_color)
            bg = QColor(fg)
            bg.setAlpha(56)
            border = fg.name()
            bg_css = (
                f"rgba({bg.red()}, {bg.green()}, {bg.blue()}, {bg.alpha()})"
            )
            fg_css = fg.name()
        else:
            bg_css = SURFACE_CONTROL
            fg_css = MAT_TEXT
            border = HAIRLINE_STRONG
        self.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {bg_css};
                color: {fg_css};
                border: 1px solid {border};
                border-radius: 4px;
                padding: 0px;
            }}
            QPushButton:hover {{ background-color: {MAT_HOVER}; }}
        """
        )


class HelpButton(QPushButton):
    def __init__(self, tooltip_text, parent=None):
        super().__init__("?", parent)
        self.setFixedSize(18, 18)
        self.setToolTip(tooltip_text)
        self.setCursor(Qt.WhatsThisCursor)

        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        self.setGraphicsEffect(None)
        self.raise_()
        self.setStyleSheet(
            f"""
            HelpButton {{
                background-color: {SURFACE_CONTROL};
                color: {TEXT_SOFT};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 9px;
                font-weight: bold;
                font-size: 11px;
                padding: 0px;
            }}
            HelpButton:hover {{
                background-color: {ACCENT};
                color: {ACCENT_INK};
                border-color: {ACCENT};
            }}
            """
        )

    def paintEvent(self, event):

        super().paintEvent(event)
