from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import QApplication

from korshmer.ui.layout_config import (
    MAIN_WINDOW_HEIGHT,
    MAIN_WINDOW_MIN_HEIGHT,
    MAIN_WINDOW_MIN_WIDTH,
    MAIN_WINDOW_WIDTH,
)
from korshmer.ui.styling import (
    ACCENT,
    ACCENT_HOVER,
    ACCENT_INK,
    ACCENT_PRESSED,
    ACCENT_SOFT,
    HAIRLINE_STRONG,
    MAT_BG,
    MAT_BORDER,
    MAT_HOVER,
    MAT_PRIMARY,
    MAT_TEXT,
    SELECTION,
    SURFACE_BASE,
    SURFACE_CONTROL,
    SURFACE_DEEP,
    SURFACE_FIELD,
    SURFACE_PANEL,
    SURFACE_RAISED,
    TEXT_FAINT,
    TEXT_SOFT,
    UI_FONT_FAMILIES,
    UI_FONT_POINT_SIZE,
    WINDOW_EDGE,
    WINDOW_EDGE_WIDTH,
    WINDOW_FILL,
    WINDOW_RADIUS,
)
from korshmer.ui.theming.icons import ensure_icons, icon_path

OPAQUE_WIDGETS = (
    "QMenu, QComboBox QAbstractItemView, "
    "QDialog, QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, "
    "QDoubleSpinBox, QTableView, QTreeView, QHeaderView::section"
)


def build_main_stylesheet():
    ensure_icons()
    down = icon_path("down")
    down_off = icon_path("down-disabled")
    up = icon_path("up")
    up_off = icon_path("up-disabled")
    right = icon_path("right")
    check = icon_path("check")
    return f"""
            * {{
                background: transparent;
                background-color: transparent;
            }}

            QWidget {{
                color: {MAT_TEXT};
                font-size: 12px;
                selection-background-color: {SELECTION};
                selection-color: {MAT_TEXT};
            }}

            QWidget:disabled {{
                color: {TEXT_FAINT};
            }}

            {OPAQUE_WIDGETS} {{
                background: {SURFACE_FIELD};
                background-color: {SURFACE_FIELD};
            }}

            QWidget#titleBar {{
                background-color: {SURFACE_DEEP};
                border-bottom: 1px solid {MAT_BORDER};
                border-top-left-radius: {WINDOW_RADIUS}px;
                border-top-right-radius: {WINDOW_RADIUS}px;
            }}
            QWidget#titleBar[framed="false"] {{
                border-radius: 0px;
            }}
            QWidget#browserPanel {{
                background-color: {SURFACE_PANEL};
            }}
            QWidget#browserHeader {{
                border-bottom: 1px solid {MAT_BORDER};
            }}
            QWidget#editorPanel {{
                background-color: {SURFACE_BASE};
            }}
            QFrame#transportBar {{
                background-color: {SURFACE_DEEP};
                border-top: 1px solid {MAT_BORDER};
            }}
            MaterialCard {{
                background-color: {SURFACE_RAISED};
                border: 1px solid {MAT_BORDER};
                border-radius: 6px;
            }}
            QLabel#sectionLabel {{
                color: {TEXT_FAINT};
                font-size: 10px;
                font-weight: 600;
                letter-spacing: 1px;
            }}
            QLabel#hintLabel {{
                color: {TEXT_SOFT};
                font-size: 11px;
            }}

            QMenuBar {{
                background: transparent;
                color: {TEXT_SOFT};
                border: none;
            }}
            QMenuBar::item {{
                background: transparent;
                color: {TEXT_SOFT};
                padding: 5px 10px;
                border-radius: 4px;
            }}
            QMenuBar::item:selected, QMenuBar::item:pressed {{
                background-color: {SURFACE_CONTROL};
                color: {MAT_TEXT};
            }}

            QMenu {{
                background-color: {SURFACE_RAISED};
                color: {MAT_TEXT};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 6px;
                padding: 4px;
            }}
            QMenu::item {{
                background: transparent;
                color: {MAT_TEXT};
                padding: 6px 28px 6px 14px;
                border-radius: 4px;
                margin: 1px 0px;
            }}
            QMenu::item:selected {{
                background-color: {ACCENT_SOFT};
                color: {MAT_TEXT};
            }}
            QMenu::item:disabled {{
                background: transparent;
                color: {TEXT_FAINT};
            }}
            QMenu::separator {{
                height: 1px;
                background: {MAT_BORDER};
                margin: 4px 8px;
            }}
            QMenu::right-arrow {{
                image: url("{right}");
                width: 10px;
                height: 10px;
                margin-right: 6px;
            }}
            QMenu::indicator {{
                width: 14px;
                height: 14px;
                margin-left: 6px;
            }}

            QMessageBox, QDialog {{
                background: {SURFACE_PANEL};
                background-color: {SURFACE_PANEL};
            }}
            QMessageBox {{
                border: 1px solid {MAT_BORDER};
            }}
            QMessageBox QLabel {{
                color: {MAT_TEXT};
                background: none;
                background-color: transparent;
                font-weight: normal;
            }}
            QMessageBox QPushButton {{
                background-color: {SURFACE_CONTROL};
                color: {MAT_TEXT};
                border: 1px solid {HAIRLINE_STRONG};
                padding: 5px 15px;
                border-radius: 4px;
                min-width: 64px;
            }}
            QMessageBox QPushButton:hover {{
                background: {MAT_HOVER};
                background-color: {MAT_HOVER};
            }}

            QTabWidget {{
                background: transparent;
                border: none;
            }}
            QTabWidget::pane {{
                background: {MAT_BG};
                border: 1px solid {MAT_BORDER};
                border-radius: 6px;
                top: -1px;
            }}
            QTabBar {{
                background: transparent;
                qproperty-drawBase: 0;
            }}
            QTabBar::tab {{
                background: transparent;
                color: {TEXT_SOFT};
                padding: 6px 14px;
                margin-right: 2px;
                border: none;
                border-bottom: 2px solid transparent;
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 1px;
            }}
            QTabBar::tab:hover {{
                color: {MAT_TEXT};
                background: {SURFACE_RAISED};
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }}
            QTabBar::tab:selected {{
                color: {MAT_TEXT};
                border-bottom: 2px solid {MAT_PRIMARY};
            }}

            QMainWindow {{
                background: transparent;
                background-color: transparent;
                border: none;
                border-color: transparent;
            }}

            QPushButton {{
                background-color: {SURFACE_CONTROL};
                color: {MAT_TEXT};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 4px;
                padding: 3px 8px;
                outline: none;
            }}
            QPushButton:hover {{
                background-color: {MAT_HOVER};
            }}
            QPushButton:pressed {{
                background-color: {SURFACE_FIELD};
            }}
            QPushButton:checked {{
                background-color: {ACCENT_SOFT};
                color: {ACCENT_HOVER};
                border-color: {MAT_PRIMARY};
            }}
            QPushButton:disabled {{
                color: {TEXT_FAINT};
                border-color: {MAT_BORDER};
            }}
            QToolButton {{
                background: transparent;
                color: {MAT_TEXT};
                border: 1px solid transparent;
                border-radius: 4px;
                padding: 3px;
            }}
            QToolButton:hover {{
                background-color: {SURFACE_CONTROL};
                border-color: {HAIRLINE_STRONG};
            }}

            QListWidget, QListView, QTreeView, QTableView {{
                outline: none;
                color: {MAT_TEXT};
                background: {SURFACE_FIELD};
                background-color: {SURFACE_FIELD};
                alternate-background-color: {SURFACE_BASE};
                border: 1px solid {MAT_BORDER};
                border-radius: 4px;
                padding: 2px;
            }}
            QListWidget::item, QListView::item {{
                padding: 4px 6px;
                margin: 1px;
                border-radius: 3px;
                border: none;
            }}
            QListWidget::item:hover, QListView::item:hover,
            QTreeView::item:hover, QTableView::item:hover {{
                background-color: {SURFACE_RAISED};
            }}
            QListWidget::item:selected, QListView::item:selected,
            QTreeView::item:selected, QTableView::item:selected {{
                background-color: {SELECTION};
                color: {MAT_TEXT};
            }}
            QHeaderView::section {{
                background-color: {SURFACE_RAISED};
                color: {TEXT_SOFT};
                border: none;
                border-right: 1px solid {MAT_BORDER};
                border-bottom: 1px solid {MAT_BORDER};
                padding: 4px 6px;
            }}

            QLineEdit, QTextEdit, QPlainTextEdit {{
                background-color: {SURFACE_FIELD};
                color: {MAT_TEXT};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 4px;
                padding: 4px 6px;
            }}
            QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {{
                border-color: {MAT_PRIMARY};
            }}

            QSpinBox, QDoubleSpinBox {{
                background-color: {SURFACE_FIELD};
                color: {MAT_TEXT};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 4px;
                padding: 3px 18px 3px 6px;
            }}
            QSpinBox[buttonSymbols="2"], QDoubleSpinBox[buttonSymbols="2"] {{
                padding: 3px 4px;
            }}
            QSpinBox:focus, QDoubleSpinBox:focus {{
                border-color: {MAT_PRIMARY};
            }}
            QSpinBox::up-button, QDoubleSpinBox::up-button,
            QSpinBox::down-button, QDoubleSpinBox::down-button {{
                background: transparent;
                border: none;
                width: 16px;
            }}
            QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
            QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
                background: {SURFACE_CONTROL};
            }}
            QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
                image: url("{up}");
                width: 8px;
                height: 8px;
            }}
            QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{
                image: url("{up_off}");
            }}
            QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
                image: url("{down}");
                width: 8px;
                height: 8px;
            }}
            QSpinBox::down-arrow:disabled,
            QDoubleSpinBox::down-arrow:disabled {{
                image: url("{down_off}");
            }}

            QComboBox {{
                min-width: 64px;
                background-color: {SURFACE_CONTROL};
                color: {MAT_TEXT};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 4px;
                padding: 3px 20px 3px 6px;
            }}
            QComboBox:hover {{
                background-color: {MAT_HOVER};
            }}
            QComboBox:focus, QComboBox:on {{
                border-color: {MAT_PRIMARY};
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: center right;
                width: 18px;
                border: none;
                background: transparent;
            }}
            QComboBox::down-arrow {{
                image: url("{down}");
                width: 10px;
                height: 10px;
            }}
            QComboBox::down-arrow:disabled {{
                image: url("{down_off}");
            }}
            QComboBox QAbstractItemView {{
                background-color: {SURFACE_RAISED};
                color: {MAT_TEXT};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 4px;
                padding: 2px;
                outline: none;
                selection-background-color: {ACCENT_SOFT};
                selection-color: {MAT_TEXT};
            }}

            QScrollArea, QScrollArea > QWidget > QWidget {{
                background: transparent;
                border: none;
            }}
            QScrollBar:horizontal {{
                border: none;
                background: transparent;
                height: 10px;
                margin: 0px;
            }}
            QScrollBar::handle:horizontal {{
                background: {SURFACE_CONTROL};
                min-width: 24px;
                border-radius: 4px;
                margin: 2px;
            }}
            QScrollBar::handle:horizontal:hover {{
                background: {MAT_HOVER};
            }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
                width: 0px;
            }}
            QScrollBar::add-page, QScrollBar::sub-page {{
                background: transparent;
            }}

            QScrollBar:vertical {{
                border: none;
                background: transparent;
                width: 10px;
                margin: 0px;
            }}
            QScrollBar::handle:vertical {{
                background: {SURFACE_CONTROL};
                min-height: 24px;
                border-radius: 4px;
                margin: 2px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: {MAT_HOVER};
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}

            QSlider {{
                background: transparent;
            }}
            QSlider::groove:horizontal {{
                height: 4px;
                background: {SURFACE_FIELD};
                border: 1px solid {MAT_BORDER};
                border-radius: 2px;
            }}
            QSlider::sub-page:horizontal {{
                background: {MAT_PRIMARY};
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: {MAT_TEXT};
                border: 2px solid {SURFACE_DEEP};
                width: 12px;
                height: 12px;
                margin: -6px 0;
                border-radius: 8px;
            }}
            QSlider::handle:horizontal:hover {{
                background: {ACCENT_HOVER};
            }}
            QSlider::groove:vertical {{
                width: 4px;
                background: {SURFACE_FIELD};
                border: 1px solid {MAT_BORDER};
                border-radius: 2px;
            }}
            QSlider::add-page:vertical {{
                background: {MAT_PRIMARY};
                border-radius: 2px;
            }}
            QSlider::handle:vertical {{
                background: {MAT_TEXT};
                border: 2px solid {SURFACE_DEEP};
                width: 12px;
                height: 12px;
                margin: 0 -6px;
                border-radius: 8px;
            }}

            QProgressBar {{
                background-color: {SURFACE_FIELD};
                color: {MAT_TEXT};
                border: 1px solid {MAT_BORDER};
                border-radius: 4px;
                text-align: center;
                height: 12px;
            }}
            QProgressBar::chunk {{
                background-color: {MAT_PRIMARY};
                border-radius: 3px;
            }}

            QToolTip {{
                color: {MAT_TEXT};
                background-color: {SURFACE_RAISED};
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 4px;
                padding: 5px 7px;
            }}

            QGroupBox {{
                border: 1px solid {MAT_BORDER};
                border-radius: 6px;
                margin-top: 14px;
                padding-top: 6px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: {TEXT_SOFT};
            }}

            QCheckBox {{
                spacing: 8px;
            }}
            QCheckBox::indicator {{
                width: 14px;
                height: 14px;
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 3px;
                background-color: {SURFACE_FIELD};
            }}
            QCheckBox::indicator:hover {{
                border-color: {MAT_PRIMARY};
            }}
            QCheckBox::indicator:checked {{
                background-color: {MAT_PRIMARY};
                border-color: {MAT_PRIMARY};
                image: url("{check}");
            }}

            QRadioButton {{
                spacing: 8px;
            }}
            QRadioButton::indicator {{
                width: 14px;
                height: 14px;
                border: 1px solid {HAIRLINE_STRONG};
                border-radius: 8px;
                background-color: {SURFACE_FIELD};
            }}
            QRadioButton::indicator:hover {{
                border-color: {MAT_PRIMARY};
            }}
            QRadioButton::indicator:checked {{
                width: 6px;
                height: 6px;
                border: 5px solid {MAT_PRIMARY};
                border-radius: 8px;
                background-color: {ACCENT_INK};
            }}

            QSplitter::handle {{
                background-color: {SURFACE_DEEP};
            }}
            QSplitter::handle:hover {{
                background-color: {MAT_PRIMARY};
            }}

            QStatusBar {{
                background-color: {SURFACE_DEEP};
                color: {TEXT_SOFT};
                border-top: 1px solid {MAT_BORDER};
            }}
        """


def studio_palette():
    palette = QPalette()
    colors = {
        QPalette.Window: SURFACE_BASE,
        QPalette.WindowText: MAT_TEXT,
        QPalette.Base: SURFACE_FIELD,
        QPalette.AlternateBase: SURFACE_PANEL,
        QPalette.ToolTipBase: SURFACE_RAISED,
        QPalette.ToolTipText: MAT_TEXT,
        QPalette.PlaceholderText: TEXT_FAINT,
        QPalette.Text: MAT_TEXT,
        QPalette.Button: SURFACE_CONTROL,
        QPalette.ButtonText: MAT_TEXT,
        QPalette.BrightText: ACCENT_HOVER,
        QPalette.Light: HAIRLINE_STRONG,
        QPalette.Midlight: SURFACE_CONTROL,
        QPalette.Mid: SURFACE_RAISED,
        QPalette.Dark: SURFACE_DEEP,
        QPalette.Shadow: "#000000",
        QPalette.Highlight: ACCENT,
        QPalette.HighlightedText: ACCENT_INK,
        QPalette.Link: ACCENT,
        QPalette.LinkVisited: ACCENT_PRESSED,
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor(TEXT_FAINT))
    return palette


def apply_studio_style(app):
    app.setStyle("Fusion")
    app.setPalette(studio_palette())
    font = QFont()
    font.setFamilies(list(UI_FONT_FAMILIES))
    font.setPointSize(UI_FONT_POINT_SIZE)
    font.setStyleHint(QFont.SansSerif)
    app.setFont(font)


def initial_window_size():
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return MAIN_WINDOW_WIDTH, MAIN_WINDOW_HEIGHT
    area = screen.availableGeometry()
    return (
        max(MAIN_WINDOW_MIN_WIDTH, min(MAIN_WINDOW_WIDTH, area.width() - 40)),
        max(
            MAIN_WINDOW_MIN_HEIGHT, min(MAIN_WINDOW_HEIGHT, area.height() - 40)
        ),
    )


def _framed(window):
    return not (window.isMaximized() or window.isFullScreen())


def frame_margin(window):
    return WINDOW_EDGE_WIDTH if _framed(window) else 0


def paint_window_frame(window, painter):
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setCompositionMode(QPainter.CompositionMode_Source)
    rect = QRectF(window.rect())
    if not _framed(window):
        painter.fillRect(rect, WINDOW_FILL)
        return
    half = WINDOW_EDGE_WIDTH / 2
    path = QPainterPath()
    path.addRoundedRect(
        rect.adjusted(half, half, -half, -half), WINDOW_RADIUS, WINDOW_RADIUS
    )
    painter.fillRect(rect, Qt.transparent)
    painter.fillPath(path, WINDOW_FILL)
    painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
    painter.setPen(QPen(WINDOW_EDGE, WINDOW_EDGE_WIDTH))
    painter.drawPath(path)


def update_frame_margin(window):
    central = window.centralWidget()
    layout = central.layout() if central is not None else None
    if layout is not None:
        m = frame_margin(window)
        layout.setContentsMargins(m, m, m, m)


def drag_window_to(window, global_pos):
    grab = window.drag_pos
    if grab is None:
        return
    if not _framed(window):
        press = grab + window.frameGeometry().topLeft()
        if (global_pos - press).manhattanLength() < (
            QApplication.startDragDistance()
        ):
            return
        share = grab.x() / max(1, window.width())

        normal = window.normalGeometry()
        width = normal.width() if normal.width() > 0 else window.width()
        window.showNormal()
        grab = QPoint(int(round(share * width)), grab.y())
        window.drag_pos = grab
    window.move(global_pos - grab)


def init_window_chrome(window):
    window.setWindowTitle("KORSHMER")
    window.resize(*initial_window_size())
    window.setLayoutDirection(Qt.LeftToRight)
    window.setWindowFlags(Qt.FramelessWindowHint)
    window.setAttribute(Qt.WA_TranslucentBackground)
    window.metal_texture = None
    window.resize_margin = 10
    window.resize_direction = None
    window.drag_pos = None
    window.start_geometry = None
    window.moving_window = False
    window.setAttribute(Qt.WA_Hover)
    QApplication.instance().installEventFilter(window)

    window.setStyleSheet(build_main_stylesheet())
