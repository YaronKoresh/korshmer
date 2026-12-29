import math

from PySide6.QtGui import (
    QColor,
    QFont,
    QGradient,
    QLinearGradient,
    QRadialGradient,
)


def argb(rgba_hex):
    if rgba_hex.startswith("#"):
        rgba_hex = rgba_hex[1:]
    if len(rgba_hex) != 8:
        return "#" + rgba_hex
    r = rgba_hex[0:2]
    g = rgba_hex[2:4]
    b = rgba_hex[4:6]
    a = rgba_hex[6:8]
    argb_hex = f"#{a}{r}{g}{b}"
    return argb_hex


SURFACE_DEEP = "#121418"
SURFACE_BASE = "#181B20"
SURFACE_PANEL = "#1F2329"
SURFACE_RAISED = "#272C33"
SURFACE_CONTROL = "#2F353D"
SURFACE_HOVER = "#3A414B"
SURFACE_FIELD = "#101216"
HAIRLINE = "#2C3138"
HAIRLINE_STRONG = "#3C434D"
TEXT_STRONG = "#E8EBEF"
TEXT_SOFT = "#A3ABB6"
TEXT_FAINT = "#9098A4"
RECORD_INK = "#FF8A90"
ACCENT = "#FF9A3D"
ACCENT_HOVER = "#FFB066"
ACCENT_PRESSED = "#E5822A"
ACCENT_INK = "#1B1206"
ACCENT_SOFT = "#4A3420"
SELECTION = "#3D5A80"
EDITOR_CANVAS = "#1A1D22"
UI_FONT_FAMILIES = (
    "Segoe UI Variable Text",
    "Segoe UI",
    "Inter",
    "SF Pro Text",
    "Helvetica Neue",
    "Noto Sans",
    "Ubuntu",
    "Cantarell",
    "DejaVu Sans",
)
UI_FONT_POINT_SIZE = 9
MONO_FONT_FAMILIES = (
    "Cascadia Mono",
    "JetBrains Mono",
    "SF Mono",
    "Menlo",
    "Consolas",
    "DejaVu Sans Mono",
)

MAT_TEXT = TEXT_STRONG
MAT_BG = SURFACE_PANEL
MAT_HOVER = SURFACE_HOVER
MAT_PRIMARY = ACCENT
MAT_SUCCESS = "#3CCB7F"
MAT_WARNING = "#F2C14E"
MAT_ERROR = "#F0545C"
MAT_BORDER = HAIRLINE


WINDOW_FILL = QColor(SURFACE_BASE)
WINDOW_EDGE = QColor("#050608")
WINDOW_EDGE_WIDTH = 1
WINDOW_RADIUS = 6

LCD_BACKGROUND = "#0B0D10"
LCD_TEXT = "#7CF2A4"

BPM_SPINBOX_NORMAL = f"""
    QSpinBox {{
        background-color: {SURFACE_FIELD};
        color: {LCD_TEXT};
        padding: 5px;
        border-radius: 4px;
        border: 1px solid {HAIRLINE_STRONG};
        font-size: 14px;
        font-weight: bold;
    }}
    QSpinBox:hover {{ border-color: {ACCENT}; }}
"""

BPM_SPINBOX_HIGHLIGHTED = f"""
    QSpinBox {{
        background-color: {ACCENT_SOFT};
        color: {LCD_TEXT};
        padding: 5px;
        border-radius: 4px;
        border: 2px solid {ACCENT};
        font-size: 14px;
        font-weight: bold;
    }}
    QSpinBox:hover {{ border-color: {ACCENT_HOVER}; }}
"""


def ui_font(point_size=UI_FONT_POINT_SIZE, bold=False, mono=False):
    font = QFont()
    font.setFamilies(list(MONO_FONT_FAMILIES if mono else UI_FONT_FAMILIES))
    font.setStyleHint(QFont.Monospace if mono else QFont.SansSerif)
    font.setPointSizeF(point_size)
    font.setBold(bold)
    return font


def css_font_families(families=UI_FONT_FAMILIES):
    return ", ".join(f"'{name}'" for name in families) + ", sans-serif"


def gradient(*stops, deg=-1):
    if deg == -1:
        g = QRadialGradient(0.5, 0.5, 0.5)
    else:
        angle_rad = math.radians((deg - 90) % 360)
        r = 0.7071
        x1 = 0.5 - r * math.cos(angle_rad)
        y1 = 0.5 - r * math.sin(angle_rad)
        x2 = 0.5 + r * math.cos(angle_rad)
        y2 = 0.5 + r * math.sin(angle_rad)
        g = QLinearGradient(x1, y1, x2, y2)
    g.setCoordinateMode(QGradient.ObjectBoundingMode)
    parsed_stops = []
    for s in stops:
        if (
            isinstance(s, (tuple, list))
            and len(s) == 2
            and isinstance(s[0], (int, float))
        ):
            parsed_stops.append({"pos": float(s[0]), "col": QColor(s[1])})
        else:
            col_val = s[1] if (isinstance(s, tuple) and len(s) == 2) else s
            parsed_stops.append({"pos": None, "col": QColor(col_val)})
    if not parsed_stops:
        return g
    if parsed_stops[0]["pos"] is None:
        parsed_stops[0]["pos"] = 0.0
    if parsed_stops[-1]["pos"] is None:
        parsed_stops[-1]["pos"] = 1.0
    i = 0
    while i < len(parsed_stops) - 1:
        curr = parsed_stops[i]
        j = i + 1
        while j < len(parsed_stops) and parsed_stops[j]["pos"] is None:
            j += 1
        if j < len(parsed_stops):
            start_pos = curr["pos"]
            end_pos = parsed_stops[j]["pos"]
            steps = j - i
            step_size = (end_pos - start_pos) / steps
            for k in range(1, steps):
                parsed_stops[i + k]["pos"] = start_pos + (k * step_size)
        i = j
    for item in parsed_stops:
        g.setColorAt(item["pos"], item["col"])
    return g
