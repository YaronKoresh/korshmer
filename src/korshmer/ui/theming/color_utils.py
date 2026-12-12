import math

from PySide6.QtGui import QColor, QGradient, QLinearGradient, QRadialGradient

from korshmer.ui.styling import (
    BPM_SPINBOX_HIGHLIGHTED,
    BPM_SPINBOX_NORMAL,
    MAT_BG,
    MAT_BORDER,
    MAT_ERROR,
    MAT_HOVER,
    MAT_PRIMARY,
    MAT_SUCCESS,
    MAT_TEXT,
    MAT_WARNING,
    SURFACE_CONTROL,
)

__all__ = [
    "BEAT_INDICATOR_OFF",
    "BEAT_INDICATOR_ON",
    "BPM_SPINBOX_HIGHLIGHTED",
    "BPM_SPINBOX_NORMAL",
    "MAT_BG",
    "MAT_BORDER",
    "MAT_ERROR",
    "MAT_HOVER",
    "MAT_PRIMARY",
    "MAT_SUCCESS",
    "MAT_TEXT",
    "MAT_WARNING",
    "argb",
    "gradient",
]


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


BEAT_INDICATOR_OFF = f"background-color: {SURFACE_CONTROL}; border-radius: 8px;"
BEAT_INDICATOR_ON = f"background-color: {MAT_PRIMARY}; border-radius: 8px;"
