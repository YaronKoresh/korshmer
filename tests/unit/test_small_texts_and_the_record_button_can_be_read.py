import pytest
from PySide6.QtGui import QColor

from korshmer.ui import styling


def _light(name):
    parts = QColor(name).getRgbF()[:3]
    red, green, blue = (
        part / 12.92 if part <= 0.03928 else ((part + 0.055) / 1.055) ** 2.4
        for part in parts
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(text, background):
    dark, bright = sorted((_light(text), _light(background)))
    return (bright + 0.05) / (dark + 0.05)


@pytest.mark.parametrize(
    ("text", "background"),
    [
        (styling.TEXT_FAINT, styling.SURFACE_DEEP),
        (styling.TEXT_FAINT, styling.SURFACE_BASE),
        (styling.TEXT_FAINT, styling.SURFACE_PANEL),
        (styling.TEXT_FAINT, styling.SURFACE_RAISED),
        (styling.TEXT_SOFT, styling.SURFACE_CONTROL),
        (styling.TEXT_STRONG, styling.SURFACE_CONTROL),
        (styling.RECORD_INK, styling.SURFACE_CONTROL),
    ],
)
def test_text_stands_out_from_what_is_behind_it(text, background):
    assert _contrast(text, background) >= 4.5
