import logging
import tempfile
from pathlib import Path

from korshmer.ui.styling import ACCENT_INK, TEXT_FAINT, TEXT_SOFT

ICON_FOLDER_NAME = "korshmer-ui-icons"

_CHEVRON = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10' "
    "viewBox='0 0 10 10'><path d='{path}' fill='none' stroke='{color}' "
    "stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)
_CHECK = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='12' height='12' "
    "viewBox='0 0 12 12'><path d='M2.5 6.3 L5 8.6 L9.6 3.4' fill='none' "
    "stroke='{color}' stroke-width='1.9' stroke-linecap='round' "
    "stroke-linejoin='round'/></svg>"
)
DOWN = "M2 3.5 L5 6.5 L8 3.5"
UP = "M2 6.5 L5 3.5 L8 6.5"
RIGHT = "M3.5 2 L6.5 5 L3.5 8"

ICONS = {
    "down": _CHEVRON.format(path=DOWN, color=TEXT_SOFT),
    "down-disabled": _CHEVRON.format(path=DOWN, color=TEXT_FAINT),
    "up": _CHEVRON.format(path=UP, color=TEXT_SOFT),
    "up-disabled": _CHEVRON.format(path=UP, color=TEXT_FAINT),
    "right": _CHEVRON.format(path=RIGHT, color=TEXT_SOFT),
    "check": _CHECK.format(color=ACCENT_INK),
}


def icon_folder():
    return Path(tempfile.gettempdir()) / ICON_FOLDER_NAME


def icon_path(name):
    return (icon_folder() / f"{name}.svg").as_posix()


def ensure_icons():
    folder = icon_folder()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name, svg in ICONS.items():
            path = folder / f"{name}.svg"
            if not path.exists() or path.read_text(encoding="utf-8") != svg:
                path.write_text(svg, encoding="utf-8")
    except OSError as e:
        logging.warning(f"Could not write interface icons: {e}")
        return False
    return True
