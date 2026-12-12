import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from korshmer.core.window_initializer import (
    apply_studio_style,
    build_main_stylesheet,
)
from korshmer.ui.managers.context_menu import ContextMenuManager
from korshmer.ui.styling import SURFACE_BASE, TEXT_STRONG
from korshmer.ui.theming.icons import ICONS, icon_path


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


def _lightness(color):
    return QColor(color).lightnessF()


def _shown_menu(qapp, menu):
    menu.popup(QPoint(40, 40))
    for _ in range(5):
        qapp.processEvents()
    return menu


def _item_pixels(menu, action):
    image = menu.grab().toImage()
    rect = menu.actionGeometry(action).adjusted(2, 2, -2, -2)
    return [
        image.pixelColor(x, y)
        for x in range(rect.left(), rect.right())
        for y in range(rect.top(), rect.bottom())
    ]


@pytest.mark.parametrize("hovered", [0, 1, 3])
def test_a_hovered_context_menu_item_stays_dark_and_readable(qapp, hovered):
    host = QWidget()
    host.setStyleSheet(build_main_stylesheet())
    menu = ContextMenuManager().create_piano_roll_menu(host)
    _shown_menu(qapp, menu)
    actions = [a for a in menu.actions() if not a.isSeparator()]
    menu.setActiveAction(actions[hovered])
    for _ in range(3):
        qapp.processEvents()

    pixels = _item_pixels(menu, actions[hovered])
    white = sum(1 for p in pixels if min(p.red(), p.green(), p.blue()) > 230)
    lightness = sorted(p.lightnessF() for p in pixels)

    assert white / len(pixels) < 0.05
    assert lightness[len(lightness) // 2] < 0.4
    assert lightness[-1] - lightness[len(lightness) // 2] > 0.4
    menu.close()
    host.deleteLater()


def test_menu_hover_rule_sets_both_background_and_text(qapp):
    css = build_main_stylesheet()
    start = css.index("QMenu::item:selected {")
    rule = css[start : css.index("}", start)]
    assert "background-color:" in rule
    assert f"color: {TEXT_STRONG}" in rule


def test_studio_style_gives_the_app_a_dark_palette(qapp):
    old_style = qapp.style().name()
    old_palette = QPalette(qapp.palette())
    old_font = qapp.font()
    try:
        apply_studio_style(qapp)
        palette = qapp.palette()
        assert qapp.style().name().lower() == "fusion"
        assert palette.color(QPalette.Window) == QColor(SURFACE_BASE)
        assert _lightness(palette.color(QPalette.Window)) < 0.2
        assert _lightness(palette.color(QPalette.WindowText)) > 0.8
    finally:
        qapp.setStyle(old_style)
        qapp.setPalette(old_palette)
        qapp.setFont(old_font)


def test_arrow_and_check_icons_exist_for_the_stylesheet(qapp):
    css = build_main_stylesheet()
    for name in ICONS:
        path = icon_path(name)
        assert Path(path).is_file()
    for name in ("down", "up", "right", "check"):
        assert f'url("{icon_path(name)}")' in css


def test_stylesheet_has_no_light_material_leftovers():
    css = build_main_stylesheet().lower()
    for leftover in ("white;", "#ffffff", "tahoma", "#e8f0fe"):
        assert leftover not in css
