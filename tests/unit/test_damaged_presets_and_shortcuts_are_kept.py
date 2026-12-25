import pytest

from korshmer.services import preset_service
from korshmer.services.preset_service import PresetService
from korshmer.ui.managers.keyboard_shortcuts import KeyboardShortcutManager

BROKEN = '{"mine": {"grid": "1/8"} BROKEN'


@pytest.mark.parametrize("content", [BROKEN, "[1, 2]"])
def test_a_damaged_presets_file_is_kept(tmp_path, monkeypatch, content):
    path = tmp_path / "presets.json"
    path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(preset_service, "PRESETS_FILE", str(path))

    PresetService.save_all(PresetService.load_all())

    kept = tmp_path / "presets.json.damaged"
    assert kept.read_text(encoding="utf-8") == content
    assert list(PresetService.load_all()) == ["Default"]


@pytest.mark.parametrize("content", [BROKEN, "[1, 2]"])
def test_a_damaged_shortcuts_file_is_kept(tmp_path, content):
    path = tmp_path / "shortcuts_user.json"
    path.write_text(content, encoding="utf-8")
    manager = KeyboardShortcutManager(data_dir=tmp_path)

    assert manager.load_user_shortcuts() is False
    assert manager.save_preset("user") is True

    kept = tmp_path / "shortcuts_user.json.damaged"
    assert kept.read_text(encoding="utf-8") == content
