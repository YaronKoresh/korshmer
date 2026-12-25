import json

import pytest

from korshmer.midi.controller_mapping import ControllerMapping
from korshmer.midi.mapping_store import ControllerMappingStore
from korshmer.project_management.asset_manager import AssetManager
from korshmer.project_management.export_manager import ExportManager
from korshmer.utils.damaged_file import keep_damaged_file

BROKEN = '{"mine": {"name": "kept"} BROKEN'


@pytest.mark.parametrize(
    ("name", "manager", "save"),
    [
        ("asset_library.json", AssetManager, "_save_library"),
        ("favorites.json", AssetManager, "_save_favorites"),
        ("export_presets.json", ExportManager, "_save_presets"),
    ],
)
def test_saving_after_a_damaged_load_keeps_the_old_file(
    tmp_path, name, manager, save
):
    folder = tmp_path / "saved_data"
    folder.mkdir()
    (folder / name).write_text(BROKEN, encoding="utf-8")

    getattr(manager(tmp_path), save)()

    assert (folder / f"{name}.damaged").read_text(encoding="utf-8") == BROKEN
    json.loads((folder / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("content", [BROKEN, "[1, 2]"])
def test_saving_a_mapping_keeps_a_damaged_mappings_file(tmp_path, content):
    path = tmp_path / "mappings.json"
    path.write_text(content, encoding="utf-8")

    ControllerMappingStore(path).save("pad", ControllerMapping())

    kept = tmp_path / "mappings.json.damaged"
    assert kept.read_text(encoding="utf-8") == content
    assert ControllerMappingStore(path).device_names() == ["pad"]


def test_mappings_that_cannot_be_read_now_are_not_overwritten(
    tmp_path, monkeypatch
):
    path = tmp_path / "mappings.json"
    path.write_text('{"pad": {}}', encoding="utf-8")
    store = ControllerMappingStore(path)

    def locked(*args, **kwargs):
        raise PermissionError("the file is open in another program")

    monkeypatch.setattr("builtins.open", locked)
    with pytest.raises(PermissionError):
        store.save("keys", ControllerMapping())
    assert store.device_names() == []
    monkeypatch.undo()
    assert store.device_names() == ["pad"]


def test_an_earlier_damaged_copy_is_not_replaced(tmp_path):
    path = tmp_path / "mappings.json"
    for content in ("first", "second"):
        path.write_text(content, encoding="utf-8")
        keep_damaged_file(path)
    assert (tmp_path / "mappings.json.damaged").read_text() == "first"
    assert (tmp_path / "mappings.json.damaged2").read_text() == "second"
