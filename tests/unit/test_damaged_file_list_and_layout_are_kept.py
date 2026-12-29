import pytest

from korshmer.services import file_management
from korshmer.services.file_management import FileManagementService
from korshmer.ui.managers.workspace import WINDOW_LAYOUT_FILE, WorkspaceManager

DAMAGED = ['["song.wav", "other', '"text"']


@pytest.mark.parametrize("content", DAMAGED)
def test_a_damaged_file_list_is_kept(tmp_path, monkeypatch, content):
    path = tmp_path / "inputs.json"
    path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(file_management, "INPUT_LIST_FILE", path)

    FileManagementService.save_file_list(FileManagementService.load_file_list())

    kept = tmp_path / "inputs.json.damaged"
    assert kept.read_text(encoding="utf-8") == content
    assert path.read_text(encoding="utf-8") == "[]"


@pytest.mark.parametrize("content", DAMAGED)
def test_a_damaged_window_layout_is_kept(tmp_path, content):
    path = tmp_path / WINDOW_LAYOUT_FILE
    path.write_text(content, encoding="utf-8")

    WorkspaceManager(data_dir=tmp_path).remember_layout_value("a", 1)

    kept = tmp_path / f"{WINDOW_LAYOUT_FILE}.damaged"
    assert kept.read_text(encoding="utf-8") == content


@pytest.mark.parametrize("ending", ["", "2"])
def test_kept_files_are_not_listed_as_results(ending):
    name = f"presets.json.damaged{ending}"
    assert FileManagementService.is_working_file(name)
