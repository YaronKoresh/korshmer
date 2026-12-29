import json

import pytest

from korshmer.project_management.asset_manager import AssetManager


def _library(tmp_path, entry):
    folder = tmp_path / "saved_data"
    folder.mkdir()
    (folder / "asset_library.json").write_text(
        json.dumps({"id": entry}), encoding="utf-8"
    )
    return AssetManager(tmp_path)


@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"name": None, "tags": None, "size": None, "type": None},
        {"name": 5, "tags": [None, 3], "size": "big", "type": []},
        {"usage_count": "many", "used_in_projects": None},
    ],
)
def test_a_damaged_entry_does_not_break_the_library(tmp_path, entry):
    manager = _library(tmp_path, entry)

    assert manager.get_all_tags() == []
    assert manager.search_assets("kick") == []
    assert manager.get_asset_stats()["total_size"] == 0
    manager.track_usage("id", "song")
    assert manager.asset_library["id"]["usage_count"] == 1
    assert manager.asset_library["id"]["used_in_projects"] == ["song"]


def test_a_good_entry_is_kept_as_it_was(tmp_path):
    entry = {
        "id": "id",
        "name": "kick.wav",
        "path": "kick.wav",
        "type": "audio",
        "size": 4,
        "tags": ["drum"],
        "metadata": {"channels": 2},
        "usage_count": 3,
        "used_in_projects": ["song"],
    }
    assert _library(tmp_path, entry).asset_library == {"id": entry}
