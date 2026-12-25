import shutil
from pathlib import Path

import pytest

from korshmer.project_management import asset_manager, cloud_sync
from korshmer.project_management.asset_manager import AssetManager
from korshmer.project_management.cloud_sync import CloudSyncManager


def _locked(src, dst):
    raise PermissionError("the file is open in another program")


def test_a_failed_copy_leaves_no_partial_asset(tmp_path, monkeypatch):
    song = tmp_path / "song.wav"
    song.write_bytes(b"x" * 100)
    manager = AssetManager(tmp_path)

    def full_disk(src, dst):
        Path(dst).write_bytes(b"x" * 10)
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copy2", full_disk)
    assert manager.add_asset(song) is None
    assert list(manager.assets_dir.iterdir()) == []


@pytest.mark.parametrize("save", ["_save_library", "_save_favorites"])
def test_a_failed_library_save_leaves_no_temporary_file(
    tmp_path, monkeypatch, save
):
    manager = AssetManager(tmp_path)
    monkeypatch.setattr(asset_manager.os, "replace", _locked)
    getattr(manager, save)()
    assert list(tmp_path.rglob("*.tmp")) == []


def test_a_failed_sync_state_save_leaves_no_temporary_file(
    tmp_path, monkeypatch
):
    manager = CloudSyncManager(tmp_path)
    monkeypatch.setattr(cloud_sync.os, "replace", _locked)
    manager._save_state()
    assert list(tmp_path.rglob("*.tmp")) == []
