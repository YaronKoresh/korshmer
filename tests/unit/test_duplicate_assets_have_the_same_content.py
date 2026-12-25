from korshmer.project_management.asset_manager import AssetManager


def _add(manager, folder, name, content):
    path = folder / name
    path.write_bytes(content)
    return manager.add_asset(path)


def test_files_of_one_size_with_other_content_are_not_duplicates(tmp_path):
    manager = AssetManager(tmp_path)
    _add(manager, tmp_path, "kick.bin", b"aaaa")
    _add(manager, tmp_path, "snare.bin", b"bbbb")
    assert manager.find_duplicates() == []


def test_files_with_the_same_content_are_duplicates(tmp_path):
    manager = AssetManager(tmp_path)
    first = _add(manager, tmp_path, "kick.bin", b"aaaa")
    _add(manager, tmp_path, "snare.bin", b"bbbb")
    second = _add(manager, tmp_path, "kick copy.bin", b"aaaa")
    assert manager.find_duplicates() == [[first, second]]


def test_a_missing_file_is_not_a_duplicate(tmp_path):
    manager = AssetManager(tmp_path)
    first = _add(manager, tmp_path, "one.bin", b"aaaa")
    _add(manager, tmp_path, "two.bin", b"aaaa")
    (manager.assets_dir / "one.bin").unlink()
    assert first in manager.asset_library
    assert manager.find_duplicates() == []
