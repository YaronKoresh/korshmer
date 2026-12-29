import os

import pytest

from korshmer.project_management.project_backup import (
    cleanup_old_backups,
    copies_of,
)


def _copy(folder, name, age):
    path = folder / f"{name}.kproj"
    path.write_text("song", encoding="utf-8")
    os.utime(path, (1000 - age, 1000 - age))
    return path


def test_cleanup_leaves_the_backups_of_another_song(tmp_path):
    new = _copy(tmp_path, "Beat_backup_20260102_000000", 0)
    old = _copy(tmp_path, "Beat_backup_20260101_000000", 1)
    other = _copy(tmp_path, "Beat_backup_old_backup_20250101_000000", 5)

    cleanup_old_backups(tmp_path, "Beat", 1)

    assert new.exists() and other.exists()
    assert not old.exists()


@pytest.mark.parametrize("kind", ["backup", "snapshot"])
def test_a_song_lists_only_its_own_copies(tmp_path, kind):
    old = _copy(tmp_path, f"Beat_{kind}_20260101_000000", 1)
    new = _copy(tmp_path, f"Beat_{kind}_20260101_000000_2", 0)
    other = _copy(tmp_path, f"Beat_{kind}_old_{kind}_20260101_000000", 0)

    assert copies_of(tmp_path, "Beat", kind) == [new, old]
    assert copies_of(tmp_path, f"Beat_{kind}_old", kind) == [other]
