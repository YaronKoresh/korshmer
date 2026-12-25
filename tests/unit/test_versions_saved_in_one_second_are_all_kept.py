from datetime import datetime

from korshmer.project_management import project_backup


class _OneSecond(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 1, 1, 12, 0, 0)


def test_versions_saved_in_one_second_get_their_own_files(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(project_backup, "datetime", _OneSecond)
    song = tmp_path / "Beat.kproj"
    names = []
    for _ in range(3):
        path = project_backup.snapshot_path_for(song, tmp_path)
        path.write_text("version", encoding="utf-8")
        names.append(path.name)
    assert names == [
        "Beat_snapshot_20260101_120000.kproj",
        "Beat_snapshot_20260101_120000_2.kproj",
        "Beat_snapshot_20260101_120000_3.kproj",
    ]
