import os

from korshmer.utils import crash_reporter


def _boom():
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        return type(exc), exc, exc.__traceback__


def test_a_failed_report_leaves_no_temporary_file(tmp_path, monkeypatch):
    def refuse(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(crash_reporter.os, "replace", refuse)
    assert (
        crash_reporter.write_crash_report(*_boom(), reports_dir=tmp_path)
        is None
    )
    assert list(tmp_path.iterdir()) == []


def test_a_good_report_is_written(tmp_path):
    path = crash_reporter.write_crash_report(*_boom(), reports_dir=tmp_path)
    assert path is not None and os.path.exists(path)
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
