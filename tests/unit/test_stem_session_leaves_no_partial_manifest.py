import pytest

from korshmer.audio_processing import stem_session
from korshmer.audio_processing.stem_session import StemSession


def test_a_failed_manifest_save_leaves_no_temporary_file(tmp_path, monkeypatch):
    session = StemSession(source_path="song.wav", output_dir=str(tmp_path))

    def locked(src, dst):
        raise PermissionError("the manifest is open in another program")

    monkeypatch.setattr(stem_session.os, "replace", locked)
    with pytest.raises(PermissionError):
        session.save()
    assert list(tmp_path.iterdir()) == []
