import json
import os

import pytest

from korshmer.utils import audio_host

BROKEN = '{"buffer_size": 512, "output_device": "Studio'


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "audio_host.json"
    monkeypatch.setattr(audio_host, "AUDIO_HOST_FILE", path)
    return path


@pytest.mark.parametrize("content", [BROKEN, "[1, 2]"])
def test_a_damaged_settings_file_is_kept(settings_file, content):
    settings_file.write_text(content, encoding="utf-8")

    audio_host._write_setting("host", "default")

    kept = settings_file.with_name("audio_host.json.damaged")
    assert kept.read_text(encoding="utf-8") == content
    assert json.loads(settings_file.read_text("utf-8")) == {"host": "default"}


def test_a_failed_save_leaves_the_old_settings(settings_file, monkeypatch):
    audio_host._write_setting("buffer_size", 512)

    def full_disk(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", full_disk)
    audio_host._write_setting("buffer_size", 256)

    assert json.loads(settings_file.read_text("utf-8")) == {"buffer_size": 512}
    assert [path.name for path in settings_file.parent.iterdir()] == [
        settings_file.name
    ]
