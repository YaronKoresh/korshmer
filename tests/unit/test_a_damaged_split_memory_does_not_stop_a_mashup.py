import json

import pytest

from korshmer.audio_processing.mashup import cached_stems


@pytest.mark.parametrize(
    "content", ["null", "[]", "{}", '{"vocals": null}', '{"vocals"', ""]
)
def test_a_song_is_split_again_when_its_memory_is_damaged(tmp_path, content):
    song = tmp_path / "song.wav"
    song.write_bytes(b"song")
    vocals = tmp_path / "vocals.wav"
    vocals.write_bytes(b"vocals")
    split = {"vocals": str(vocals)}
    runs = []

    def separate(path, folder):
        runs.append(path)
        return split

    assert cached_stems(str(song), separate, str(tmp_path)) == split
    [memory] = tmp_path.glob("*.json")
    memory.write_text(content, encoding="utf-8")

    assert cached_stems(str(song), separate, str(tmp_path)) == split
    assert len(runs) == 2
    assert json.loads(memory.read_text(encoding="utf-8")) == split
    assert cached_stems(str(song), separate, str(tmp_path)) == split
    assert len(runs) == 2
