import pytest

from korshmer.midi.mapping_store import ControllerMappingStore


def test_a_failed_save_leaves_the_old_file_and_no_temporary_file(tmp_path):
    path = tmp_path / "mappings.json"
    store = ControllerMappingStore(path)
    store._write({"pad": {"cc": 1}})
    before = path.read_text(encoding="utf-8")
    with pytest.raises(TypeError):
        store._write({"pad": {"cc": object()}})
    assert path.read_text(encoding="utf-8") == before
    assert [p.name for p in tmp_path.iterdir()] == ["mappings.json"]
