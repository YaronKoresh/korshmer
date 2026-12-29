import numpy as np

from korshmer.audio_processing import clip_versions, mashup

RATE = 44100
BEAT = RATE // 2


def _turns(positions):
    moves = np.sign(np.diff(positions))
    moves = moves[moves != 0]
    return int(np.count_nonzero(np.diff(moves)))


def _record():
    rng = np.random.default_rng(1)
    return rng.standard_normal((RATE * 8, 2)).astype(np.float32) * 0.1


def test_a_clip_scratch_makes_several_strokes_in_each_beat(monkeypatch):
    seen = []

    def render(record, start, positions, fader, rate, rng=None):
        seen.append(np.asarray(positions))
        return np.zeros((len(positions), 2), dtype=np.float32)

    monkeypatch.setattr(clip_versions, "_render", render)
    routine = [("baby", RATE, RATE + 2 * BEAT, 0.5)]
    clip_versions.scratch_take(_record(), routine, RATE, BEAT)
    assert _turns(seen[0]) >= 6


def test_a_mashup_scratch_makes_several_strokes_in_its_beat(monkeypatch):
    seen = []

    def piece(record, start, length, rate, fill, reach=None, strokes=1):
        seen.append(strokes)
        return np.ones((length, 2), dtype=np.float32)

    monkeypatch.setattr(clip_versions, "scratch_piece", piece)
    mashup.scratch_cue(_record(), BEAT, 0.1)
    assert seen and seen[0] >= 3
