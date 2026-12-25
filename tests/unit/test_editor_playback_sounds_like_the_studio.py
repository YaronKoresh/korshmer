import numpy as np

from korshmer import live_render

RATE = 44100


def _hit():
    left = np.zeros(RATE, dtype=np.float32)
    left[100:400] = 0.8
    return left, left.copy()


def test_a_short_note_gets_a_room_tail():
    left, right = live_render.StudioSound(RATE).process(*_hit())
    tail = np.abs(left[RATE // 4 :]).max()
    assert tail > 1e-4


def test_the_sound_flows_across_chunks_without_a_reset():
    whole = live_render.StudioSound(RATE).process(*_hit())[0]
    studio = live_render.StudioSound(RATE)
    left, right = _hit()
    first = studio.process(left[: RATE // 2], right[: RATE // 2])[0]
    second = studio.process(left[RATE // 2 :], right[RATE // 2 :])[0]
    joined = np.concatenate([first, second])
    assert np.allclose(joined, whole, atol=1e-3)
