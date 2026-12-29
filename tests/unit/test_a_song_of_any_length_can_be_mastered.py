import numpy as np
import pytest

from korshmer.audio_processing.sound_healing import (
    CLICK_BLOCK,
    CLICK_ORDER,
    FRAME,
    heal,
    remove_clicks,
)

SR = 44100


@pytest.mark.parametrize("left_over", range(CLICK_ORDER + 2))
def test_a_few_samples_after_the_last_block_do_not_stop_the_healing(left_over):
    noise = np.random.default_rng(1).normal(size=2 * CLICK_BLOCK + left_over)

    healed, clicks = remove_clicks(0.1 * noise, SR)

    assert len(healed) == len(noise)
    assert clicks == 0


def test_a_click_is_still_removed_from_a_song_with_a_tiny_last_block():
    time = np.arange(3 * CLICK_BLOCK + 4) / SR
    song = 0.2 * np.sin(2 * np.pi * 220 * time)
    song += 0.001 * np.random.default_rng(2).normal(size=len(song))
    clicked = song.copy()
    clicked[CLICK_BLOCK + 500] += 0.7

    healed, clicks = remove_clicks(clicked, SR)

    assert clicks == 1
    assert np.max(np.abs(healed - song)) < 0.05


def test_a_stereo_song_with_a_tiny_last_block_is_healed_whole():
    noise = np.random.default_rng(3).normal(size=(2, 8 * FRAME + 7))

    assert heal(0.05 * noise, SR).shape == noise.shape
