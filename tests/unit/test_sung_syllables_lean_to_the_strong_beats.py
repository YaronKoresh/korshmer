import numpy as np
import pytest

from korshmer.audio_processing import clip_elastic

BPM = 120.0
BEAT_SECONDS = 60.0 / BPM


def _beats_at(seconds):
    return seconds / BEAT_SECONDS


@pytest.mark.parametrize(
    ("beat", "steps", "expected"),
    [
        (2.0, 4, 2.0),
        (2.25, 4, 2.25),
        (2.15, 4, 2.0),
        (2.6, 2, 2.5),
        (0.55, 1, 0.0),
        (1.7, 1, 2.0),
        (3.6, 1, 4.0),
        (4.13, 4, 4.0),
    ],
)
def test_a_sound_between_two_grid_lines_goes_to_the_stronger_one(
    beat, steps, expected
):
    assert clip_elastic.strong_grid_beat(beat, steps) == pytest.approx(expected)


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 6, 8])
@pytest.mark.parametrize("bar_beats", [2, 3, 4, 5, 6, 7, 12])
def test_a_sound_on_a_grid_line_stays_on_it(steps, bar_beats):
    for line in range(-steps * bar_beats, 2 * steps * bar_beats):
        beat = line / steps
        assert clip_elastic.strong_grid_beat(
            beat, steps, bar_beats
        ) == pytest.approx(beat)


def test_a_sound_never_moves_past_its_two_nearest_grid_lines():
    rng = np.random.default_rng(7)
    for beat in rng.uniform(-8.0, 32.0, 500):
        for steps in (1, 2, 3, 4):
            moved = clip_elastic.strong_grid_beat(beat, steps)
            assert np.floor(beat * steps) / steps - 1e-9 <= moved
            assert moved <= np.floor(beat * steps) / steps + 1 / steps + 1e-9


def test_the_bar_line_pulls_harder_than_a_weak_beat():
    assert clip_elastic.strong_grid_beat(0.3, 1, 4) == pytest.approx(0.0)
    assert clip_elastic.strong_grid_beat(1.3, 1, 4) == pytest.approx(1.0)
    assert clip_elastic.strong_grid_beat(3.65, 1, 4) == pytest.approx(4.0)
    assert clip_elastic.strong_grid_beat(2.65, 1, 4) == pytest.approx(3.0)
    assert clip_elastic.strong_grid_beat(3.35, 1, 4) == pytest.approx(3.0)


def test_six_eight_leans_to_the_middle_of_the_bar():
    assert clip_elastic.strong_grid_beat(2.6, 1, 6) == pytest.approx(3.0)
    assert clip_elastic.strong_grid_beat(1.6, 1, 6) == pytest.approx(2.0)
    assert clip_elastic.strong_grid_beat(3.35, 1, 6) == pytest.approx(3.0)


def test_a_sound_is_not_pulled_far_past_its_nearest_grid_line():
    assert clip_elastic.strong_grid_beat(4.27, 2, 4, 0.2) == pytest.approx(4.5)
    assert clip_elastic.strong_grid_beat(4.27, 2, 4, 0.3) == pytest.approx(4.0)


def test_late_syllables_are_stretched_back_onto_their_beats():
    late = 0.09
    starts = [(beat * BEAT_SECONDS + late, 1.0) for beat in (0, 1, 2, 3)]

    moves = clip_elastic.grid_moves(starts, _beats_at, 0.0, 4, BPM)

    for (source, target, _weight), beat in zip(
        moves, (0, 1, 2, 3), strict=True
    ):
        assert target == pytest.approx(beat * BEAT_SECONDS)
        assert source - target == pytest.approx(late)


def test_fixing_a_clip_measures_its_sounds_in_the_bar_of_the_song(
    tmp_path, monkeypatch
):
    import soundfile as sf

    from korshmer.audio_processing import clip_polish

    rate = 44100
    audio = np.zeros(int(rate * 4.0), dtype=np.float32)
    time = np.arange(int(0.2 * rate)) / rate
    for start in (0.59, 1.09, 1.59, 2.09, 2.59):
        first = int(start * rate)
        audio[first : first + time.shape[0]] += (
            0.3
            * np.sin(2 * np.pi * 220 * time)
            * np.minimum(1.0, time / 0.008)
            * np.minimum(1.0, (0.2 - time) / 0.08)
        )
    path = tmp_path / "take.wav"
    sf.write(str(path), audio, rate)
    seen = []
    moves = clip_elastic.grid_moves

    def remember(*args, **kwargs):
        seen.append(args[5] if len(args) > 5 else kwargs.get("bar_beats"))
        return moves(*args, **kwargs)

    monkeypatch.setattr(clip_elastic, "grid_moves", remember)

    clip_polish.fix_clip(
        clip_polish.ClipAudio(str(path), 0.0),
        (clip_polish.ALIGN,),
        _beats_at,
        BPM,
        folder=str(tmp_path / "edits"),
        grid_steps=4,
        bar_beats=6,
    )

    assert seen and set(seen) == {6}
