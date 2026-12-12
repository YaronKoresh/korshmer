import numpy as np
import pytest
import soundfile as sf

from korshmer.audio_processing import clip_versions
from korshmer.audio_processing.clip_polish import ClipAudio

RATE = 44100
BEAT = RATE // 2
SIXTEENTH = BEAT // 4


def _ctx(seed=1):
    return {"beat": BEAT, "amount": 0.9, "rng": np.random.default_rng(seed)}


def _tone(hz, seconds=4, level=0.3):
    time = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * hz * time)).astype(np.float32)[:, None]


def _pitch(part):
    spectrum = np.abs(np.fft.rfft(part * np.hanning(part.size)))
    return np.argmax(spectrum) * RATE / part.size


def _band(audio, kind, hz):
    return clip_versions._filtered(audio, RATE, kind, hz)


def _rms(audio):
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


@pytest.mark.parametrize("seed", range(1, 9))
def test_a_stutter_edit_starts_each_hit_on_a_sixteenth(seed):
    source = _tone(330)

    piece = clip_versions._stutter(source, BEAT, 2 * BEAT, RATE, _ctx(seed))

    envelope = np.convolve(np.abs(piece[:, 0]), np.ones(64), mode="same")
    sounding = envelope > 1e-3
    starts = np.flatnonzero(sounding[1:] & ~sounding[:-1]) + 1
    starts = np.concatenate([[0], starts]) if sounding[0] else starts
    assert starts.size >= 2
    for start in starts:
        offset = start % SIXTEENTH
        assert min(offset, SIXTEENTH - offset) < 0.01 * RATE


def test_a_pitched_up_repeat_does_not_run_into_the_next_hit():
    source = np.zeros((2 * RATE, 1), dtype=np.float32)
    source[SIXTEENTH : SIXTEENTH + 200, 0] = 1.0

    piece = clip_versions._cut_played(source, 0, SIXTEENTH, 2.0)

    assert np.abs(piece).max() == 0.0


def test_a_stutter_build_keeps_its_repeats_on_the_grid():
    source = np.zeros((4 * RATE, 1), dtype=np.float32)
    source[BEAT : BEAT + 400, 0] = 1.0

    built = clip_versions._roll(
        source, 0, 4 * BEAT, RATE, {"beat": BEAT, "downbeat": 0}
    )

    assert np.abs(built).max() < 1e-3


def test_a_half_time_drop_keeps_the_pitch_and_moves_the_backbeat():
    source = _tone(440, level=0.1)
    source[BEAT : BEAT + 300, 0] += 0.9

    piece = clip_versions._half_time(source, 0, 4 * BEAT, RATE)[:, 0]

    assert _pitch(piece[: BEAT // 2]) == pytest.approx(440, rel=0.05)
    loudest = int(np.argmax(np.abs(piece)))
    assert abs(loudest - 2 * BEAT) < 0.03 * RATE


def test_a_reverse_chop_swells_into_each_beat():
    source = np.zeros((4 * RATE, 1), dtype=np.float32)
    for beat in range(8):
        hit = 0.8 * np.exp(-np.arange(4000) / 800.0)
        source[beat * BEAT : beat * BEAT + 4000, 0] = hit

    piece = clip_versions._flip(source, 0, 2 * BEAT, RATE, _ctx())[:, 0]

    for beat in range(2):
        part = np.abs(piece[beat * BEAT : (beat + 1) * BEAT])
        assert part[-SIXTEENTH:].max() > 4 * part[:SIXTEENTH].max()


def test_a_stutter_dive_falls_in_pitch():
    source = _tone(440)

    piece = clip_versions._dive(source, 0, 4 * BEAT, RATE, _ctx())[:, 0]

    early = piece[: SIXTEENTH * 2]
    late = piece[10 * SIXTEENTH : 12 * SIXTEENTH]
    assert _pitch(late) < 0.8 * _pitch(early)


def test_a_rhythm_gate_keeps_the_bass_and_kick_playing():
    source = _tone(60) + _tone(2000)
    out = source.copy()
    first, last = 4 * BEAT, 6 * BEAT

    clip_versions._glitch(
        source,
        out,
        [("gate", first, last, 0.9)],
        RATE,
        np.random.default_rng(2),
        lambda: None,
        np.array([0, 4 * BEAT]),
        BEAT,
    )

    span = slice(first + SIXTEENTH, last - SIXTEENTH)
    low_before = _rms(_band(source, "lowpass", 120)[span])
    low_after = _rms(_band(out, "lowpass", 120)[span])
    high_after = np.abs(_band(out, "highpass", 1000)[span, 0])
    assert low_after == pytest.approx(low_before, rel=0.15)
    hush = np.convolve(high_after < 0.02, np.ones(400), mode="valid")
    assert hush.max() == 400


def _loop(path, bars=32):
    time = np.arange(int(RATE * 2 * bars)) / RATE
    audio = 0.2 * np.sin(2 * np.pi * 220 * time)
    hit = 0.6 * np.hanning(3000) * np.sin(np.arange(3000) * 0.15)
    for beat in range(4 * bars):
        audio[beat * BEAT : beat * BEAT + 3000] += hit
    sf.write(str(path), audio.astype(np.float32), RATE, subtype="FLOAT")
    return str(path)


def test_quick_groove_edits_also_land_inside_a_phrase(tmp_path):
    path = _loop(tmp_path / "loop.wav")
    halfway = {name for name, _lengths in clip_versions.SPOT_GLITCHES["half"]}

    found = []
    for seed in range(1, 9):
        result = clip_versions.make_version(
            ClipAudio(path),
            "glitch",
            lambda seconds: seconds / 0.5,
            4,
            seed,
            folder=tmp_path / str(seed),
        )
        for kind, _first, last, _mix in result["events"]:
            if round(last / (4 * BEAT)) % 8 == 4:
                assert kind in halfway
                found.append(kind)
    assert len(set(found)) >= 2
