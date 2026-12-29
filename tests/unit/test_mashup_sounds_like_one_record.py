import numpy as np
import pytest

from korshmer.audio_processing import mashup
from korshmer.audio_processing.mashup import Song, Stems, Track

RATE = mashup.SAMPLE_RATE


def _tone(hz, seconds, level):
    t = np.arange(int(RATE * seconds)) / RATE
    wave = level * np.sin(2 * np.pi * hz * t)
    return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)


def _level(audio):
    return 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-12)


def test_a_part_is_measured_while_it_sounds():
    sound = _tone(220.0, 1.0, 0.5)
    rest = np.zeros_like(sound)

    alone = mashup.part_level_db(sound)
    with_rest = mashup.part_level_db(np.concatenate([sound, rest]))

    assert with_rest == pytest.approx(alone, abs=0.5)
    assert mashup.part_level_db(rest) == mashup.SILENT_DB


def test_parts_meet_at_one_level_with_the_verse_just_under_the_chorus():
    gains = mashup.part_gains(
        [-20.0, -14.0, -17.0, mashup.SILENT_DB],
        ["verse", "chorus", "chorus", "verse"],
    )

    assert gains == [
        pytest.approx(2.0),
        pytest.approx(-3.0),
        pytest.approx(0.0),
        0.0,
    ]


def test_a_part_is_never_moved_more_than_the_reach():
    gains = mashup.part_gains([-40.0, -10.0, -10.0], ["chorus"] * 3)

    assert gains[0] == mashup.PART_REACH_DB


def _stems(*audios):
    tracks = [
        Track(str(n), Song(120.0), audio, True, True)
        for n, audio in enumerate(audios)
    ]
    return Stems(tracks, 120.0)


def _song(low, high, seconds=3.0):
    music = _tone(80.0, seconds, low) + _tone(6000.0, seconds, high)
    vocal = _tone(440.0, seconds, 0.2)
    return np.concatenate([vocal, music], axis=1)


def test_a_dull_song_and_a_bright_song_move_toward_each_other():
    stems = _stems(_song(0.4, 0.02), _song(0.1, 0.2), _song(0.2, 0.08))

    dull = stems.tone_gains(0, 2)
    bright = stems.tone_gains(1, 2)

    assert dull[-1] > 0 > dull[0]
    assert bright[-1] < 0 < bright[0]
    assert np.all(np.abs(dull) <= mashup.TONE_REACH_DB)


def test_one_song_alone_keeps_its_tone():
    stems = _stems(_song(0.4, 0.02))
    piece = _tone(80.0, 1.0, 0.3)

    assert stems.tone_gains(0, 2) is None
    assert np.allclose(stems.toned(piece, 0, 2), piece)


def test_the_rumble_under_a_voice_is_cut():
    stems = _stems(_song(0.4, 0.02))
    rumble = _tone(40.0, 1.0, 0.3)
    voice = _tone(440.0, 1.0, 0.3)

    assert _level(stems.toned(rumble, 0, 0)) < _level(rumble) - 6.0
    assert _level(stems.toned(voice, 0, 0)) == pytest.approx(
        _level(voice), abs=0.5
    )


def _chroma(*notes):
    tone = np.zeros(12)
    tone[list(notes)] = 1.0
    return tone


def test_each_bar_is_heard_as_a_chord():
    c_major, a_minor = _chroma(0, 4, 7), _chroma(9, 0, 4)

    chords = mashup.bar_chords([c_major, a_minor, np.zeros(12)])

    assert chords == [frozenset({0, 4, 7}), frozenset({9, 0, 4}), None]


def test_chords_that_share_two_notes_go_together():
    c_major, a_minor = frozenset({0, 4, 7}), frozenset({9, 0, 4})
    f_sharp = frozenset({6, 10, 1})

    assert mashup.chords_agree(c_major, a_minor)
    assert not mashup.chords_agree(c_major, f_sharp)
    assert mashup.chords_agree(c_major, None)


def test_music_whose_chords_follow_the_singer_fits_better():
    def track(bars):
        found = Track("t", Song(120.0), np.zeros((10, 4)), True, True)
        found.tones = np.asarray(bars)
        return found

    c, f, g = _chroma(0, 4, 7), _chroma(5, 9, 0), _chroma(7, 11, 2)
    b_flat = _chroma(10, 2, 5)
    singer = track([c, f, g, c])
    same = track([c, f, g, c])
    other = track([c, b_flat, b_flat, c])

    assert mashup.harmony(singer, 0, same, 0, 4) == pytest.approx(1.0)
    assert mashup.harmony(singer, 0, other, 0, 4) < 0.8


def test_a_voice_that_hands_over_leaves_a_fading_echo():
    beat = RATE // 2
    voice = _tone(440.0, 1.0, 0.4)

    tail = mashup.echoes(voice, beat)

    step = beat // 2
    assert len(tail) == step * mashup.ECHO_REPEATS
    peaks = [
        np.abs(tail[k * step : (k + 1) * step]).max()
        for k in range(mashup.ECHO_REPEATS)
    ]
    assert peaks[0] > peaks[1] > peaks[2] > 0
    assert peaks[0] < 0.4 * 0.5


def test_a_singer_far_from_the_tempo_is_left_out_rather_than_rushed():
    _target, reaches = mashup.common_tempo([120.0, 122.0, 95.0])

    assert reaches == ["full", "full", None]


def test_a_singer_a_little_off_the_tempo_only_sings():
    _target, reaches = mashup.common_tempo([128.0, 100.0])

    assert sorted(reaches) == ["full", "vocal"]


def test_the_common_tempo_sits_between_the_songs_so_none_is_bent_far():
    target, reaches = mashup.common_tempo([120.0, 140.0])

    assert reaches == ["full", "full"]
    assert 120.0 < target < 140.0


def test_songs_are_slowed_rather_than_rushed():
    tempos = [120.0, 121.0, 106.0]

    target, reaches = mashup.common_tempo(tempos)

    assert reaches == ["full", "full", "full"]
    faster = [mashup.tempo_ratio(bpm, target) for bpm in tempos]
    assert max(faster) <= 1.0 + mashup.MOST_SPEED_UP[0] + 1e-6
    assert mashup.MOST_SPEED_UP[0] < mashup.MOST_SLOW_DOWN[0]


def test_one_far_song_does_not_drag_the_others_off_their_tempo():
    target, reaches = mashup.common_tempo([124.0, 126.0, 128.0, 100.0])

    assert reaches == ["full", "full", "full", None]
    assert 124.0 <= target <= 128.0


def test_a_song_counted_at_half_or_double_time_is_not_bent():
    tempos = [150.0, 75.0, 148.0, 296.0]

    target, reaches = mashup.common_tempo(tempos)

    assert reaches == ["full"] * 4
    for bpm in tempos:
        assert mashup.tempo_ratio(bpm, target) == pytest.approx(1.0, abs=0.02)


def _drums(bpm, seconds=40.0):
    rng = np.random.default_rng(3)
    out = np.zeros(int(seconds * mashup.SAMPLE_RATE))
    beat = 60.0 / bpm

    def hit(at, tone, length, level):
        first, size = (
            int(at * mashup.SAMPLE_RATE),
            int(length * mashup.SAMPLE_RATE),
        )
        if first + size >= len(out):
            return
        t = np.arange(size) / mashup.SAMPLE_RATE
        body = np.sin(2 * np.pi * tone * t) if tone else rng.normal(size=size)
        out[first : first + size] += level * body * np.exp(-t / (length / 5))

    for number in range(int(seconds / beat)):
        at = number * beat
        if number % 2 == 0:
            hit(at, 60.0, 0.2, 1.0)
        else:
            hit(at, 0.0, 0.12, 0.6)
        hit(at, 0.0, 0.03, 0.25)
        hit(at + beat / 2, 0.0, 0.03, 0.2)
    return np.stack([out, out], axis=1) * 0.5


@pytest.mark.parametrize("hint", [120.0, 112.0, 100.0])
def test_beats_counted_in_threes_against_the_song_are_put_right(hint):
    beats = mashup.find_beats(_drums(150.0), hint)

    found = 60.0 / float(np.median(np.diff(beats)))
    turn = np.log2(found / 150.0)
    assert abs(turn - round(turn)) < 0.05


def test_halved_beats_land_on_the_beat_and_not_between_beats():
    strength = np.zeros(4000)
    beats = np.arange(1.0, 40.0, 0.25)
    frames = np.round(beats * mashup.SAMPLE_RATE / mashup.ONSET_HOP).astype(int)
    strength[frames[1::2]] = 1.0

    halved = mashup.folded(beats, 0.5, strength)

    assert halved[0] == pytest.approx(beats[1])
    assert np.allclose(np.diff(halved), 0.5)


def test_the_user_is_told_how_much_each_song_was_sped_or_slowed():
    notes = mashup.speed_notes({"a": 1.0, "b": 0.9, "c": 1.08, "d": 1.01})

    assert notes == ["'b' plays 10% slower", "'c' plays 8% faster"]


def test_wandering_beats_lose_their_jitter_and_keep_their_drift():
    rng = np.random.default_rng(5)
    gaps = np.linspace(0.50, 0.56, 80)
    true = np.r_[0.0, np.cumsum(gaps)]
    heard = true + rng.normal(0.0, 0.02, len(true))

    steady = mashup.steadied(heard)

    assert np.abs(steady - true)[8:-8].mean() < np.abs(heard - true).mean()
    assert np.all(np.diff(steady) > 0.4)
    assert steady[-1] == pytest.approx(true[-1], abs=0.08)


def test_a_grid_is_judged_by_how_hard_the_song_hits_on_it():
    strength = np.zeros(1000)
    strength[::43] = 1.0
    hop = mashup.ONSET_HOP / RATE
    on = np.arange(0, 1000, 43) * hop
    off = on + 20 * hop

    assert mashup.on_beat(on, strength) > mashup.on_beat(off, strength)


def _noise(seconds, seed):
    rng = np.random.default_rng(seed)
    size = int(seconds * mashup.SAMPLE_RATE)
    return (rng.normal(size=(size, 2)) * 0.1).astype(np.float32)


def test_a_song_already_at_the_tempo_is_played_as_recorded():
    audio = _noise(12.0, 1)
    beats = 1.0 + 0.5 * np.arange(17)

    out = mashup.warp_beats(audio, beats, 120.0, 0)

    first = mashup.SAMPLE_RATE
    assert np.array_equal(out, audio[first : first + len(out)])


def test_a_song_a_touch_off_the_tempo_is_not_stretched(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("stretched")

    monkeypatch.setattr(mashup, "_stretched", refuse)
    audio = _noise(12.0, 2)
    beats = 1.0 + 0.5 * np.arange(17)

    out = mashup.warp_beats(audio, beats, 120.5, 0)

    assert len(out) == int(round(16 * 60.0 / 120.5 * mashup.SAMPLE_RATE))
    assert _level(out) == pytest.approx(_level(audio), abs=0.5)


def test_small_errors_in_the_beats_do_not_bend_a_steady_song():
    rng = np.random.default_rng(4)
    beats = 2.0 + 0.5 * np.arange(120) + rng.normal(0.0, 0.004, 120)

    even = mashup.even_beats(beats)

    assert np.allclose(np.diff(even), np.diff(even)[0])
    assert np.max(np.abs(even - beats)) < 0.02


def test_a_moved_voice_keeps_its_tone_without_the_formant_filter(monkeypatch):
    import pedalboard

    from korshmer.audio_processing import dynamic_eq

    asked = []
    real = pedalboard.time_stretch

    def stretch(audio, rate, **options):
        asked.append(options["preserve_formants"])
        return real(audio, rate, **options)

    monkeypatch.setattr(pedalboard, "time_stretch", stretch)
    audio = dynamic_eq.toned_like(
        _noise(4.0, 3), _tone(700.0, 4.0, 0.2) + 0.01 * _noise(4.0, 4), RATE
    )

    moved = mashup._stretched(audio, 1.0, 2, voice=True)
    plain = mashup._stretched(audio, 1.0, 2, voice=False)

    def tone(piece):
        power = dynamic_eq.band_levels(piece, RATE).mean(axis=0)
        levels = 10 * np.log10(power + 1e-12)
        return (levels - levels.max())[2:]

    assert asked == [False, False]
    assert np.abs(tone(moved) - tone(audio)).max() < 2.5
    far = np.abs(tone(plain) - tone(audio)).sum()
    assert np.abs(tone(moved) - tone(audio)).sum() < far + 1.0


def test_a_song_near_the_tempo_is_paced_without_a_time_stretch(monkeypatch):
    import pedalboard

    def stretch(*_how, **_more):
        raise AssertionError("a small change of pace needs no stretch")

    monkeypatch.setattr(pedalboard, "time_stretch", stretch)
    beats = np.arange(17) * 0.505
    audio = _tone(440.0, 9.0, 0.3)

    out = mashup.warp_beats(audio, beats, 120.0, 0)

    assert _level(out) == pytest.approx(_level(audio), abs=0.2)
    size = len(out)
    peak = np.argmax(np.abs(np.fft.rfft(out[:, 0]))) * RATE / size
    assert peak == pytest.approx(440.0 * 1.01, abs=0.5)


def test_the_level_holds_steady_while_one_song_hands_over_to_the_next():
    going = mashup._faded(_noise(2.0, 5), False)
    coming = mashup._faded(_noise(2.0, 6), True)

    joined = going + coming

    size = len(joined) // 8
    middle = _level(joined[3 * size : 5 * size])
    assert middle == pytest.approx(_level(_noise(2.0, 5)), abs=2.5)


def test_the_bright_top_of_the_leaving_song_goes_first():
    from scipy.signal import butter, sosfiltfilt

    whole = _noise(2.0, 7)
    going = mashup._faded(whole.copy(), False)
    sos = butter(4, 8000.0, "highpass", fs=mashup.SAMPLE_RATE, output="sos")
    mid = butter(
        4, (500.0, 2000.0), "bandpass", fs=mashup.SAMPLE_RATE, output="sos"
    )
    size = len(whole) // 8
    at = slice(4 * size, 5 * size)

    def drop(band):
        return _level(sosfiltfilt(band, whole, axis=0)[at]) - _level(
            sosfiltfilt(band, going, axis=0)[at]
        )

    assert drop(sos) > drop(mid) + 3.0


def test_a_voice_comes_in_after_its_last_rest_and_not_mid_word():
    rate = mashup.SAMPLE_RATE
    vocal = np.full((rate, 2), 0.5, dtype=np.float32)
    vocal[int(0.4 * rate) : int(0.7 * rate)] = 0.0

    rest = mashup.breath_before(vocal, rate, 0.5)

    assert rest == pytest.approx(int(0.7 * rate), abs=2)
    assert (
        mashup.breath_before(vocal[: int(0.3 * rate)], int(0.3 * rate), 0.5)
        is None
    )
