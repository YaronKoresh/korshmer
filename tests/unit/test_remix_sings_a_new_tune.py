import numpy as np
import pytest

from korshmer.audio_processing import new_tune
from korshmer.audio_processing.new_tune import SungNote

C_MAJOR = (0, 2, 4, 5, 7, 9, 11)
LINE = (60, 62, 64, 65, 67, 65, 64, 62, 60)
RATE = 22050


def _notes(pitches, start=0, length=20, gap=2):
    out, frame = [], start
    for pitch in pitches:
        out.append(SungNote(frame, frame + length, pitch))
        frame += length + gap
    return out


def test_a_new_tune_stays_in_key_and_near_the_singer():
    notes = _notes(LINE)

    tune = new_tune.new_pitches(notes, C_MAJOR, 0, seed=3, gap_frames=40)

    assert all(pitch % 12 in C_MAJOR for pitch in tune)
    assert all(
        abs(a - b) <= new_tune.RANGE_MAX
        for a, b in zip(tune, LINE, strict=True)
    )
    assert new_tune.changed_share(LINE, tune) > 0.0


def test_the_same_seed_sings_the_same_tune():
    notes = _notes(LINE)

    first = new_tune.new_pitches(notes, C_MAJOR, 0, seed=5, gap_frames=40)
    again = new_tune.new_pitches(notes, C_MAJOR, 0, seed=5, gap_frames=40)

    assert first == again


def test_each_seed_sings_its_own_tune():
    notes = _notes(LINE)

    tunes = {
        tuple(new_tune.new_pitches(notes, C_MAJOR, 0, seed, 40))
        for seed in range(6)
    }

    assert len(tunes) > 1


def test_notes_glide_to_their_new_pitch_and_rests_stay_put():
    notes = _notes((60, 64), length=30, gap=10)

    shift = new_tune.tune_shift(80, notes, [62, 62], step=0.5)

    assert shift[10] == pytest.approx(2.0)
    assert shift[50] == pytest.approx(-2.0)
    assert np.all(shift[30:40] == 0.0) and np.all(shift[70:] == 0.0)


def _sung(pitches, note_s=0.35, rest_s=0.05):
    pieces = []
    for pitch in pitches:
        hz = 440.0 * 2 ** ((pitch - 69) / 12)
        t = np.arange(int(note_s * RATE)) / RATE
        tone = sum(
            0.3 / k * np.sin(2 * np.pi * k * hz * t) for k in range(1, 5)
        )
        fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.02)
        pieces += [tone * fade, np.zeros(int(rest_s * RATE))]
    return np.concatenate(pieces)


def _heard(audio):
    import librosa

    f0, voiced, _p = librosa.pyin(
        audio, fmin=100, fmax=800, sr=RATE, frame_length=2048
    )
    return np.nanmedian(librosa.hz_to_midi(f0[voiced]))


def test_a_sung_line_is_sung_again_to_the_new_tune():
    line = (57, 59, 60, 62, 64, 62, 60, 59, 57, 60)
    audio = _sung(line)

    sung, tune = new_tune.sing_new_tune(audio, RATE, seed=1)

    assert tune is not None and sung.shape == audio.shape
    assert tune.changed > 0.0
    assert tune.largest <= new_tune.RANGE_MAX
    step = int(0.4 * RATE)
    landed = []
    for start, end, pitch in tune.notes:
        if end - start < 0.2:
            continue
        middle = int(0.5 * (start + end) * RATE)
        piece = sung[max(middle - step // 4, 0) : middle + step // 4]
        landed.append(abs(_heard(piece) - pitch))
    assert landed and np.median(landed) < 0.5


def test_silence_has_no_tune_and_is_left_as_it_was():
    quiet = np.zeros(RATE * 2)

    sung, tune = new_tune.sing_new_tune(quiet, RATE)

    assert tune is None and sung is not None and not np.any(sung)


def test_a_key_name_gives_its_tonic():
    assert new_tune.tonic_of("C# Major") == 1
    assert new_tune.tonic_of("A Minor") == 9
    assert new_tune.tonic_of(None) == 0


def test_a_wavering_held_note_stays_one_note():
    centre = 60.5 + 0.25 * np.sin(np.arange(100) / 8.0)

    notes = new_tune.sung_notes(centre, [(0, 100)], shortest=13)

    assert len(notes) == 1


def test_a_real_step_still_starts_a_new_note():
    centre = np.concatenate([np.full(30, 60.0), np.full(30, 62.0)])

    notes = new_tune.sung_notes(centre, [(0, 60)], shortest=13)

    assert [(n.first, n.pitch) for n in notes] == [(0, 60), (30, 62)]


def test_a_drifting_note_lands_on_its_new_pitch_and_keeps_its_life():
    centre = np.linspace(59.7, 60.3, 40)
    notes = new_tune.sung_notes(centre, [(0, 40)], shortest=13)

    shift = new_tune.tune_shift(40, notes, [62], step=1.0, centre=centre)

    assert np.mean(centre + shift) == pytest.approx(62.0)
    assert np.ptp(centre + shift) == pytest.approx(np.ptp(centre))


def test_a_short_break_in_a_note_moves_with_it():
    values = np.array([1.0, 1.0, 0.0, 0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 5.0])
    runs = [(0, 2), (4, 6), (10, 11)]

    out = new_tune.bridged(values, runs, longest=2)

    assert out[2:4] == pytest.approx([5 / 3, 7 / 3])
    assert np.all(out[6:10] == 0.0)


def test_the_soft_edges_of_a_sung_run_move_with_it():
    values = np.array([0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 4.0])

    out = new_tune.widened(values, [(3, 5), (8, 9)], reach=2)

    assert out.tolist() == [0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0]


def test_runs_with_short_breaks_join_into_one():
    assert new_tune.joined([(0, 5), (7, 9), (20, 30)], 2) == [(0, 9), (20, 30)]


def test_only_pitched_sound_between_sung_runs_is_moved():
    hz = 220.0
    hop = new_tune.tuning.HOP
    rate = new_tune.tuning.ANALYSIS_RATE
    t = np.arange(40 * hop) / rate
    mono = np.sin(2 * np.pi * hz * t)
    noise = np.random.default_rng(0).standard_normal(10 * hop)
    mono[20 * hop : 30 * hop] = noise
    pitch = np.full(40, hz)

    keep = new_tune.pitched(mono, pitch, [(0, 15), (35, 40)], reach_frames=20)

    assert keep[16] and keep[33]
    assert not keep[22:28].any()


def test_a_note_broken_by_short_dropouts_gets_one_new_pitch():
    held = _sung([64] * 6, note_s=0.12, rest_s=0.12)
    line = np.concatenate([_sung([60], note_s=0.5), held, _sung([67], 0.5)])

    _sung_back, tune = new_tune.sing_new_tune(
        line, RATE, seed=1, key=("C major", C_MAJOR)
    )

    assert len(tune.notes) <= 4


def test_a_two_frame_dropout_inside_a_note_is_filled():
    keep = np.array([True, True, False, False, True, False, False, False, True])

    out = new_tune._fill_short_dropouts(keep, max_gap=2)

    assert out.tolist() == [True] * 5 + [False] * 3 + [True]


def test_a_steadied_shift_stays_put_where_the_voice_is_not_moved():
    keep = np.array([True] * 6 + [False] * 4 + [True] * 6)
    shift = np.where(keep, 2.0, 5.0)

    out = new_tune._stabilize_shift(shift, keep, 5)

    assert np.allclose(out[keep], 2.0)
    assert np.all(out[~keep] == 0.0)


def test_every_new_note_is_a_whole_scale_note():
    notes = _notes((57, 59, 60, 62, 64, 65, 67, 69, 71, 72) * 3, length=60)

    for seed in range(6):
        tune = new_tune.new_pitches(notes, C_MAJOR, 0, seed, 40)
        assert all(isinstance(p, int) and p % 12 in C_MAJOR for p in tune)


def test_the_top_of_the_voice_is_never_pushed_higher():
    line = (60, 62, 64, 60, 62, 64, 60, 62, 64, 72)
    notes = _notes(line, length=60)

    for seed in range(8):
        tune = new_tune.new_pitches(notes, C_MAJOR, 0, seed, 40)
        assert tune[-1] <= 72


def test_the_same_note_sung_twice_close_together_keeps_one_new_pitch():
    notes = [SungNote(0, 30, 64), SungNote(35, 60, 64), SungNote(62, 90, 67)]

    held = new_tune.held_together(notes, [62, 65, 69], 10)

    assert held == [62, 62, 69]
