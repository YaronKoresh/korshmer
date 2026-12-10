import random

from korshmer.audio_processing import new_tune
from korshmer.audio_processing.new_tune import SungNote
from korshmer.midi_generation import genre_feel, hooks, moods

C_MAJOR = (0, 2, 4, 5, 7, 9, 11)
LINE = (60, 62, 64, 65, 67, 65, 64, 62)
FLAT = (64,) * 8


def _notes(pitches, start=0, length=20, gap=2):
    out, frame = [], start
    for pitch in pitches:
        out.append(SungNote(frame, frame + length, pitch))
        frame += length + gap
    return out


def _song(*lines, rest=100):
    notes, start = [], 0
    for line in lines:
        part = _notes(line, start=start)
        notes += part
        start = part[-1].last + rest
    return notes


def test_a_flat_sung_line_becomes_a_moving_melody():
    notes = _notes(FLAT)

    tune = new_tune.new_pitches(notes, C_MAJOR, 0, seed=2, gap_frames=40)

    assert len(set(tune)) >= 3
    assert all(abs(p - 64) <= new_tune.MAX_SHIFT for p in tune)
    assert all(p % 12 in C_MAJOR for p in tune)


def test_the_answer_phrase_repeats_the_hook_head_and_ends_home():
    plan_rng = random.Random(0)
    spec = genre_feel.feel_for("Pop").hook
    feel = moods.mood_for("Uplifting")
    ladder = new_tune.scale_ladder(C_MAJOR)
    home = new_tune.home_degree(ladder, 0, LINE)
    rhythm = [(i * 2, 2) for i in range(len(LINE))]
    head = (0, 2, 4, 2)

    steps, pitches = new_tune.compose_phrase(
        plan_rng,
        LINE,
        rhythm,
        ladder,
        home,
        (spec, feel, "Uplifting", "arch", head, (0,)),
    )

    assert tuple(steps[: len(head)]) == head
    assert steps[-1] == 0
    assert len(pitches) == len(LINE)


def test_the_last_phrase_of_a_tune_lands_on_the_tonic():
    notes = _song(LINE, (62, 64, 65, 64, 62, 60, 59, 60))

    tune = new_tune.new_pitches(notes, C_MAJOR, 0, seed=4, gap_frames=40)

    assert tune[-1] % 12 == 0


def test_phrases_are_chosen_like_generator_hooks():
    notes = _notes(LINE)
    spec = genre_feel.feel_for("Pop").hook
    rhythm = new_tune.phrase_rhythm(notes, list(range(len(LINE))), 0.0116)

    tune = new_tune.new_pitches(notes, C_MAJOR, 0, seed=6, gap_frames=40)

    ladder = new_tune.scale_ladder(C_MAJOR)
    steps = [new_tune._degree(ladder, p) for p in tune]
    assert hooks.sticks([s - steps[0] for s in steps], spec)
    assert len(rhythm) == len(LINE)


def test_each_style_sings_its_own_tune():
    notes = _song(LINE, LINE[::-1])

    tunes = {
        tuple(new_tune.new_pitches(notes, C_MAJOR, 0, 1, 40, style))
        for style in ("Pop", "Trap", "Reggaeton", "House")
    }

    assert len(tunes) > 1
