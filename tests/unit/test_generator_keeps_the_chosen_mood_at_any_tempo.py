import pytest

from korshmer.midi_generation import ComposeOptions, compose, composer, moods

SEEDS = (1, 2, 3, 4, 5)
KICK, SNARE, HAT = 36, 38, 42
ROCK_BEAT = {KICK: [0, 8, 10], SNARE: [4, 12], HAT: list(range(0, 16, 2))}


def _song(mood, bpm, scale, seed, style="Auto"):
    return compose(
        ComposeOptions(
            root="C",
            scale=scale,
            bpm=bpm,
            bars=16,
            mood=mood,
            style=style,
            seed=seed,
        )
    )


def _programs(song):
    return {inst.program for inst in song.instruments if not inst.is_drum}


@pytest.mark.parametrize("seed", SEEDS)
def test_a_fast_sad_song_is_minor_and_soft_instead_of_happy_rock(seed):
    song = _song("Melancholic", 150.0, "Major", seed)

    assert "Rock" not in song.style
    assert "Phonk" not in song.style
    assert {section.key for section in song.sections} == {"A Minor"}
    assert not _programs(song) & moods.HARSH_PROGRAMS


@pytest.mark.parametrize("seed", SEEDS)
def test_a_slow_happy_song_is_major_even_in_a_minor_key(seed):
    song = _song("Uplifting", 72.0, "Minor", seed)

    assert "Phonk" not in song.style
    assert song.sections[0].key == "D# Major"


def test_a_chosen_style_stays_and_still_takes_the_mood(seed=3):
    song = _song("Melancholic", 150.0, "Major", seed, style="Rock")

    assert song.style.startswith("Rock")
    assert song.sections[0].key == "A Minor"


def test_the_same_seed_gives_the_same_moody_song():
    first = _song("Dreamy", 140.0, "Major", 7)
    again = _song("Dreamy", 140.0, "Major", 7)

    assert first.style == again.style
    assert [(n.pitch, n.start) for i in first.instruments for n in i.notes] == [
        (n.pitch, n.start) for i in again.instruments for n in i.notes
    ]


def test_calm_moods_play_fast_drums_at_half_time():
    calm = composer.mood_groove(ROCK_BEAT, "Melancholic", 150.0)

    assert calm == {KICK: [0, 10], SNARE: [8], HAT: [0, 4, 8, 12]}


def test_an_energetic_mood_doubles_slow_drums():
    driven = composer.mood_groove(ROCK_BEAT, "Energetic", 72.0)

    assert driven[SNARE] == [2, 6, 10, 14]
    assert driven[KICK] == [0, 4, 5, 8, 12, 13]


@pytest.mark.parametrize(
    ("mood", "bpm"),
    [("Auto", 150.0), ("Melancholic", 100.0), ("Energetic", 120.0)],
)
def test_drums_keep_their_beat_when_the_mood_fits_the_tempo(mood, bpm):
    assert composer.mood_groove(ROCK_BEAT, mood, bpm) == ROCK_BEAT


def test_an_automatic_mood_changes_nothing_else():
    pool = (29, 0, 56, 80)

    assert moods.suited_programs(pool, "Auto") == pool
    assert composer.mood_mode("Major", "Auto") == (0, "Major")
    assert composer.mood_mode("Minor", "Melancholic") == (0, "Minor")
    assert composer.mood_mode("Major", "Melancholic") == (9, "Minor")
    assert composer.mood_mode("Minor", "Uplifting") == (3, "Major")


def test_instruments_follow_the_mood_when_the_style_offers_them():
    assert moods.suited_programs((29, 0, 56, 48), "Melancholic") == (0, 48)
    assert moods.suited_programs((29, 27, 56), "Melancholic") == (27,)
    assert moods.suited_programs((29, 30), "Melancholic") == (29, 30)
