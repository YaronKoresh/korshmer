import numpy as np
import pytest

from korshmer.audio_processing import mashup, mashup_builds

BEAT = mashup.SAMPLE_RATE // 2
BAR = 4 * BEAT


def _music(bars, seed=1):
    noise = np.random.default_rng(seed).standard_normal((bars * BAR, 2))
    return (0.1 * noise).astype(np.float32)


def _built(kind, bars=8, seed=1):
    bed = _music(bars)
    out, added = mashup_builds.shaped(
        kind, bed.copy(), _music(8, 2), BAR, BEAT, 0.1, seed
    )
    return bed, out + added


def test_builds_that_follow_each_other_are_never_alike():
    kinds = [mashup_builds.kind_of(number) for number in range(20)]

    assert all(a != b for a, b in zip(kinds, kinds[1:], strict=False))
    assert len(set(kinds)) == 8
    assert all(len(set(kinds[at : at + 5])) == 5 for at in range(15))


@pytest.mark.parametrize("kind", mashup_builds.KINDS)
@pytest.mark.parametrize("bars", [4, 8])
def test_every_build_is_heard_and_stays_inside_its_place(kind, bars):
    bed, built = _built(kind, bars)

    assert built.shape == bed.shape
    assert np.all(np.isfinite(built))
    last = slice(-2 * BAR, None)
    assert mashup._rms(built[last] - bed[last]) > 0.005
    assert np.abs(built).max() < 2.0


@pytest.mark.parametrize("kind", ["climb", "roll", "reverse", "pulse"])
def test_added_sounds_grow_towards_the_drop(kind):
    bed, built = _built(kind)

    added = built - bed
    early = mashup._rms(added[4 * BAR : 5 * BAR])
    late = mashup._rms(added[-BAR:])
    assert late > 1.5 * early


def test_the_builds_do_not_sound_like_one_another():
    late = {}
    for kind in mashup_builds.KINDS:
        _bed, built = _built(kind, seed=3)
        late[kind] = built[-2 * BAR :].ravel()

    kinds = list(late)
    for number, one in enumerate(kinds):
        for other in kinds[number + 1 :]:
            assert not np.allclose(late[one], late[other], atol=1e-3)


def test_a_stutter_repeats_shorter_and_shorter():
    sizes = [
        size
        for _at, size in mashup_builds._steps(
            4 * BAR, BEAT, mashup_builds.STUTTER_STEPS
        )
    ]

    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] == BEAT and sizes[-1] == BEAT // 8


@pytest.mark.parametrize("rate", [90.0, 128.0, 174.0])
def test_a_build_fits_any_tempo(rate):
    beat = mashup.SAMPLE_RATE * 60 / rate
    bar = int(4 * beat)
    bed = _music(8)[: 8 * bar - int(beat / 2)]
    for kind in mashup_builds.KINDS:
        out, added = mashup_builds.shaped(
            kind, bed.copy(), _music(8, 2), bar, beat, 0.1, 5
        )
        assert out.shape == added.shape == bed.shape


def test_drops_land_with_hits_of_different_lengths():
    lengths = {len(mashup_builds.landing(number)) for number in range(3)}

    assert len(lengths) == 3
