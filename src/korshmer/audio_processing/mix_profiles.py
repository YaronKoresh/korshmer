from dataclasses import dataclass

import numpy as np

from korshmer.audio_processing import dynamic_eq

MIX, MUSIC, VOICE = "mix", "music", "voice"
LOUD_PERCENTILE = 95.0
LOUD_RANGE_DB = 16.0
HEARD_FROM_DB = -30.0
NEAREST_SHARE = 0.4
ROOM_DB = 0.5
MOST_TONE_DB = 6.0
MOST_WIDER_DB = 6.0
WIDE_FROM_BAND = 3
NO_SIDE_DB = -35.0
EMPTY_DB = -90.0


@dataclass(frozen=True)
class MixProfile:
    name: str
    mix: tuple
    music: tuple
    voice: tuple
    width: tuple
    voice_db: float
    drums_db: float
    bass_db: float
    rest_db: float


PROFILES = (
    MixProfile(
        "acoustic",
        (-4.2, -9.1, -8.5, -7.9, -9.4, -12.6, -19.6, -21.7, -28.0),
        (-2.5, -7.7, -9.2, -10.7, -14.3, -17.6, -20.9, -24.9, -30.9),
        (-43.0, -18.5, -7.5, -4.9, -5.1, -8.5, -18.2, -18.2, -24.9),
        (-21.9, -11.1, -4.9, -3.8, -3.5, -5.2, -4.5, -3.8, -3.3),
        -1.1,
        -1.1,
        -5.6,
        -4.6,
    ),
    MixProfile(
        "aggressive electronic",
        (-14.4, -6.4, -6.5, -9.6, -11.1, -8.1, -9.8, -13.1, -19.2),
        (-13.5, -5.5, -5.8, -9.7, -12.5, -9.9, -10.9, -13.2, -18.7),
        (-30.3, -17.8, -12.1, -9.5, -7.0, -4.2, -7.4, -13.4, -25.0),
        (-15.3, -10.1, -5.3, -4.7, -4.2, -4.0, -3.4, -2.2, 0.2),
        -7.3,
        -6.3,
        -5.0,
        -1.9,
    ),
    MixProfile(
        "dance",
        (-2.6, -5.9, -14.1, -15.3, -14.7, -15.7, -17.1, -14.7, -17.2),
        (-2.3, -5.7, -14.1, -17.4, -19.9, -18.4, -18.5, -15.1, -17.1),
        (-44.8, -38.9, -15.2, -6.8, -3.9, -6.7, -11.1, -12.6, -22.2),
        (-26.5, -21.3, -15.9, -9.4, -8.0, -7.0, -7.3, -7.6, -6.2),
        -8.1,
        -1.4,
        -5.6,
        -13.9,
    ),
    MixProfile(
        "electronic rock",
        (-6.9, -6.6, -8.4, -10.4, -9.0, -9.3, -12.4, -14.5, -21.7),
        (-5.4, -5.3, -7.9, -12.1, -12.4, -12.0, -14.8, -15.8, -21.8),
        (-38.8, -17.9, -10.5, -8.1, -4.9, -6.1, -9.5, -13.1, -23.5),
        (-21.8, -10.8, -4.5, -1.8, -1.2, 0.6, -1.0, -0.6, -0.9),
        -2.2,
        -4.9,
        -6.3,
        -4.2,
    ),
    MixProfile(
        "phonk",
        (-4.2, -5.5, -11.9, -15.8, -12.4, -12.1, -14.1, -12.4, -15.1),
        (-3.1, -4.4, -12.7, -16.9, -15.7, -16.8, -17.1, -20.1, -28.0),
        (-32.9, -18.1, -11.2, -15.3, -8.0, -6.8, -10.9, -6.0, -7.4),
        (-31.5, -21.0, -14.6, -9.9, -9.3, -8.6, -7.9, -6.1, -4.7),
        -2.7,
        -2.3,
        -5.0,
        -8.5,
    ),
    MixProfile(
        "deep phonk",
        (-1.1, -9.6, -16.6, -12.5, -18.0, -19.9, -20.4, -21.3, -25.9),
        (-1.1, -9.5, -16.5, -12.8, -19.6, -24.1, -21.8, -21.3, -26.0),
        (-41.2, -41.1, -32.3, -7.9, -5.0, -4.0, -9.5, -21.6, -24.0),
        (-43.7, -37.7, -30.8, -8.2, -6.5, -5.8, -4.1, -3.7, -2.8),
        -12.6,
        -2.0,
        -3.5,
        -10.6,
    ),
    MixProfile(
        "rap rock",
        (-5.6, -6.1, -10.5, -10.9, -10.5, -11.4, -11.7, -12.4, -17.7),
        (-4.5, -5.0, -9.8, -14.8, -15.3, -14.0, -12.0, -13.5, -20.1),
        (-29.4, -32.4, -14.7, -5.4, -4.8, -7.5, -13.1, -10.9, -14.0),
        (-22.5, -15.9, -8.0, -3.4, -3.6, -2.1, -1.4, -0.9, -0.5),
        -3.8,
        -3.3,
        -4.8,
        -6.8,
    ),
)


def _db(power):
    return 10 * np.log10(np.maximum(power, 1e-14))


def shape_of(audio, sample_rate):
    return shape_from(dynamic_eq.band_levels(audio, sample_rate))


def shape_from(powers):
    whole = powers.sum(axis=1)
    loud = float(np.percentile(whole, LOUD_PERCENTILE))
    if _db(loud) < EMPTY_DB:
        return None
    heard = powers[whole >= loud * 10 ** (-LOUD_RANGE_DB / 10)].mean(axis=0)
    return _db(heard / heard.sum())


def nearest(shape, kind):
    heard = np.maximum(shape, HEARD_FROM_DB)
    return min(
        PROFILES,
        key=lambda profile: float(
            np.sum(
                (np.maximum(getattr(profile, kind), HEARD_FROM_DB) - heard) ** 2
            )
        ),
    )


def usual(kind):
    return np.median([getattr(p, kind) for p in PROFILES], axis=0)


def wanted(shape, kind):
    near = np.asarray(getattr(nearest(shape, kind), kind))
    return NEAREST_SHARE * near + (1.0 - NEAREST_SHARE) * usual(kind)


def stem_levels(shape):
    near = nearest(shape, MUSIC)
    names = ("drums_db", "bass_db", "rest_db")
    return tuple(
        NEAREST_SHARE * getattr(near, name)
        + (1.0 - NEAREST_SHARE)
        * float(np.median([getattr(p, name) for p in PROFILES]))
        for name in names
    )


def moves(shape, kind, most_db=MOST_TONE_DB):
    aim = wanted(shape, kind)
    far = aim - shape
    out = np.sign(far) * np.maximum(np.abs(far) - ROOM_DB, 0.0)
    out[(aim < HEARD_FROM_DB) | (shape < HEARD_FROM_DB)] = 0.0
    return np.clip(out, -most_db, most_db)


def _with_curve(audio, sample_rate, bands_db):
    curve = dynamic_eq.bins_from_bands(bands_db[None], sample_rate)
    gains = (10 ** (curve / 20)).astype(np.float32)
    return dynamic_eq.with_gains(audio, lambda _first, _count: gains)


def toned(audio, sample_rate, kind, most_db=MOST_TONE_DB):
    if len(audio) < dynamic_eq.FFT:
        return audio
    shape = shape_of(audio, sample_rate)
    if shape is None:
        return audio
    found = moves(shape, kind, most_db)
    return _with_curve(audio, sample_rate, found) if found.any() else audio


def held(audio, sample_rate, kind, range_db, most_up_db, tone_most_db=0.0):
    if len(audio) < dynamic_eq.FFT:
        return audio
    powers = dynamic_eq.band_levels(audio, sample_rate)
    shape = shape_from(powers)
    if shape is None:
        return audio
    return dynamic_eq.held_from(
        audio,
        powers,
        sample_rate,
        wanted(shape, kind),
        range_db,
        most_up_db,
        moves(shape, kind, tone_most_db),
    )


def _band_powers(channel, sample_rate):
    return dynamic_eq.band_levels(channel[:, None], sample_rate).mean(axis=0)


def widened(audio, sample_rate, most_db=MOST_WIDER_DB):
    if len(audio) < dynamic_eq.FFT:
        return audio
    middle = audio.mean(axis=1)
    side = (audio[:, 0] - audio[:, 1]) / 2
    shape = shape_of(audio, sample_rate)
    if shape is None or not np.any(side):
        return audio
    now = _db(_band_powers(side, sample_rate)) - _db(
        _band_powers(middle, sample_rate)
    )
    goal = np.asarray(nearest(shape, MUSIC).width)
    goal = np.minimum(goal, usual("width"))
    gains = np.clip(goal - now, 0.0, most_db)
    gains[:WIDE_FROM_BAND] = 0.0
    gains[now < NO_SIDE_DB] = 0.0
    if not gains.any():
        return audio
    side = _with_curve(side[:, None], sample_rate, gains)[:, 0]
    return np.stack([middle + side, middle - side], axis=1).astype(np.float32)


def curve_moves(level_db, hz, most_db=MOST_TONE_DB):
    edges = np.searchsorted(hz, dynamic_eq.EDGES_HZ)
    if edges[-1] <= edges[-2]:
        return np.zeros_like(level_db)
    power = 10 ** (np.asarray(level_db) / 10)
    bands = np.array(
        [
            power[low : max(low + 1, high)].sum()
            for low, high in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    if not bands.sum() > 0.0:
        return np.zeros_like(level_db)
    found = moves(_db(bands / bands.sum()), MIX, most_db)
    middles = np.sqrt(
        np.multiply(dynamic_eq.EDGES_HZ[:-1], dynamic_eq.EDGES_HZ[1:])
    )
    return np.interp(np.log(np.maximum(hz, 1.0)), np.log(middles), found)
