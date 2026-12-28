import numpy as np

from korshmer.audio_processing import mashup
from korshmer.processing import spectra

VOICE_RATE = 16000
VOICE_HZ = (70.0, 900.0)
VOICE_FRAME_MS = 10.0
VOICE_LOUD_SHARE = 0.1
STEADY_SEMITONES = 0.3
MUSIC_RATE = 11025
MUSIC_HOP = 1024
MUSIC_LOWEST_HZ = 65.4
MUSIC_OCTAVES = 5
SHIFTS = tuple(range(-5, 7))
SHIFT_COST = 0.05
REAL_SONG_FIT = 0.35
CLASH_FIT = 0.3
FEWEST_NOTES_S = 1.0


def _spans(starts, rate):
    edges = np.round(np.asarray(starts) * rate).astype(np.int64)
    return list(zip(edges[:-1], edges[1:], strict=True))


def sung_notes(vocal, starts):
    import librosa
    import pyworld

    count = max(0, len(starts) - 1)
    notes = np.zeros((count, 12))
    mono = mashup._mono(vocal)
    if not count or not np.any(mono):
        return notes
    sound = librosa.resample(
        mono, orig_sr=mashup.SAMPLE_RATE, target_sr=VOICE_RATE
    ).astype(np.float64)
    hz, times = pyworld.dio(
        sound,
        VOICE_RATE,
        f0_floor=VOICE_HZ[0],
        f0_ceil=VOICE_HZ[1],
        frame_period=VOICE_FRAME_MS,
    )
    hz = pyworld.stonemask(sound, hz, times, VOICE_RATE)
    hop = int(VOICE_RATE * VOICE_FRAME_MS / 1000)
    loud = librosa.feature.rms(y=sound, frame_length=512, hop_length=hop)[0]
    size = min(len(hz), len(loud))
    hz, loud = hz[:size], loud[:size]
    pitch = 69 + 12 * np.log2(np.maximum(hz, 1.0) / 440)
    held = np.abs(np.gradient(pitch)) < STEADY_SEMITONES
    held &= loud > np.percentile(loud, 95) * VOICE_LOUD_SHARE
    held &= hz > 0
    low = np.floor(pitch)
    share = pitch - low
    frames_per_s = 1000 / VOICE_FRAME_MS
    for bar, (first, last) in enumerate(_spans(starts, frames_per_s)):
        inside = slice(first, min(last, size))
        heard = held[inside]
        at = low[inside][heard].astype(np.int64)
        weight = loud[inside][heard]
        part = share[inside][heard]
        np.add.at(notes[bar], at % 12, weight * (1 - part))
        np.add.at(notes[bar], (at + 1) % 12, weight * part)
    level = float(np.percentile(loud, 95)) * frames_per_s
    return notes / max(level, 1e-9)


def played_tones(music, starts):
    import librosa

    count = max(0, len(starts) - 1)
    tones = np.zeros((count, 12))
    mono = mashup._mono(music)
    if not count or not np.any(mono):
        return tones
    sound = librosa.resample(
        mono, orig_sr=mashup.SAMPLE_RATE, target_sr=MUSIC_RATE
    )
    held = spectra.harmonic(sound, margin=2.0)
    chroma = librosa.feature.chroma_cqt(
        y=held,
        sr=MUSIC_RATE,
        hop_length=MUSIC_HOP,
        fmin=MUSIC_LOWEST_HZ,
        n_octaves=MUSIC_OCTAVES,
    )
    for bar, (first, last) in enumerate(_spans(starts, MUSIC_RATE / MUSIC_HOP)):
        if first >= chroma.shape[1]:
            break
        tone = chroma[:, first : max(first + 1, last)].mean(axis=1)
        spread = float(tone.std())
        if spread > 1e-6:
            tones[bar] = (tone - tone.mean()) / spread
    return tones


def known(singer, player):
    return bool(
        len(singer.notes)
        and len(player.chords)
        and singer.notes.sum() >= FEWEST_NOTES_S
        and np.any(player.chords)
    )


def fits(singer, sung_bar, player, played_bar, bars):
    sung = singer.notes[sung_bar : sung_bar + bars]
    played = player.chords[played_bar : played_bar + bars]
    size = min(len(sung), len(played))
    total = float(sung[:size].sum())
    if total <= 0:
        return np.zeros(len(SHIFTS))
    together = sung[:size].T @ played[:size]
    rows = np.arange(12)
    return (
        np.array(
            [together[rows, (rows + shift) % 12].sum() for shift in SHIFTS]
        )
        / total
    )


def fit(singer, sung_bar, player, played_bar, bars, shift):
    found = fits(singer, sung_bar, player, played_bar, bars)
    return float(found[(shift - SHIFTS[0]) % 12])


def shift_cost(shift):
    return SHIFT_COST * abs(shift)
