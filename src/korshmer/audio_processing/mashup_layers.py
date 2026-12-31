import numpy as np

from korshmer.audio_processing import mashup, mashup_flow

BARS = 4
FROM_HZ = 200.0
BEFORE = 0.75
AFTER = 0.6
GOES_ON = 0.5
THROW_DB = -4.0
CHORD_HZ = (110.0, 1760.0)
AGREE = (0.6, 0.85)


def tones_of(sound):
    size = len(sound)
    freqs = np.fft.rfftfreq(size, 1.0 / mashup.SAMPLE_RATE)
    window = np.hanning(size)
    power = np.abs(np.fft.rfft(mashup._mono(sound) * window)) ** 2
    heard = (freqs >= CHORD_HZ[0]) & (freqs < CHORD_HZ[1])
    notes = np.round(12 * np.log2(freqs[heard] / 440.0)).astype(int) % 12
    found = np.sqrt(np.bincount(notes, power[heard], minlength=12))
    return found / (np.linalg.norm(found) + 1e-12)


def agreement(one, other, beat):
    size = 2 * int(beat)
    count = min(len(one), len(other))
    starts = range(0, max(0, count - size) + 1, size)
    fits = [
        float(tones_of(one[at : at + size]) @ tones_of(other[at : at + size]))
        for at in starts
    ]
    low, high = AGREE
    share = np.clip((np.array(fits) - low) / (high - low), 0.0, 1.0)
    places = (np.arange(len(share)) + 0.5) * size
    curve = np.interp(np.arange(len(other)), places, share)
    return curve.astype(np.float32)[:, None]


def _piece(stems, part, bar_at, length):
    moved = stems.tracks[part.music].shift + part.key
    piece = stems.get(
        part.music, 2, bar_at, 0, length, counted=False, shift=moved
    )
    if not np.any(piece):
        return piece
    return (piece - mashup._band(piece, None, FROM_HZ)).astype(np.float32)


def _joined(piece, beside, beat):
    if not np.any(piece):
        return piece
    hits = mashup_flow._hits(piece)
    return hits + (piece - hits) * agreement(beside, piece, beat)


def _curve(length, turn, rising):
    reach = np.linspace(0.0, 1.0, length - turn, dtype=np.float32)
    curve = np.concatenate([reach, mashup._power_ramp(turn, False)])
    return (curve if rising else curve[::-1])[:, None]


def _going(stems, part, bars, length):
    end = part.music_bar + part.bars
    piece = _piece(stems, part, end, length)
    last = _piece(stems, part, end - bars, length)
    goes_on = mashup._rms(piece) >= GOES_ON * mashup._rms(last)
    return piece if goes_on else last


def add(out, parts, stems, gains, bar, beat):
    at = 0
    heard = out.copy()
    for number, part in enumerate(parts):
        before = parts[number - 1] if number else None
        if before is not None and before.music != part.music:
            turn = int(mashup._blend_beats(before, part) * beat)
            bars = min(BARS, before.bars, part.bars)
            reach = max(bars * bar, turn)
            coming = _piece(stems, part, part.music_bar, reach)
            coming = _joined(coming, heard[at - reach : at], beat)
            coming *= _curve(reach, turn, True)
            out[at - reach : at] += coming * np.float32(
                BEFORE * 10 ** (gains[number] / 20)
            )
            going = _going(stems, before, bars, reach)
            going = _joined(going, heard[at : at + reach], beat)
            going *= _curve(reach, turn, False)
            out[at : at + reach] += going * np.float32(
                AFTER * 10 ** (gains[number - 1] / 20)
            )
            tail = mashup_flow.throw(heard[at - int(beat) : at], bar, number)
            room = min(len(tail), len(out) - at)
            out[at : at + room] += tail[:room] * np.float32(
                10 ** (THROW_DB / 20)
            )
        at += part.bars * bar
