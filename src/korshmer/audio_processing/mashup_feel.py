import numpy as np

from korshmer.audio_processing import mashup
from korshmer.processing import spectra

STRAIGHT = 0.5
STRAIGHT_AT = (0.43, 0.57)
SWUNG_AT = (0.6, 0.76)
CLEARER = 1.4
FEWEST_HITS = 24
SAME_FEEL = 0.05
HIT_REACH = 0.08
HIT_GAP_S = 0.06
HIT_PERCENTILE = 90
STRONGEST_PERCENTILE = 99


def hits_of(audio):
    from scipy.signal import find_peaks

    strength = spectra.onset_strength(
        y=mashup._mono(audio),
        sr=mashup.SAMPLE_RATE,
        hop_length=mashup.FINE_HOP,
        n_fft=mashup.FINE_FFT,
    )
    if not np.any(strength > 0):
        return np.zeros(0), np.zeros(0)
    heard = strength[strength > 0]
    frame_s = mashup.FINE_HOP / mashup.SAMPLE_RATE
    peaks, _ = find_peaks(
        strength,
        height=float(np.percentile(heard, HIT_PERCENTILE)),
        distance=max(1, int(HIT_GAP_S / frame_s)),
    )
    most = float(np.percentile(heard, STRONGEST_PERCENTILE))
    return peaks * frame_s, np.minimum(strength[peaks], most)


def places_in_beat(times, beats):
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) < 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    index = np.interp(times, beats, np.arange(len(beats)), left=-1, right=-1)
    number = np.floor(index).astype(np.int64)
    return number, np.where(index < 0, -1.0, index - number)


def feel_of(times, weights, beats):
    _number, places = places_in_beat(times, beats)
    straight = (places >= STRAIGHT_AT[0]) & (places <= STRAIGHT_AT[1])
    swung = (places >= SWUNG_AT[0]) & (places <= SWUNG_AT[1])
    if np.count_nonzero(straight | swung) < FEWEST_HITS:
        return None
    even = float(weights[straight].sum()) / np.ptp(STRAIGHT_AT)
    late = float(weights[swung].sum()) / np.ptp(SWUNG_AT)
    if even > CLEARER * late:
        return STRAIGHT
    if late > CLEARER * even:
        return float(np.median(places[swung]))
    return None


def halves(times, weights, beats, own, wanted):
    out = np.full(max(0, len(beats) - 1), np.nan)
    if own is None or wanted is None or abs(own - wanted) <= SAME_FEEL:
        return out
    number, places = places_in_beat(times, beats)
    near = np.abs(places - own) <= HIT_REACH
    for k in np.unique(number[near]):
        if not 0 <= k < len(out):
            continue
        here = np.flatnonzero(near & (number == k))
        out[k] = places[here[np.argmax(weights[here])]]
    return out
