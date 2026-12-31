import numpy as np

from korshmer.audio_processing import mashup

BED = "bed"
BED_NAME = "music under the remix"
BED_LUFS = -22.0
BLOCK_S = 30.0
OVERLAP_S = 1.0
FFT = 2048
LOWEST_HZ = 150.0
LISTEN_RATE = 22050
LOW_BASS_HZ = (40.0, 250.0)
CHORD_HZ = (120.0, 2000.0)
BASS_SHARE = 0.5
FIFTH_SHARE = 0.6
LEAST_CLEAR = 0.05
IN_KEY = 0.2
KEY_STEPS = (0, 2, 4, 5, 7, 9, 11)
SILENT_UNDER_DB = 30.0
CHORD_PITCH = 60
VELOCITY = (45, 105)
WEAK_TO_LOUD_DB = 18.0
FULL_S = 1.5
GLIDE_S = 1.0
UNDER_BAND_DB = 6.0
FULL_UNDER_DB = 1.5
MOST_BED_CUT_DB = 9.0
MOST_BED_LIFT_DB = 12.0
MOST_LIFT_DB = 6.0
STEADY_UNDER_DB = 4.0


def _held_block(block):
    import librosa

    from korshmer.processing import spectra

    whole = librosa.stft(block.mean(axis=1), n_fft=FFT)
    held, hits = spectra.held_and_hits(np.abs(whole))
    mask = held**2 / np.maximum(held**2 + hits**2, 1e-12)
    return np.column_stack(
        [
            librosa.istft(
                librosa.stft(side, n_fft=FFT) * mask, length=len(block)
            )
            for side in np.ascontiguousarray(block.T)
        ]
    )


def held_part(music, sample_rate, should_stop=None):
    size = int(BLOCK_S * sample_rate)
    edge = int(OVERLAP_S * sample_rate)
    out = np.zeros_like(music)
    ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
    for first in range(0, len(music), size):
        if should_stop is not None and should_stop():
            return None
        block = music[first : first + size + edge]
        if len(block) < FFT:
            continue
        found = _held_block(block).astype(np.float32)
        if first:
            into = min(edge, len(found))
            found[:into] *= ramp[:into]
        if first + size < len(music):
            tail = len(found) - size
            if tail > 0:
                found[size:] *= 1.0 - ramp[:tail]
        out[first : first + len(found)] += found
    return out


def _without_bass(audio, sample_rate):
    from scipy.signal import butter, sosfiltfilt

    if len(audio) < sample_rate // 10:
        return audio
    sos = butter(4, LOWEST_HZ, "highpass", fs=sample_rate, output="sos")
    return sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def bed_of(music, sample_rate, should_stop=None):
    import pyloudnorm

    held = held_part(music, sample_rate, should_stop)
    if held is None:
        return None
    bed = _without_bass(held, sample_rate)
    if len(bed) < sample_rate or not np.any(bed):
        return bed
    level = pyloudnorm.Meter(sample_rate).integrated_loudness(
        bed.astype(np.float64)
    )
    if np.isfinite(level):
        bed = bed * np.float32(10 ** ((BED_LUFS - level) / 20))
        bed = bed / max(1.0, float(np.abs(bed).max()))
    return bed


def bed_file(path, should_stop=None):
    import soundfile as sf

    from korshmer.audio_processing import clip_polish, clip_stems

    music, sample_rate = clip_polish._read(path)
    bed = bed_of(music, sample_rate, should_stop)
    if bed is None or not np.any(bed):
        return None
    target = clip_polish.fixed_clip_path(path, BED)
    sf.write(target, bed, sample_rate, subtype=clip_stems.STEM_SUBTYPE)
    return target


def _bar_tones(mono, rate, first, bar_s, bars, band):
    import librosa

    hop = FFT * 2
    size = FFT * 4
    power = np.abs(librosa.stft(mono, n_fft=size, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=rate, n_fft=size)
    inside = (freqs >= band[0]) & (freqs <= band[1])
    notes = np.round(librosa.hz_to_midi(freqs[inside])).astype(int) % 12
    tones = np.zeros((12, power.shape[1]))
    np.add.at(tones, notes, np.sqrt(power[inside]))
    at = np.floor((np.arange(power.shape[1]) * hop / rate - first) / bar_s)
    out = np.zeros((bars, 12))
    for number in range(bars):
        here = tones[:, at == number]
        if here.size:
            out[number] = here.mean(axis=1)
    return out


def _triads():
    out = []
    for root in range(12):
        for third in (4, 3):
            shape = np.zeros(12)
            shape[root] = 1.0
            shape[(root + third) % 12] = 1.0
            shape[(root + 7) % 12] = FIFTH_SHARE
            out.append((root, third, shape / np.linalg.norm(shape)))
    return out


def _in_key(chords, shapes):
    whole = chords.sum(axis=0)
    root = max(
        range(12),
        key=lambda first: sum(whole[(first + step) % 12] for step in KEY_STEPS),
    )
    inside = {(root + step) % 12 for step in KEY_STEPS}
    return [
        IN_KEY * ({first, (first + third) % 12, (first + 7) % 12} <= inside)
        for first, third, _shape in shapes
    ]


def heard_chords(music, sample_rate, first, bar_s):
    import librosa

    mono = np.asarray(mashup._mono(music), dtype=np.float32)
    mono = librosa.resample(
        mono, orig_sr=int(sample_rate), target_sr=LISTEN_RATE
    )
    bars = int(np.ceil((len(mono) / LISTEN_RATE - first) / bar_s))
    if bars <= 0 or len(mono) < 4 * FFT:
        return []
    chords = _bar_tones(mono, LISTEN_RATE, first, bar_s, bars, CHORD_HZ)
    low = _bar_tones(mono, LISTEN_RATE, first, bar_s, bars, LOW_BASS_HZ)
    levels = mashup._db(chords.sum(axis=1) ** 2)
    top = float(np.percentile(levels, 95))
    shapes = _triads()
    lean = _in_key(chords, shapes)
    out = []
    for number in range(bars):
        tones = chords[number]
        if levels[number] < top - SILENT_UNDER_DB or not np.any(tones):
            continue
        tones = tones / np.linalg.norm(tones)
        bass = low[number] / max(float(low[number].max()), 1e-12)
        scores = [
            float(shape @ tones) + BASS_SHARE * float(bass[root]) + own
            for (root, _third, shape), own in zip(shapes, lean, strict=True)
        ]
        best, second = np.argsort(scores)[::-1][:2]
        if scores[best] - scores[second] < LEAST_CLEAR and out:
            if out[-1][0] == number - 1 and scores[
                2 * out[-1][1] + (out[-1][2] == 3)
            ] > (scores[best] - LEAST_CLEAR):
                best = 2 * out[-1][1] + (out[-1][2] == 3)
        root, third, _shape = shapes[best]
        loud = 1.0 + (levels[number] - top) / WEAK_TO_LOUD_DB
        out.append((number, root, third, float(np.clip(loud, 0.0, 1.0))))
    return out


def _levels(audio, frame, count):
    whole = np.zeros(count)
    mono = np.asarray(mashup._mono(audio), dtype=np.float64)
    found = len(mono) // frame
    whole[:found] = np.mean(
        mono[: found * frame].reshape(found, frame) ** 2, axis=1
    )
    return whole


def _smooth(power, seconds, frame, sample_rate):
    from scipy.ndimage import uniform_filter1d

    size = max(1, int(seconds * sample_rate / frame))
    return uniform_filter1d(power, size, mode="nearest")


def _curve(gains, frame, length, sample_rate):
    smooth = _smooth(gains, GLIDE_S, frame, sample_rate)
    places = (np.arange(len(smooth)) + 0.5) * frame
    curve = np.interp(np.arange(length), places, smooth)
    return (10 ** (curve / 20)).astype(np.float32)[:, None]


def with_bed(band, bed, sample_rate):
    from korshmer.audio_processing.voice_room import voice_band

    frame = max(1, sample_rate // 20)
    count = len(band) // frame
    if count < 2 or not np.any(bed):
        return band + bed

    def heard(audio):
        power = _levels(voice_band(audio, sample_rate), frame, count)
        return _smooth(power, FULL_S, frame, sample_rate)

    new, old = heard(band), heard(bed)
    playing = new[new > new.max() * 10 ** (-SILENT_UNDER_DB / 10)]
    if not playing.size or not np.any(new):
        return band + bed
    goal = float(np.percentile(playing, 75))
    full = goal * 10 ** (-FULL_UNDER_DB / 10)
    least = goal * 10 ** (-UNDER_BAND_DB / 10)
    sounding = old > old.max() * 10 ** (-SILENT_UNDER_DB / 10)
    usual = float(np.median(old[sounding]))
    wanted = np.maximum(least, full - new)
    gains = mashup._db(wanted) - mashup._db(np.maximum(old, 1e-12))
    middle = float(mashup._db(least) - mashup._db(usual))
    gains = np.clip(gains, middle - MOST_BED_CUT_DB, middle + MOST_BED_LIFT_DB)
    played = bed * _curve(gains, frame, len(bed), sample_rate)
    out = band + played
    total = heard(out)
    low = mashup._db(goal) - STEADY_UNDER_DB - mashup._db(total)
    there = total > goal * 10 ** (-SILENT_UNDER_DB / 10)
    lift = np.where(there, np.clip(low, 0.0, MOST_LIFT_DB), 0.0)
    return out * _curve(lift, frame, len(out), sample_rate)
