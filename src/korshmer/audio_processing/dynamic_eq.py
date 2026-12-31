import numpy as np

FFT = 2048
HOP = 512
BLOCK_FRAMES = 4096
EDGES_HZ = (40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 18000)
RANGE_DB = 4.0
MOST_UP_DB = 8.0
MOST_DOWN_DB = 10.0
QUIET_FROM_DB = 16.0
QUIET_TO_DB = 30.0
NEVER_UP_BELOW_DB = -30.0
HOLD_S = 0.35
EDGE_LOW_HZ = 20.0


def _window():
    return np.sqrt(np.hanning(FFT + 1)[:-1]).astype(np.float32)


def frames_of(length):
    return length // HOP + FFT // HOP + 1


def _spectra(audio, first, count):
    window = _window()
    start = first * HOP - FFT // 2
    size = (count - 1) * HOP + FFT
    low, high = max(0, start), min(len(audio), start + size)
    held = np.zeros((size, audio.shape[1]), dtype=np.float32)
    if high > low:
        held[low - start : high - start] = audio[low:high]
    rows = np.lib.stride_tricks.sliding_window_view(held, FFT, axis=0)[::HOP]
    return np.fft.rfft(rows * window, axis=-1)


def with_gains(audio, gains_at):
    audio = np.asarray(audio, dtype=np.float32)
    total = frames_of(len(audio))
    out = np.zeros((len(audio) + 3 * FFT, audio.shape[1]), dtype=np.float32)
    window = _window() / (FFT / HOP / 2)
    blocks = [(-1, 1)]
    for first in range(0, total, BLOCK_FRAMES):
        blocks.append((first, min(BLOCK_FRAMES, total - first)))
    for first, count in blocks:
        spectrum = _spectra(audio, first, count)
        spectrum *= gains_at(max(0, first), count)[:, None, :]
        rows = np.fft.irfft(spectrum, FFT, axis=-1).astype(np.float32) * window
        for number in range(count):
            start = (first + number + 1) * HOP
            out[start : start + FFT] += rows[number].T
    lead = FFT // 2 + HOP
    return out[lead : lead + len(audio)]


def bin_hz(sample_rate):
    return np.fft.rfftfreq(FFT, 1.0 / sample_rate)


def band_levels(audio, sample_rate):
    hz = bin_hz(sample_rate)
    total = frames_of(len(audio))
    scale = 2.0 / (FFT * float(np.sum(_window() ** 2)))
    edges = np.searchsorted(hz, EDGES_HZ)
    out = np.empty((total, len(EDGES_HZ) - 1))
    for first in range(0, total, BLOCK_FRAMES):
        count = min(BLOCK_FRAMES, total - first)
        power = np.abs(_spectra(audio, first, count)) ** 2
        power = power.mean(axis=1) * scale * FFT
        for band, (low, high) in enumerate(
            zip(edges[:-1], edges[1:], strict=True)
        ):
            rows = power[:, low : max(low + 1, high)]
            out[first : first + count, band] = rows.sum(axis=1)
    return out


def band_gains(
    powers, shape_db, sample_rate, range_db=RANGE_DB, most_up_db=MOST_UP_DB
):
    from scipy.ndimage import gaussian_filter1d

    shape = np.asarray(shape_db, dtype=np.float64)
    size = HOLD_S * sample_rate / HOP / 2
    held = gaussian_filter1d(powers, size, axis=0, mode="nearest")
    levels = 10 * np.log10(np.maximum(held, 1e-14))
    whole = 10 * np.log10(np.maximum(held.sum(axis=1), 1e-14))
    loud = float(np.percentile(whole, 95))
    heard = whole > loud - QUIET_TO_DB
    if loud < -90.0 or not heard.any():
        return np.zeros_like(levels)
    usual = float(np.median(whole[whole > loud - QUIET_FROM_DB]))
    far = levels - (usual + shape)
    up = np.clip(-far - range_db, 0.0, most_up_db)
    trust = (QUIET_TO_DB + far) / (QUIET_TO_DB - QUIET_FROM_DB)
    up *= np.clip(trust, 0.0, 1.0)
    up[:, shape < NEVER_UP_BELOW_DB] = 0.0
    down = np.clip(far - range_db, 0.0, MOST_DOWN_DB)
    return gaussian_filter1d(up - down, size, axis=0, mode="nearest")


def bins_from_bands(gains_db, sample_rate):
    hz = np.maximum(bin_hz(sample_rate), EDGE_LOW_HZ)
    middles = np.sqrt(np.multiply(EDGES_HZ[:-1], EDGES_HZ[1:]))
    places = np.interp(
        np.log(hz), np.log(middles), np.arange(len(middles), dtype=np.float64)
    )
    low = np.minimum(places.astype(np.int64), len(middles) - 2)
    share = places - low
    return gains_db[:, low] * (1 - share) + gains_db[:, low + 1] * share


def held_in_range(
    audio, sample_rate, shape_db, range_db=RANGE_DB, most_up_db=MOST_UP_DB
):
    if len(audio) < FFT or not np.any(audio):
        return audio
    return held_from(
        audio,
        band_levels(audio, sample_rate),
        sample_rate,
        shape_db,
        range_db,
        most_up_db,
    )


def held_from(
    audio,
    powers,
    sample_rate,
    shape_db,
    range_db=RANGE_DB,
    most_up_db=MOST_UP_DB,
    tone_db=None,
):
    if tone_db is not None:
        powers = powers * 10 ** (tone_db / 10)
    gains = band_gains(powers, shape_db, sample_rate, range_db, most_up_db)
    if tone_db is not None:
        gains = gains + tone_db

    def gains_at(first, count):
        found = bins_from_bands(gains[first : first + count], sample_rate)
        return (10 ** (found / 20)).astype(np.float32)

    return with_gains(audio, gains_at)


def toned_like(audio, wanted, sample_rate, most_db=6.0):
    if min(len(audio), len(wanted)) < FFT:
        return audio
    now, then = (
        10 * np.log10(band_levels(x, sample_rate).mean(axis=0) + 1e-14)
        for x in (audio, wanted)
    )
    far = (then - then.max()) - (now - now.max())
    far[then < then.max() - QUIET_TO_DB] = 0.0
    curve = bins_from_bands(np.clip(far, -most_db, most_db)[None], sample_rate)
    gains = (10 ** (curve / 20)).astype(np.float32)
    return with_gains(audio, lambda _first, _count: gains)


def swept(audio, sample_rate, low_cut_hz, high_cut_hz, scoop_db=None):
    hz = np.maximum(bin_hz(sample_rate), 1.0)
    middle = 1.0 / (1.0 + (hz / 2500.0) ** 4) / (1.0 + (100.0 / hz) ** 4)

    def gains_at(first, count):
        low = low_cut_hz[first : first + count, None]
        high = high_cut_hz[first : first + count, None]
        out = 1.0 / np.sqrt((1.0 + (low / hz) ** 8) * (1.0 + (hz / high) ** 6))
        if scoop_db is not None:
            out *= 10 ** (scoop_db[first : first + count, None] * middle / 20)
        return out.astype(np.float32)

    return with_gains(audio, gains_at)
