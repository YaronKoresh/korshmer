import librosa
import numpy as np
from scipy import signal

from .validation import (
    MAX_N_FFT,
    reject_empty_audio,
    validate_effect_integer,
    validate_effect_number,
    validate_hop_length,
    validate_n_fft,
    validate_sample_rate,
)

SILENCE_LUFS = -70.0
MOMENTARY_SECONDS = 0.4
SHORT_TERM_SECONDS = 3.0
INTEGRATED_HOP = 0.1
RANGE_HOP = 0.1
INTEGRATED_GATE_LU = 10.0
RANGE_GATE_LU = 20.0
RANGE_PERCENTILES = (10.0, 95.0)
CLIP_LEVEL = 0.999
TILT_BAND_HZ = (50.0, 16000.0)
EPS = 1e-12


def _channels(audio_data):
    audio = np.asarray(audio_data, dtype=np.float64)
    return audio[np.newaxis, :] if audio.ndim == 1 else audio


def _biquad(b, a):
    return np.array(b) / a[0], np.array(a) / a[0]


def k_weighting(sample_rate):
    gain, q, fc = 4.0, 1 / np.sqrt(2.0), 1500.0
    big = 10 ** (gain / 40.0)
    w0 = 2 * np.pi * fc / sample_rate
    alpha = np.sin(w0) / (2 * q)
    cos, root = np.cos(w0), 2 * np.sqrt(big) * alpha
    shelf = _biquad(
        [
            big * ((big + 1) + (big - 1) * cos + root),
            -2 * big * ((big - 1) + (big + 1) * cos),
            big * ((big + 1) + (big - 1) * cos - root),
        ],
        [
            (big + 1) - (big - 1) * cos + root,
            2 * ((big - 1) - (big + 1) * cos),
            (big + 1) - (big - 1) * cos - root,
        ],
    )
    w0 = 2 * np.pi * 38.0 / sample_rate
    alpha, cos = np.sin(w0) / (2 * 0.5), np.cos(w0)
    high_pass = _biquad(
        [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2],
        [1 + alpha, -2 * cos, 1 - alpha],
    )
    return shelf, high_pass


def block_loudness(audio_data, sample_rate, seconds, hop_seconds):
    audio = _channels(audio_data)
    size = int(round(seconds * sample_rate))
    hop = max(1, int(round(hop_seconds * sample_rate)))
    if audio.shape[-1] < size or size <= 0:
        return np.empty(0)
    weighted = audio
    for b, a in k_weighting(sample_rate):
        weighted = signal.lfilter(b, a, weighted, axis=-1)
    power = np.sum(weighted**2, axis=0)
    total = np.concatenate(([0.0], np.cumsum(power)))
    starts = np.arange(0, audio.shape[-1] - size + 1, hop)
    mean_square = (total[starts + size] - total[starts]) / size
    return -0.691 + 10 * np.log10(mean_square + EPS)


def _energy_mean(levels):
    return 10 * np.log10(np.mean(10 ** (levels / 10.0)) + EPS)


def gated_loudness(levels, relative_gate):
    heard = levels[levels > SILENCE_LUFS]
    if heard.size == 0:
        return heard
    return heard[heard > _energy_mean(heard) - relative_gate]


class AudioMetering:
    def __init__(self, sample_rate: int = 44100) -> None:
        self.sr = validate_sample_rate(sample_rate)

    @reject_empty_audio
    def peak_level(self, audio_data: np.ndarray) -> float:
        return float(20 * np.log10(np.max(np.abs(audio_data)) + 1e-10))

    @reject_empty_audio
    def rms_level(self, audio_data: np.ndarray) -> float:
        rms = np.sqrt(np.mean(audio_data**2))
        return float(20 * np.log10(rms + 1e-10))

    @reject_empty_audio
    def lufs(self, audio_data: np.ndarray) -> float:
        try:
            import pyloudnorm as pyln

            meter = pyln.Meter(self.sr)
            loudness = meter.integrated_loudness(
                audio_data.T if audio_data.ndim > 1 else audio_data
            )
            return float(loudness)
        except ImportError:
            return self.rms_level(audio_data)

    @reject_empty_audio
    def true_peak(self, audio_data: np.ndarray) -> float:
        upsampled = librosa.resample(
            audio_data, orig_sr=self.sr, target_sr=self.sr * 4
        )
        peak = np.max(np.abs(upsampled))
        return float(20 * np.log10(peak + 1e-10))

    @reject_empty_audio
    def crest_factor(self, audio_data: np.ndarray) -> float:
        peak = np.max(np.abs(audio_data))
        rms = np.sqrt(np.mean(audio_data**2))
        return float(20 * np.log10(peak / (rms + 1e-10)))

    @reject_empty_audio
    def dynamic_range(
        self, audio_data: np.ndarray, percentile: int = 95
    ) -> float:
        validate_effect_number(percentile, "percentile", 0, 100)
        sorted_levels = np.sort(np.abs(audio_data), axis=None)
        last = len(sorted_levels) - 1
        peak_level = sorted_levels[
            min(int(len(sorted_levels) * percentile / 100), last)
        ]
        noise_floor = sorted_levels[min(int(len(sorted_levels) * 0.1), last)]
        return float(20 * np.log10(peak_level / (noise_floor + 1e-10)))

    @reject_empty_audio
    def stereo_correlation(self, audio_data: np.ndarray) -> float:
        if audio_data.ndim != 2 or audio_data.shape[0] != 2:
            return 1.0

        left = audio_data[0]
        right = audio_data[1]

        if np.ptp(left) == 0 or np.ptp(right) == 0:
            both_constant = np.ptp(left) == 0 and np.ptp(right) == 0
            return 1.0 if both_constant and left[0] == right[0] else 0.0

        correlation = np.corrcoef(left, right)[0, 1]
        return float(correlation)

    @reject_empty_audio
    def spectrum_analysis(
        self, audio_data: np.ndarray, n_fft: int = 2048, hop_length: int = 512
    ) -> np.ndarray:
        validate_n_fft(n_fft)
        validate_hop_length(hop_length, n_fft)
        stft = librosa.stft(audio_data, n_fft=n_fft, hop_length=hop_length)
        magnitude = np.abs(stft)
        magnitude_db = 20 * np.log10(magnitude + 1e-10)
        return np.asarray(magnitude_db)

    @reject_empty_audio
    def spectral_centroid(
        self, audio_data: np.ndarray, n_fft: int = 2048, hop_length: int = 512
    ) -> np.ndarray:
        validate_n_fft(n_fft)
        validate_hop_length(hop_length, n_fft)
        centroid = librosa.feature.spectral_centroid(
            y=audio_data, sr=self.sr, n_fft=n_fft, hop_length=hop_length
        )
        result: np.ndarray = centroid[0]
        return result

    @reject_empty_audio
    def zero_crossing_rate(
        self,
        audio_data: np.ndarray,
        frame_length: int = 2048,
        hop_length: int = 512,
    ) -> np.ndarray:
        frame_length = validate_effect_integer(
            frame_length, "frame_length", 1, MAX_N_FFT
        )
        validate_hop_length(hop_length, frame_length)
        zcr = librosa.feature.zero_crossing_rate(
            audio_data, frame_length=frame_length, hop_length=hop_length
        )
        result: np.ndarray = zcr[0]
        return result

    @reject_empty_audio
    def integrated_loudness(self, audio_data: np.ndarray) -> float:
        levels = block_loudness(
            audio_data, self.sr, MOMENTARY_SECONDS, INTEGRATED_HOP
        )
        heard = gated_loudness(levels, INTEGRATED_GATE_LU)
        if heard.size == 0:
            return SILENCE_LUFS
        return float(_energy_mean(heard))

    @reject_empty_audio
    def loudness_range(self, audio_data: np.ndarray) -> float:
        levels = block_loudness(
            audio_data, self.sr, SHORT_TERM_SECONDS, RANGE_HOP
        )
        heard = gated_loudness(levels, RANGE_GATE_LU)
        if heard.size < 2:
            return 0.0
        low, high = np.percentile(heard, RANGE_PERCENTILES)
        return float(high - low)

    @reject_empty_audio
    def max_short_term_loudness(self, audio_data: np.ndarray) -> float:
        levels = block_loudness(
            audio_data, self.sr, SHORT_TERM_SECONDS, RANGE_HOP
        )
        if levels.size == 0:
            return self.integrated_loudness(audio_data)
        return float(max(np.max(levels), SILENCE_LUFS))

    @reject_empty_audio
    def peak_to_loudness(self, audio_data: np.ndarray) -> float:
        return self.peak_level(audio_data) - self.integrated_loudness(
            audio_data
        )

    @reject_empty_audio
    def clipped_ratio(self, audio_data: np.ndarray) -> float:
        return float(np.mean(np.abs(audio_data) >= CLIP_LEVEL))

    @reject_empty_audio
    def dc_offset(self, audio_data: np.ndarray) -> float:
        return float(np.max(np.abs(np.mean(_channels(audio_data), axis=-1))))

    @reject_empty_audio
    def side_to_mid(self, audio_data: np.ndarray) -> float:
        if audio_data.ndim != 2 or audio_data.shape[0] != 2:
            return float(10 * np.log10(EPS))
        left, right = _channels(audio_data)
        mid = np.mean(((left + right) / 2) ** 2)
        side = np.mean(((left - right) / 2) ** 2)
        return float(10 * np.log10((side + EPS) / (mid + EPS)))

    @reject_empty_audio
    def mono_loss(self, audio_data: np.ndarray) -> float:
        if audio_data.ndim != 2 or audio_data.shape[0] != 2:
            return 0.0
        left, right = _channels(audio_data)
        apart = (np.mean(left**2) + np.mean(right**2)) / 2
        if apart <= EPS:
            return 0.0
        summed = np.mean(((left + right) / 2) ** 2)
        return float(10 * np.log10((summed + EPS) / apart))

    @reject_empty_audio
    def spectral_tilt(self, audio_data: np.ndarray) -> float:
        mono = np.mean(_channels(audio_data), axis=0)
        size = int(min(len(mono), 8192))
        if size < 64:
            return 0.0
        freqs, power = signal.welch(mono, fs=self.sr, nperseg=size)
        low, high = TILT_BAND_HZ
        band = (freqs >= low) & (freqs <= min(high, self.sr / 2))
        if np.count_nonzero(band) < 2 or np.max(power[band]) <= EPS:
            return 0.0
        octaves = np.log2(freqs[band])
        level = 10 * np.log10(power[band] + EPS)
        return float(np.polyfit(octaves, level, 1)[0])


class Analyzer:
    def __init__(self, sample_rate: int = 44100) -> None:
        self.sr = validate_sample_rate(sample_rate)
        self.metering = AudioMetering(sample_rate)

    @reject_empty_audio
    def analyze_audio(
        self, audio_data: np.ndarray
    ) -> dict[str, float | np.ndarray]:
        analysis: dict[str, float | np.ndarray] = {
            "peak_db": self.metering.peak_level(audio_data),
            "rms_db": self.metering.rms_level(audio_data),
            "crest_factor_db": self.metering.crest_factor(audio_data),
            "dynamic_range_db": self.metering.dynamic_range(audio_data),
            "integrated_lufs": self.metering.integrated_loudness(audio_data),
            "loudness_range_lu": self.metering.loudness_range(audio_data),
            "max_short_term_lufs": self.metering.max_short_term_loudness(
                audio_data
            ),
            "peak_to_loudness_db": self.metering.peak_to_loudness(audio_data),
            "clipped_ratio": self.metering.clipped_ratio(audio_data),
            "dc_offset": self.metering.dc_offset(audio_data),
            "spectral_tilt_db_per_octave": self.metering.spectral_tilt(
                audio_data
            ),
        }

        if audio_data.ndim == 2 and audio_data.shape[0] == 2:
            analysis["stereo_correlation"] = self.metering.stereo_correlation(
                audio_data
            )
            analysis["side_to_mid_db"] = self.metering.side_to_mid(audio_data)
            analysis["mono_loss_db"] = self.metering.mono_loss(audio_data)

        return analysis

    @reject_empty_audio
    def frequency_analysis(
        self, audio_data: np.ndarray, n_fft: int = 2048
    ) -> dict[str, float | np.ndarray]:
        validate_n_fft(n_fft)
        spectrum = self.metering.spectrum_analysis(audio_data, n_fft=n_fft)
        centroid = self.metering.spectral_centroid(audio_data, n_fft=n_fft)

        return {"spectrum": spectrum, "spectral_centroid_hz": np.mean(centroid)}
