import librosa
import numpy as np
from scipy import signal

from korshmer.audio.loader import check_audio_file_channels
from korshmer.audio_processing.validation import (
    pan_to_unit,
    passthrough_empty_audio,
    validate_effect_number,
    validate_pan_position,
)

UNDER_VOICE_DB = (0.0, -1.0)
BASS_LIFT_HZ = 70.0
AIR_LIFT_HZ = 10000.0
LIFT_Q = 0.7
ACTIVE_FRAME = 4096
ACTIVE_RANGE_DB = 30.0


def _active_db(audio):
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    count = len(mono) // ACTIVE_FRAME
    frames = mono[: count * ACTIVE_FRAME] if count else mono
    power = np.square(frames, dtype=np.float64).reshape(max(1, count), -1)
    power = power.mean(axis=1) if power.size else np.zeros(1)
    top = float(power.max())
    if top <= 1e-12:
        return None
    heard = power[power > top * 10 ** (-ACTIVE_RANGE_DB / 10)]
    return 10 * float(np.log10(heard.mean()))


def _lifted(audio, sample_rate, hz, gain_db):
    from korshmer.audio_processing.render_polish import peaking

    if not gain_db or hz >= sample_rate / 2:
        return audio
    if audio.ndim == 1:
        return peaking(audio[:, None], sample_rate, hz, gain_db, LIFT_Q)[:, 0]
    return peaking(audio.T, sample_rate, hz, gain_db, LIFT_Q).T


class SmartMixingAssistant:
    def __init__(self):
        self.reference_spectrum = None
        self.target_lufs = -14.0

    def analyze_reference_track(self, audio_path: str) -> dict:
        check_audio_file_channels(audio_path)
        audio, sr = librosa.load(audio_path, sr=None, mono=False)

        if audio.ndim == 1:
            audio = np.array([audio, audio])

        features = {
            "spectrum": self._compute_spectrum(audio, sr),
            "stereo_width": self._compute_stereo_width(audio),
            "dynamics": self._compute_dynamics(audio),
            "frequency_balance": self._compute_frequency_balance(audio, sr),
        }

        return features

    def _compute_spectrum(self, audio: np.ndarray, sr: float) -> np.ndarray:
        if audio.ndim == 2:
            audio_mono = np.mean(audio, axis=0)
        else:
            audio_mono = audio

        stft = librosa.stft(audio_mono, n_fft=4096)
        magnitude = np.abs(stft)
        spectrum = np.mean(magnitude, axis=1)

        return np.asarray(spectrum)

    def _compute_stereo_width(self, audio: np.ndarray) -> float:
        if audio.ndim == 1:
            return 0.0

        left = audio[0]
        right = audio[1]

        mid = (left + right) / 2
        side = (left - right) / 2

        mid_energy = np.sum(mid**2)
        side_energy = np.sum(side**2)

        if mid_energy + side_energy > 0:
            width = side_energy / (mid_energy + side_energy)
        else:
            width = 0.0

        return float(width)

    def _compute_dynamics(self, audio: np.ndarray) -> dict:
        if audio.ndim == 2:
            audio_mono = np.mean(audio, axis=0)
        else:
            audio_mono = audio

        rms = np.sqrt(np.mean(audio_mono**2))
        peak = np.max(np.abs(audio_mono))

        if rms > 0:
            crest_factor = peak / rms
        else:
            crest_factor = 1.0

        return {"rms": rms, "peak": peak, "crest_factor": crest_factor}

    def _compute_frequency_balance(self, audio: np.ndarray, sr: float) -> dict:
        if audio.ndim == 2:
            audio_mono = np.mean(audio, axis=0)
        else:
            audio_mono = audio

        stft = librosa.stft(audio_mono, n_fft=4096)
        magnitude = np.abs(stft)

        freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)

        bands = {
            "sub_bass": (20, 60),
            "bass": (60, 250),
            "low_mid": (250, 500),
            "mid": (500, 2000),
            "high_mid": (2000, 4000),
            "high": (4000, 8000),
            "air": (8000, 20000),
        }

        balance = {}
        for band_name, (fmin, fmax) in bands.items():
            mask = (freqs >= fmin) & (freqs <= fmax)
            if np.any(mask):
                band_energy = np.mean(magnitude[mask])
                balance[band_name] = float(band_energy)
            else:
                balance[band_name] = 0.0

        return balance

    def balance_levels(
        self,
        stems: list[tuple[np.ndarray, int]],
        target_balance: dict | None = None,
    ) -> list[np.ndarray]:
        if target_balance is None:
            target_balance = {
                "vocals": 0.0,
                "drums": -3.0,
                "bass": -6.0,
                "other": -9.0,
            }

        balanced_stems = []
        stem_types = list(target_balance.keys())

        for idx, (audio, _sr) in enumerate(stems):
            if idx < len(stem_types):
                stem_type = stem_types[idx]
            else:
                stem_type = "other"

            gain_db = target_balance.get(stem_type, -9.0)
            gain_linear = 10 ** (gain_db / 20)

            balanced_audio = audio * gain_linear
            balanced_stems.append(balanced_audio)

        return balanced_stems

    def auto_pan_stems(
        self,
        stems: list[tuple[np.ndarray, int]],
        pan_positions: list[float] | None = None,
    ) -> list[np.ndarray]:
        panned_stems = []

        if pan_positions is None:
            pan_positions = [-50, 50, -30, 30, 0]

        validated = [validate_pan_position(p) for p in pan_positions]

        for idx, (audio, _sr) in enumerate(stems):
            if audio.ndim == 1:
                audio = np.array([audio, audio])

            pan = pan_to_unit(validated[idx % len(validated)])

            pan_radians = (pan + 1.0) * (np.pi / 4.0)
            left_gain = np.cos(pan_radians)
            right_gain = np.sin(pan_radians)

            panned = np.zeros_like(audio)
            panned[0] = audio[0] * left_gain
            panned[1] = audio[1] * right_gain

            panned_stems.append(panned)

        return panned_stems

    def match_eq_to_reference(
        self, audio: np.ndarray, sr: int, reference_spectrum: np.ndarray
    ) -> np.ndarray:
        if audio.ndim == 2:
            audio_mono = np.mean(audio, axis=0)
            stereo = True
        else:
            audio_mono = audio
            stereo = False

        current_spectrum = self._compute_spectrum(audio, sr)

        min_len = min(len(current_spectrum), len(reference_spectrum))
        current_spectrum = current_spectrum[:min_len]
        reference_spectrum = reference_spectrum[:min_len]

        eq_curve: np.ndarray = np.zeros(min_len)
        for i in range(min_len):
            if current_spectrum[i] > 1e-10:
                eq_curve[i] = reference_spectrum[i] / current_spectrum[i]
            else:
                eq_curve[i] = 1.0

        eq_curve = np.clip(eq_curve, 0.1, 10.0)

        stft = librosa.stft(audio_mono, n_fft=4096)

        magnitude = np.abs(stft)
        phase = np.angle(stft)

        eq_curve_expanded = eq_curve[:, np.newaxis]

        if magnitude.shape[0] < eq_curve_expanded.shape[0]:
            eq_curve_expanded = eq_curve_expanded[: magnitude.shape[0]]
        else:
            padding = magnitude.shape[0] - eq_curve_expanded.shape[0]
            eq_curve_expanded = np.pad(
                eq_curve_expanded, ((0, padding), (0, 0)), mode="edge"
            )

        magnitude_eq = magnitude * eq_curve_expanded

        stft_eq = magnitude_eq * np.exp(1j * phase)

        audio_eq = librosa.istft(stft_eq)

        if stereo:
            audio_eq = np.array([audio_eq, audio_eq])

        return audio_eq

    @passthrough_empty_audio
    def auto_compress(
        self, audio: np.ndarray, sr: int, track_type: str = "general"
    ) -> np.ndarray:
        compression_settings = {
            "vocals": {
                "threshold": 0.3,
                "ratio": 3.0,
                "attack": 0.005,
                "release": 0.1,
            },
            "drums": {
                "threshold": 0.4,
                "ratio": 4.0,
                "attack": 0.001,
                "release": 0.05,
            },
            "bass": {
                "threshold": 0.35,
                "ratio": 3.5,
                "attack": 0.01,
                "release": 0.15,
            },
            "general": {
                "threshold": 0.4,
                "ratio": 2.5,
                "attack": 0.01,
                "release": 0.1,
            },
        }

        settings = compression_settings.get(
            track_type, compression_settings["general"]
        )

        if audio.ndim == 2:
            compressed = np.zeros_like(audio)
            for ch in range(audio.shape[0]):
                compressed[ch] = self._apply_compression(
                    audio[ch],
                    sr,
                    settings["threshold"],
                    settings["ratio"],
                    settings["attack"],
                    settings["release"],
                )
        else:
            compressed = self._apply_compression(
                audio,
                sr,
                settings["threshold"],
                settings["ratio"],
                settings["attack"],
                settings["release"],
            )

        return compressed

    def _apply_compression(
        self,
        audio: np.ndarray,
        sr: int,
        threshold: float,
        ratio: float,
        attack: float,
        release: float,
    ) -> np.ndarray:
        envelope = np.abs(audio)

        attack_samples = max(int(attack * sr), 1)
        release_samples = max(int(release * sr), 1)

        gain_reduction = np.ones_like(envelope)

        if ratio > 1.0:
            over = envelope > threshold
            gain_reduction[over] = (threshold / envelope[over]) ** (
                (ratio - 1.0) / ratio
            )

        alpha_attack = 1.0 - np.exp(-1.0 / attack_samples)
        alpha_release = 1.0 - np.exp(-1.0 / release_samples)

        b_attack = [alpha_attack]
        a_attack = [1.0, -(1.0 - alpha_attack)]
        smoothed_attack = signal.lfilter(b_attack, a_attack, gain_reduction)

        b_release = [alpha_release]
        a_release = [1.0, -(1.0 - alpha_release)]
        smoothed_release = signal.lfilter(b_release, a_release, gain_reduction)

        delta_gain = np.diff(gain_reduction, prepend=gain_reduction[0])
        is_attack = delta_gain < 0

        smoothed_gain = np.where(is_attack, smoothed_attack, smoothed_release)

        compressed: np.ndarray = audio * smoothed_gain

        return compressed

    def detect_masking(self, stems: list[tuple[np.ndarray, int]]) -> list[dict]:
        masking_issues = []

        for i in range(len(stems)):
            for j in range(i + 1, len(stems)):
                audio1, sr1 = stems[i]
                audio2, sr2 = stems[j]

                if sr1 != sr2:
                    continue

                spec1 = self._compute_spectrum(audio1, sr1)
                spec2 = self._compute_spectrum(audio2, sr2)

                min_len = min(len(spec1), len(spec2))
                spec1 = spec1[:min_len]
                spec2 = spec2[:min_len]

                correlation = np.corrcoef(spec1, spec2)[0, 1]

                if np.isnan(correlation):
                    continue

                if correlation > 0.7:
                    masking_issues.append(
                        {
                            "stem1": i,
                            "stem2": j,
                            "correlation": correlation,
                            "severity": "high"
                            if correlation > 0.85
                            else "medium",
                        }
                    )

        return masking_issues

    def optimize_stereo_width(
        self, audio: np.ndarray, target_width: float = 0.5
    ) -> np.ndarray:
        validate_effect_number(target_width, "Target width", 0.0, 4.0)
        if audio.ndim == 1:
            return np.array([audio, audio])

        left = audio[0]
        right = audio[1]

        mid = (left + right) / 2
        side = (left - right) / 2

        side_adjusted = side * target_width

        left_out = mid + side_adjusted
        right_out = mid - side_adjusted

        return np.array([left_out, right_out])

    def optimize_dynamic_range(
        self, audio: np.ndarray, sr: int, target_lufs: float = -14.0
    ) -> np.ndarray:
        validate_effect_number(target_lufs, "Target loudness", -70.0, 0.0)
        if audio.ndim == 2:
            audio_mono = np.mean(audio, axis=0)
        else:
            audio_mono = audio

        rms = np.sqrt(np.mean(audio_mono**2))

        if rms > 0:
            current_lufs = -23 + 20 * np.log10(rms)
        else:
            current_lufs = -100

        gain_db = target_lufs - current_lufs
        gain_linear = 10 ** (gain_db / 20)

        normalized: np.ndarray = audio * gain_linear

        peak = np.max(np.abs(normalized))
        if peak > 0.95:
            normalized = normalized * (0.95 / peak)

        return normalized


def _genre_preset(profile, rest, compression, bass_boost, high_shelf, reverb):
    levels = {
        "vocals": 0.0,
        "drums": profile.drums_db - profile.voice_db,
        "bass": profile.bass_db - profile.voice_db,
        rest: profile.rest_db - profile.voice_db,
    }
    return {
        "levels": {
            name: round(min(level, UNDER_VOICE_DB[name != "vocals"]), 1)
            for name, level in levels.items()
        },
        "compression": compression,
        "eq": {"bass_boost": bass_boost, "high_shelf": high_shelf},
        "reverb": reverb,
    }


def _squeeze(vocals, drums, bass):
    return {"vocals": vocals, "drums": drums, "bass": bass}


def _genre_presets():
    from korshmer.audio_processing.mix_profiles import PROFILES

    known = {profile.name: profile for profile in PROFILES}
    rock = _squeeze("medium", "heavy", "medium")
    club = _squeeze("medium", "heavy", "heavy")
    soft = _squeeze("heavy", "medium", "light")
    return {
        "rock": _genre_preset(
            known["electronic rock"], "guitars", rock, 2.0, 1.0, "medium_hall"
        ),
        "rap rock": _genre_preset(
            known["rap rock"], "guitars", rock, 2.0, 1.5, "small_room"
        ),
        "acoustic": _genre_preset(
            known["acoustic"], "guitars", soft, 1.0, 0.5, "medium_hall"
        ),
        "electronic": _genre_preset(
            known["aggressive electronic"],
            "synths",
            club,
            3.0,
            2.0,
            "small_room",
        ),
        "dance": _genre_preset(
            known["dance"], "synths", club, 3.0, 2.0, "small_room"
        ),
        "phonk": _genre_preset(
            known["phonk"], "synths", club, 3.0, 1.0, "small_room"
        ),
    }


class GenreMixingPresets:
    def __init__(self):
        self.presets = {
            "pop": {
                "levels": {
                    "vocals": 0.0,
                    "drums": -4.0,
                    "bass": -5.0,
                    "synths": -6.0,
                },
                "compression": _squeeze("heavy", "medium", "light"),
                "eq": {"bass_boost": 1.0, "high_shelf": 2.0},
                "reverb": "small_room",
            },
            "jazz": {
                "levels": {
                    "vocals": 0.0,
                    "drums": -8.0,
                    "bass": -6.0,
                    "piano": -5.0,
                },
                "compression": _squeeze("light", "light", "light"),
                "eq": {"bass_boost": 0.0, "high_shelf": 0.5},
                "reverb": "large_hall",
            },
            **_genre_presets(),
        }

    def get_preset(self, genre: str) -> dict:
        preset: dict = self.presets.get(genre.lower(), self.presets["pop"])
        return preset

    def apply_preset(
        self,
        stems: list[tuple[np.ndarray, int]],
        genre: str,
        mixer: SmartMixingAssistant,
    ) -> list[np.ndarray]:
        preset = self.get_preset(genre)
        names = list(preset["levels"])
        eq = preset["eq"]
        shaped = []
        for place, (audio, sr) in enumerate(stems):
            name = names[place] if place < len(names) else "other"
            audio = mixer.auto_compress(np.asarray(audio), sr, name)
            if name == "bass":
                audio = _lifted(audio, sr, BASS_LIFT_HZ, eq["bass_boost"])
            elif name in ("vocals", "drums"):
                audio = _lifted(audio, sr, AIR_LIFT_HZ, eq["high_shelf"])
            shaped.append((name, audio))
        levels = [_active_db(audio) for _name, audio in shaped]
        known = [level for level in levels if level is not None]
        if not known:
            return [audio for _name, audio in shaped]
        lowest = min(preset["levels"].values())
        middle = float(np.mean(known))
        goals = [preset["levels"].get(name, lowest) for name, _a in shaped]
        shift = middle - float(np.mean(goals))
        return [
            audio
            if level is None
            else audio * 10 ** ((goal + shift - level) / 20)
            for (_name, audio), level, goal in zip(
                shaped, levels, goals, strict=True
            )
        ]
