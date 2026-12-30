import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

import librosa
import numpy as np
import psutil
import soundfile
from numba import njit
from scipy import signal
from scipy.ndimage import (
    gaussian_filter1d,
    minimum_filter1d,
    uniform_filter1d,
)
from scipy.signal import (
    butter,
    firwin,
    firwin2,
    lfilter,
    sosfiltfilt,
    welch,
)

from ..constants import EXPORT_TRUE_PEAK_CEILING_DB
from ..exceptions import InvalidAudioInputError, MasteringCancelledError
from ..utils.worker_count import KIND_COMPUTE, compute_worker_count
from .generate_bands import generate_bands
from .groove import GrooveSettings, apply_groove
from .sound_healing import heal
from .validation import (
    EMPTY_AUDIO_MESSAGE,
    is_empty_audio,
    passthrough_empty_audio,
    validate_audio_not_empty,
    validate_fade_duration,
    validate_sample_rate,
)

logger = logging.getLogger(__name__)


EXCITER_LOW_HZ = 1400.0
EXCITER_HIGH_HZ = 22000.0
EXCITER_BAND_COUNT = 24
EXCITER_WORKING_BYTES = 1.5e9
SATURATION_BLOCK = 1 << 18
MASTERING_PEAK_COPIES = 15
LIMITER_BLOCK = 1 << 20
EXCITER_COPIES_PER_BAND = 4
EXCITER_SHARED_COPIES = 6
EXCITER_MAX_BANDS_AT_ONCE = (
    MASTERING_PEAK_COPIES - EXCITER_SHARED_COPIES
) // EXCITER_COPIES_PER_BAND
EXCITER_BANDS_PER_OCTAVE = 10
EXCITER_FILTER_ORDER = 4
EXCITER_MAX_HARMONIC_ORDER = 7
EXCITER_MAX_HARMONIC_ORDER_LOW = 4
EXCITER_ORDER_SPLIT_HZ = 2000.0
EXCITER_PEAK_DRIVE = 2.0
EXCITER_MAX_DRIVE = 3.5
EXCITER_HARMONIC_CAP_DB_LOW = -4.0
EXCITER_HARMONIC_CAP_DB_HIGH = -2.0
EXCITER_CAP_SPLIT_HZ = 5000.0
EXCITER_FILL_SLOPE_DB_PER_OCTAVE = -1.5
EXCITER_FILL_SLOPE_MIN_DB_PER_OCTAVE = -9.0
EXCITER_HOLE_DEPTH_DB = 3.0
EXCITER_HOLE_MIN_HZ = 10000.0
EXCITER_FILL_BOOST_DB = 2.0
EXCITER_TREND_RANGE_DB = 60.0
EXCITER_MAX_FILL_GAIN_DB = 48.0
EXCITER_DUCK_ATTACK_MS = 5.0
EXCITER_DUCK_RELEASE_MS = 80.0
EXCITER_ENV_FLOOR_DB = -60.0
EXCITER_BLOCK_SECONDS = 2.0
EXCITER_ENV_PREROLL_MS = 50.0
EXCITER_EDGE_PAD_MS = 250.0
EXCITER_NORMALIZED_LIMIT = 4.0
EXCITER_CUTOFF_DROP_DB = 20.0
EXCITER_NYQUIST_FRACTION = 0.97
EXCITER_NPERSEG = 8192
EXCITER_FIR_TAPS = 4097
EXCITER_KAISER_BETA = 12.0
EXCITER_GUARD_RATIO = 1.5
EXCITER_SILENCE_LEVEL = 1e-15
EXCITER_POWER_FLOOR = 1e-24
WIDTH_POWER_FLOOR = 1e-24
EXCITER_MIN_SAMPLES = 1024
OVERSAMPLING_TAPS_PER_FACTOR = 48
METER_TAPS_PER_FACTOR = 20
TRUE_PEAK_BLOCK = 1 << 18
TRUE_PEAK_GUARD_DB = 0.3
TRUE_PEAK_PASSES = 4
TRUE_PEAK_TOLERANCE = 10.0 ** (0.02 / 20.0)
EXPANSION_MIN_SAMPLES = 2048
SIDE_FILTER_MIN_SAMPLES = 10
DEFAULT_SMOOTHING_OCTAVES = 1.0 / 3.0
POWER_FLOOR = 1e-24
FINAL_MATCH_OCTAVES = 1.0 / 3.0
FINAL_MATCH_RANGE_DB = 50.0
FINAL_MATCH_MIN_DB = 0.5
TREBLE_BEND_OCTAVES = 0.25
MUD_ROOM_CUT = 0.6
CONTOUR_WINDOW_S = 3.0
CONTOUR_HOP_S = 0.5
CONTOUR_SMOOTH_S = 1.5
CONTOUR_GATE_LU = 20.0
CONTOUR_SILENCE_LUFS = -70.0
MAX_RIDE_DB = 6.0
KEEP_RANGE_SHARE = 0.75
USUAL_SLOPE_DB = 3.3
MAX_GOAL_DROP_LU = 4.0
RANGE_STEPS = 3
RANGE_TOLERANCE_LU = 0.2
RANGE_LOW_PERCENTILE = 10.0
RANGE_HIGH_PERCENTILE = 95.0
SAMPLE_RATE_HINT = "Pass a positive whole-number sample rate in Hz."
AUDIO_SHAPE_HINT = (
    "Pass a numpy array shaped (samples,) or (channels, samples)."
)
AUDIO_DTYPE_HINT = "Convert the audio to a float or integer dtype."
AUDIO_FINITE_HINT = "Replace NaN and infinite samples before mastering."
STAGE_PREPARE = "prepare"
STAGE_HEAL = "heal"
STAGE_TONE = "tone"
STAGE_DYNAMICS = "dynamics"
STAGE_BASS = "bass"
STAGE_HARMONICS = "harmonics"
STAGE_TREBLE_FILL = "treble_fill"
STAGE_DETAILS = "details"
STAGE_GROOVE = "groove"
STAGE_WIDTH = "width"
STAGE_LOUDNESS = "loudness"
MASTERING_STAGE_SHARES = {
    STAGE_PREPARE: 0.7,
    STAGE_HEAL: 2.0,
    STAGE_TONE: 0.8,
    STAGE_DYNAMICS: 3.0,
    STAGE_BASS: 0.5,
    STAGE_HARMONICS: 77.0,
    STAGE_TREBLE_FILL: 1.6,
    STAGE_DETAILS: 2.0,
    STAGE_GROOVE: 1.5,
    STAGE_WIDTH: 1.0,
    STAGE_LOUDNESS: 13.4,
}
MASTERING_STAGE_NAMES = {
    STAGE_PREPARE: "Preparing the song",
    STAGE_HEAL: "Healing damaged sound",
    STAGE_TONE: "Balancing the tone",
    STAGE_DYNAMICS: "Evening out loud and quiet parts",
    STAGE_BASS: "Warming the bass",
    STAGE_HARMONICS: "Adding treble harmonics",
    STAGE_TREBLE_FILL: "Filling in the missing treble",
    STAGE_DETAILS: "Bringing out quiet details",
    STAGE_GROOVE: "Making the beat move",
    STAGE_WIDTH: "Widening the stereo image",
    STAGE_LOUDNESS: "Setting the final loudness",
}
MASTERING_FINISHED_NAME = "Mastering finished"
MASTERING_CANCELLED_MESSAGE = "Mastering was cancelled."
HARMONICS_BAND_BASE_COST = 0.25
HARMONICS_BAND_COST_PER_OVERSAMPLE = 0.375
LIMITER_PREPARE_SHARE = 0.17
LIMITER_EXPECTED_PASSES = 3
LIMITER_START_DRIVE_DB = 2.5
LIMITER_FIRST_SLOPE = 0.6
FIRST_LIMIT_SHARE = 0.55

ProgressCallback = Callable[[float, str], None]
StopCallback = Callable[[], bool]


class MasteringProgress:
    def __init__(
        self,
        report: ProgressCallback | None = None,
        should_stop: StopCallback | None = None,
        stages: tuple[str, ...] = tuple(MASTERING_STAGE_SHARES),
    ) -> None:
        self._report = report
        self._should_stop = should_stop
        self._total = sum(MASTERING_STAGE_SHARES[stage] for stage in stages)
        self._done = 0.0
        self._span = 0.0
        self._percent = 0.0
        self._name = ""

    def check_stop(self) -> None:
        if self._should_stop is not None and self._should_stop():
            raise MasteringCancelledError(MASTERING_CANCELLED_MESSAGE)

    def begin(self, stage: str) -> None:
        self._done += self._span
        self._span = MASTERING_STAGE_SHARES[stage]
        self._name = MASTERING_STAGE_NAMES[stage]
        self.advance(0.0)

    def advance(self, fraction: float, detail: str = "") -> None:
        self.check_stop()
        if self._report is None:
            return
        reached = self._done + self._span * min(max(fraction, 0.0), 1.0)
        self._percent = max(self._percent, 100.0 * reached / self._total)
        name = f"{self._name} ({detail})" if detail else self._name
        self._report(self._percent, name)

    def finish(self) -> None:
        self.check_stop()
        if self._report is not None:
            self._percent = 100.0
            self._report(self._percent, MASTERING_FINISHED_NAME)


class _ProgressPart(MasteringProgress):
    def __init__(
        self, parent: MasteringProgress, start: float, end: float
    ) -> None:
        super().__init__()
        self._parent = parent
        self._start = start
        self._end = end

    def check_stop(self) -> None:
        self._parent.check_stop()

    def advance(self, fraction: float, detail: str = "") -> None:
        share = min(max(fraction, 0.0), 1.0)
        self._parent.advance(
            self._start + (self._end - self._start) * share, detail
        )


@dataclass
class MultibandBand:
    fc: float
    base_threshold: float
    ratio: float
    attack_ms: float
    release_ms: float
    knee_db: float

    upward_boost_db: float = 2.0
    upward_low_thr_db: float = -60.0
    upward_high_thr_db: float = -24.0
    upward_floor_db: float = -80.0


@dataclass
class MultibandParams:
    num_bands: int = 5
    intensity: float = 0.0

    bass_ratio: float = 2.0
    bass_attack_ms: float = 35.0
    bass_release_ms: float = 250.0
    bass_threshold_db: float = -6.0

    treb_ratio: float = 1.6
    treb_attack_ms: float = 15.0
    treb_release_ms: float = 120.0
    treb_threshold_db: float = -6.0

    knee_db: float = 8.0
    relative_threshold: bool = True
    auto_makeup: bool = True
    enable_upward_detail: bool = False

    def make_bands(
        self, fcs: list[float], freq_min: float, freq_max: float
    ) -> list[MultibandBand]:
        if not len(fcs):
            return []

        fcs_arr = np.array(fcs, dtype=float)
        ref_min = np.log2(max(freq_min, 1.0))
        ref_max = np.log2(max(freq_max, freq_min + 1.0))
        span = max(ref_max - ref_min, 1e-9)

        fcs_safe = np.clip(fcs_arr, freq_min, freq_max)
        positions = (np.log2(fcs_safe) - ref_min) / span

        base_thr = (
            self.bass_threshold_db
            + (self.treb_threshold_db - self.bass_threshold_db) * positions
        )
        ratios = (
            self.bass_ratio + (self.treb_ratio - self.bass_ratio) * positions
        )
        attacks = (
            self.bass_attack_ms
            + (self.treb_attack_ms - self.bass_attack_ms) * positions
        )
        releases = (
            self.bass_release_ms
            + (self.treb_release_ms - self.bass_release_ms) * positions
        )

        thr = (
            np.mean(base_thr) + (base_thr - np.mean(base_thr)) * self.intensity
        )
        ratios = 1.0 + (ratios - 1.0) * self.intensity
        attacks = np.maximum(attacks, 15.0)
        releases = np.maximum(releases, 40.0)

        knees = np.full_like(fcs_arr, self.knee_db, dtype=float)

        bands = []
        for i in range(len(fcs_arr)):
            fc = float(fcs_arr[i])
            if 300.0 <= fc <= 6000.0:
                up_boost = 5.0 * self.intensity
            elif fc < 300.0:
                up_boost = 2.5 * self.intensity
            else:
                up_boost = 4.0 * self.intensity

            bands.append(
                MultibandBand(
                    fc=fc,
                    base_threshold=float(thr[i]),
                    ratio=float(ratios[i]),
                    attack_ms=float(max(attacks[i], 15.0)),
                    release_ms=float(max(releases[i], 40.0)),
                    knee_db=float(knees[i]),
                    upward_boost_db=(
                        float(up_boost) if self.enable_upward_detail else 0.0
                    ),
                )
            )
        return bands


@dataclass(frozen=True)
class ExciterSettings:
    drive: float | None
    oversample: int
    ceiling_hz: float


@dataclass(frozen=True)
class ExciterBandPlan:
    f_low: float
    f_high: float
    guard_low: float
    guard_high: float
    oversample: int


@dataclass
class LimiterParams:
    drive_db: float | None = None
    ceil_db: float = EXPORT_TRUE_PEAK_CEILING_DB
    max_drive_db: float = 14.0

    lookahead_ms: float = 5.0
    release_fast_ms: float = 30.0
    release_slow_ms: float = 240.0
    slow_weight: float = 0.3

    clip_ceiling_db: float = 0.0
    clip_knee: float = 8.0
    transient_clip_db: float = 3.0
    transient_knee_db: float = 3.0

    os_factor: int = 4
    kaiser_beta: float = 12.0
    margin_db: float = 0.3

    split_hz: float | None = None
    band_ceiling_lo: float = 1.0
    bass_clip_db: float = 1.2
    bass_clip_knee: float = 0.8
    lo_lookahead_ms: float = 5.0
    lo_release_fast_ms: float = 45.0
    lo_release_slow_ms: float = 300.0
    lo_slow_weight: float = 0.5

    loudness_tol_lu: float = 0.1
    min_efficiency_lu_per_db: float = 0.1
    max_iterations: int = 7


@dataclass
class SmartMasteringConfig:
    sample_rate: int | None = None
    slope_db: float = USUAL_SLOPE_DB
    slope_hz: float = 1000.0
    smoothing_fraction: float = DEFAULT_SMOOTHING_OCTAVES
    multiband: MultibandParams = field(default_factory=MultibandParams)
    limiter: LimiterParams = field(default_factory=LimiterParams)
    target_lufs: float = -8.5
    work_lufs: float = -18.0
    correction_strength: float = 1.0
    max_correction_db: float = 18.0
    max_treble_boost_db: float = 12.0
    treble_from_hz: float = 4000.0

    bass_db: float = 4.0
    bass_hz: float = 75.0
    bass_octaves: float = 1.5
    warmth_db: float = 2.5
    warmth_hz: float = 120.0
    warmth_octaves: float = 1.3
    presence_db: float = 4.0
    presence_hz: float = 3000.0
    presence_octaves: float = 1.5
    mud_db: float = -2.5
    mud_hz: float = 300.0
    mud_octaves: float = 1.0
    air_db: float = 5.5
    air_hz: float = 12000.0
    air_octaves: float = 1.8

    bass_enhance_mix: float = 0.3
    bass_mono_hz: float | None = 160.0
    exciter_mix: float = 1.0
    stereo_width: float = 1.3
    width_from_hz: float = 4000.0
    max_side_ratio: float | None = 0.5
    min_stereo_width: float = 0.6

    low_cut: int | None = 30
    high_cut: int | None = 20000
    phase_type: str = "minimal"

    expansion_db: float = 0.0
    expansion_low_hz: float = 300.0
    expansion_high_hz: float = 6000.0
    expansion_bands: int = 4
    expansion_window_ms: float = 3000.0
    expansion_attack_ms: float = 20.0
    expansion_release_ms: float = 200.0
    expansion_ratio: float = 0.5
    pre_limiter_rise_lu: float = 1.5
    balance_channels: bool = True
    max_balance_db: float = 3.0
    heal_strength: float = 1.0
    final_match_db: float = 6.0
    treble_knee_hz: float = 2000.0
    treble_slope_db: float = 4.0
    tone_room_db: float = 4.0
    tone_flavor: float = 0.5
    presence_flavor: float = 0.75
    keep_source_loudness: bool = True
    groove_pump_db: float = 2.5
    groove_kick_db: float = 5.0
    groove_bass_duck_db: float = 2.0
    groove_bass_on_kicks: bool = False
    loudest_lufs: float = -6.0
    keep_dynamics: float = 1.0
    contrast: float = 1.0
    genre_tone_db: float = 6.0


FINISHED_MARK = "korshmer: made of finished records"
FINISHED_RECORDS = {
    "target_lufs": -8.5,
    "correction_strength": 0.5,
    "max_correction_db": 4.0,
    "max_treble_boost_db": 2.0,
    "final_match_db": 2.0,
    "bass_db": 0.5,
    "warmth_db": 0.5,
    "presence_db": 0.5,
    "mud_db": -1.0,
    "air_db": 0.0,
    "exciter_mix": 0.0,
    "bass_enhance_mix": 0.0,
    "bass_mono_hz": 100.0,
    "stereo_width": 1.0,
    "max_side_ratio": None,
    "groove_pump_db": 0.0,
    "contrast": 2.0,
    "genre_tone_db": 3.0,
    "groove_kick_db": 2.0,
    "groove_bass_duck_db": 3.0,
    "groove_bass_on_kicks": True,
}


def mark_finished(path):
    try:
        with soundfile.SoundFile(path, "r+") as sound:
            sound.comment = FINISHED_MARK
    except (OSError, RuntimeError, AttributeError) as error:
        logging.warning(f"Could not mark '{path}': {error}")


def is_finished(path):
    try:
        with soundfile.SoundFile(path) as sound:
            return sound.comment == FINISHED_MARK
    except (OSError, RuntimeError, AttributeError):
        return False


@passthrough_empty_audio
def resample(y, sr, target_sr=44100):
    validate_sample_rate(sr)
    validate_sample_rate(target_sr)
    if np.issubdtype(y.dtype, np.integer):
        y = librosa.util.buf_to_float(y)
    else:
        y = y.astype(np.float64)
    return librosa.resample(y, orig_sr=sr, target_sr=target_sr)


@njit(cache=True, fastmath=True)
def _decoupled_envelope(env_db, attack_coef, release_coef):
    out = np.empty_like(env_db)
    prev = env_db[0]
    for i in range(len(env_db)):
        coef = attack_coef if env_db[i] > prev else release_coef
        prev = coef * prev + (1.0 - coef) * env_db[i]
        out[i] = prev
    return out


@njit(cache=True, fastmath=True)
def _limiter_release(gs_db, rc_fast, rc_slow, w_slow):
    n = gs_db.shape[0]
    out = np.empty(n)
    f = 0.0
    s = 0.0
    for i in range(n):
        g = gs_db[i]
        f = min(g, f * rc_fast)
        s = min(g, s * rc_slow)
        out[i] = w_slow * s + (1.0 - w_slow) * f
    return out


def _zero_phase(sos: np.ndarray, y: np.ndarray) -> np.ndarray:
    if y.ndim < 2:
        result: np.ndarray = sosfiltfilt(sos, y, axis=-1)
        return result
    filtered = np.empty(y.shape, dtype=np.float64)
    for index, row in enumerate(y):
        filtered[index] = sosfiltfilt(sos, row, axis=-1)
    return filtered


def _peak_power(band: np.ndarray, win: int) -> np.ndarray:
    power: np.ndarray = uniform_filter1d(
        band[0] ** 2, size=win, axis=-1, mode="nearest"
    )
    for row in band[1:]:
        np.maximum(
            power,
            uniform_filter1d(row**2, size=win, axis=-1, mode="nearest"),
            out=power,
        )
    return power


def mastering_memory_bytes(
    samples: int, rate: float, target_rate: float
) -> int:
    at_target = samples * float(target_rate) / float(rate)
    return int(MASTERING_PEAK_COPIES * at_target * 2 * 8)


def _require_free_memory(samples: int, rate: float, target_rate: float) -> None:
    needed = mastering_memory_bytes(samples, rate, target_rate)
    free = int(psutil.virtual_memory().available)
    if needed > free:
        raise MemoryError(
            f"Mastering this {samples / rate / 60.0:.0f}-minute song needs about "
            f"{needed / 1e9:.1f} GB of free memory and only {free / 1e9:.1f} GB "
            "is free. Close other programs or master a shorter part."
        )


def _lowered_rate(x: np.ndarray, factor: int, kernel: np.ndarray) -> np.ndarray:
    count = -(-x.shape[-1] // factor)
    reach = 2 * (kernel.shape[0] // factor + 1)
    lowered = np.empty((x.shape[0], count), dtype=np.float64)
    block = max(1, TRUE_PEAK_BLOCK // factor)
    for index, row in enumerate(x):
        for first in range(0, count, block):
            last = min(count, first + block)
            before = min(first, reach)
            piece = row[(first - before) * factor : (last + reach) * factor]
            delay = (kernel.shape[0] - 1) // 2
            smooth = signal.oaconvolve(piece, kernel)
            down = smooth[delay : delay + piece.shape[-1] : factor]
            lowered[index, first:last] = down[before : before + last - first]
    return lowered


def _raised_rate(x: np.ndarray, factor: int, kernel: np.ndarray) -> np.ndarray:
    count = x.shape[-1]
    reach = 2 * (kernel.shape[0] // factor + 1)
    delay = (kernel.shape[0] - 1) // 2
    taps = kernel * factor
    raised = np.empty((x.shape[0], count * factor), dtype=np.float32)
    block = max(1, TRUE_PEAK_BLOCK // factor)
    for index, row in enumerate(x):
        for first in range(0, count, block):
            last = min(count, first + block)
            before = min(first, reach)
            piece = row[first - before : min(count, last + reach)]
            stuffed = np.zeros(piece.shape[-1] * factor)
            stuffed[::factor] = piece
            up = signal.oaconvolve(stuffed, taps)[
                delay : delay + stuffed.shape[-1]
            ]
            raised[index, first * factor : last * factor] = up[
                before * factor : (before + last - first) * factor
            ]
    return raised


def _true_peaks(x: np.ndarray, factor: int, kernel: np.ndarray) -> np.ndarray:
    count = x.shape[-1]
    if factor <= 1:
        result: np.ndarray = np.abs(x).max(axis=0)
        return result
    reach = kernel.shape[0] // factor + 1
    peaks = np.zeros(count)
    for row in x:
        for first in range(0, count, LIMITER_BLOCK):
            last = min(count, first + LIMITER_BLOCK)
            before = min(first, reach)
            piece = row[first - before : last + reach]
            high = signal.resample_poly(piece, factor, 1, window=kernel)
            high = high[before * factor : (before + last - first) * factor]
            np.maximum(
                peaks[first:last],
                np.abs(high).reshape(-1, factor).max(axis=1),
                out=peaks[first:last],
            )
    return peaks


def _soft_clipped(
    x: np.typing.NDArray[np.floating[Any]], knee: float, limit: float
) -> np.typing.NDArray[np.floating[Any]]:
    span = limit - knee
    level = np.abs(x)
    over = level > knee
    shaped: np.typing.NDArray[np.floating[Any]] = np.asarray(
        x.copy(), dtype=x.dtype
    )
    shaped[over] = np.sign(x[over]) * (
        knee + span * np.tanh((level[over] - knee) / span)
    )
    return np.asarray(shaped, dtype=x.dtype)


def _band_limited_clip_inplace(
    x: np.ndarray, knee: float, limit: float, kernel: np.ndarray
) -> None:
    reach = kernel.shape[0]
    count = x.shape[-1]
    taps = kernel[None, :].astype(np.float64)
    before = np.zeros((x.shape[0], 0))
    for first in range(0, count, TRUE_PEAK_BLOCK):
        last = min(count, first + TRUE_PEAK_BLOCK)
        ahead = x[:, last : min(count, last + reach)].astype(np.float64)
        middle = x[:, first:last].astype(np.float64)
        piece = np.concatenate([before, middle, ahead], axis=-1)
        before = middle[:, max(0, middle.shape[-1] - reach) :]
        excess = _soft_clipped(piece, knee, limit) - piece
        if not np.any(excess):
            continue
        smooth = signal.oaconvolve(excess, taps, mode="same", axes=-1)
        start = piece.shape[-1] - ahead.shape[-1] - middle.shape[-1]
        x[:, first:last] += smooth[:, start : start + last - first].astype(
            x.dtype
        )


def _polyphase(kernel: np.ndarray, factor: int, length: int) -> np.ndarray:
    centred = np.zeros(-(-length // factor) * factor)
    offset = (length - kernel.shape[0]) // 2
    centred[offset : offset + kernel.shape[0]] = kernel
    phases: np.ndarray = centred.reshape(-1, factor).T * factor
    return phases


def _strict_true_peaks(
    x: np.ndarray, factor: int, kernel: np.ndarray
) -> np.ndarray:
    if factor <= 1:
        return _true_peaks(x, factor, kernel)
    standard = signal.firwin(
        METER_TAPS_PER_FACTOR * factor + 1,
        1.0 / factor,
        window=("kaiser", 5.0),
    )
    length = max(kernel.shape[0], standard.shape[0])
    filters = np.concatenate(
        [
            _polyphase(kernel, factor, length),
            _polyphase(standard, factor, length),
        ]
    ).astype(np.float32)
    reach = filters.shape[1]
    shift = reach // 2
    count = x.shape[-1]
    peaks = np.zeros(count)
    for row in x:
        for first in range(0, count, TRUE_PEAK_BLOCK):
            last = min(count, first + TRUE_PEAK_BLOCK)
            low = max(0, first - reach)
            piece = row[low : min(count, last + reach)].astype(np.float32)
            heard = np.abs(
                signal.oaconvolve(piece[None, :], filters, axes=-1)
            ).max(axis=0)
            start = first - low + shift
            np.maximum(
                peaks[first:last],
                heard[start : start + last - first],
                out=peaks[first:last],
            )
    return peaks


def _build_oversampling_kernel(
    sr: int, os_factor: int, kaiser_beta: float
) -> np.ndarray:
    if os_factor <= 1:
        return np.ones(1)
    result: np.ndarray = firwin(
        OVERSAMPLING_TAPS_PER_FACTOR * os_factor + 1,
        sr / 2.0,
        window=("kaiser", kaiser_beta),
        fs=sr * os_factor,
    )
    return result


def _saturate_analog_warmth(
    band: np.ndarray, sr: int, drive: float, oversample: int
) -> np.ndarray:

    def curve(x):
        xd = x * drive
        return np.tanh(xd) + 0.14 * xd * np.abs(xd) / (1.0 + np.abs(xd))

    if oversample <= 1:
        result: np.ndarray = curve(band)
        return result

    kernel = _build_oversampling_kernel(sr, oversample, EXCITER_KAISER_BETA)
    delay = (kernel.shape[0] - 1) // 2
    reach = 2 * (kernel.shape[0] // oversample + 1)
    raise_kernel = (kernel * oversample).astype(np.float32)
    lower_kernel = kernel.astype(np.float32)
    saturated = np.empty(band.shape, dtype=np.float64)
    for index, row in enumerate(band):
        for first in range(0, row.shape[-1], SATURATION_BLOCK):
            last = min(row.shape[-1], first + SATURATION_BLOCK)
            before = min(first, reach)
            piece = row[first - before : min(row.shape[-1], last + reach)]
            stuffed = np.zeros(piece.shape[-1] * oversample, dtype=np.float32)
            stuffed[::oversample] = piece
            up = signal.oaconvolve(stuffed, raise_kernel)
            distorted = curve(up[delay : delay + stuffed.shape[-1]])
            down = signal.oaconvolve(distorted, lower_kernel)
            down = down[delay : delay + stuffed.shape[-1] : oversample]
            saturated[index, first:last] = down[before : before + last - first]
    return saturated


def _band_envelope(band: np.ndarray, sr: int) -> np.ndarray:
    level = np.max(np.abs(band), axis=0)
    pre = min(level.shape[-1] - 1, int(sr * EXCITER_ENV_PREROLL_MS / 1000.0))
    level = np.concatenate([level[pre:0:-1], level])
    ac = float(np.exp(-1.0 / (sr * EXCITER_DUCK_ATTACK_MS / 1000.0)))
    rc = float(np.exp(-1.0 / (sr * EXCITER_DUCK_RELEASE_MS / 1000.0)))
    result: np.ndarray = _decoupled_envelope(
        np.ascontiguousarray(level), ac, rc
    )[pre:]
    return result


def _plan_band(
    sr: int,
    band_hz: tuple[float, float],
    settings: ExciterSettings,
) -> ExciterBandPlan | None:
    nyquist = sr / 2.0
    low_hz, high_hz = band_hz

    f_low = max(low_hz, 20.0)
    f_high = min(high_hz, settings.ceiling_hz * 0.98)
    if f_low >= f_high - 10.0:
        return None

    order = (
        EXCITER_MAX_HARMONIC_ORDER_LOW
        if f_high <= EXCITER_ORDER_SPLIT_HZ
        else EXCITER_MAX_HARMONIC_ORDER
    )
    guard_low = f_high * EXCITER_GUARD_RATIO
    guard_high = min(settings.ceiling_hz, f_high * order)
    if guard_low >= guard_high - 50.0:
        return None

    is_oversampling_needed = f_high * order > nyquist
    return ExciterBandPlan(
        f_low=f_low,
        f_high=f_high,
        guard_low=guard_low,
        guard_high=guard_high,
        oversample=settings.oversample if is_oversampling_needed else 2,
    )


def _band_cost(plan: ExciterBandPlan | None) -> float:
    if plan is None:
        return 0.0
    return (
        HARMONICS_BAND_BASE_COST
        + HARMONICS_BAND_COST_PER_OVERSAMPLE * plan.oversample
    )


def _excite_band(
    y: np.ndarray,
    sr: int,
    band_hz: tuple[float, float],
    settings: ExciterSettings,
) -> np.ndarray:
    plan = _plan_band(sr, band_hz, settings)
    if plan is None:
        return np.zeros_like(y)
    nyquist = sr / 2.0
    f_low, f_high = plan.f_low, plan.f_high
    guard_low, guard_high = plan.guard_low, plan.guard_high

    band_sos = butter(
        EXCITER_FILTER_ORDER,
        [f_low / nyquist, f_high / nyquist],
        btype="band",
        output="sos",
    )
    band = _zero_phase(band_sos, y)
    if np.max(np.abs(band)) <= EXCITER_SILENCE_LEVEL:
        return np.zeros_like(y)

    env = _band_envelope(band, sr)
    env_floor = float(np.max(env)) * 10.0 ** (EXCITER_ENV_FLOOR_DB / 20.0)
    if env_floor <= EXCITER_SILENCE_LEVEL:
        return np.zeros_like(y)
    rms_band = np.sqrt(np.mean(band**2))
    normalized = band
    del band
    normalized /= np.maximum(env, env_floor)[None, :]
    np.clip(
        normalized,
        -EXCITER_NORMALIZED_LIMIT,
        EXCITER_NORMALIZED_LIMIT,
        out=normalized,
    )

    drive = min(
        EXCITER_PEAK_DRIVE if settings.drive is None else settings.drive,
        EXCITER_MAX_DRIVE,
    )
    saturated = _saturate_analog_warmth(normalized, sr, drive, plan.oversample)

    wn0 = np.clip(guard_low / nyquist, 0.01, 0.98)
    wn1 = np.clip(guard_high / nyquist, wn0 + 0.01, 0.995)
    harmonics_sos = butter(
        EXCITER_FILTER_ORDER,
        [wn0, wn1],
        btype="band",
        output="sos",
    )
    del normalized
    harmonics = _zero_phase(harmonics_sos, saturated)
    del saturated
    harmonics *= env[None, :]
    del env

    rms_harmonics = np.sqrt(np.mean(harmonics**2))
    if rms_harmonics <= EXCITER_SILENCE_LEVEL:
        return np.zeros_like(y)

    cap_db = _harmonic_cap_db(f_high)
    harmonics *= rms_band * 10.0 ** (cap_db / 20.0) / (rms_harmonics + 1e-12)
    return harmonics


def _harmonic_cap_db(freq_hz: float) -> float:
    if freq_hz <= EXCITER_CAP_SPLIT_HZ:
        return EXCITER_HARMONIC_CAP_DB_LOW
    return EXCITER_HARMONIC_CAP_DB_HIGH


def _generate_harmonics(
    y: np.ndarray,
    sr: int,
    edges_hz: np.ndarray,
    settings: ExciterSettings,
    progress: MasteringProgress,
    feeds: Callable[[tuple[float, float]], bool] = lambda _band: True,
) -> np.ndarray:
    n = y.shape[-1]
    pre = min(n - 1, int(sr * EXCITER_EDGE_PAD_MS / 1000.0))
    padded = np.pad(y, ((0, 0), (pre, pre)), mode="reflect")
    harmonics = np.zeros_like(padded)
    bands = [band for band in pairwise(edges_hz) if feeds(band)]
    if not bands:
        return harmonics[:, pre : pre + n]
    costs = [_band_cost(_plan_band(sr, band_hz, settings)) for band_hz in bands]
    all_costs = sum(costs) or 1.0
    workers = _bands_at_once(len(bands), padded.nbytes)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        waiting: deque = deque()
        finished = 0
        for band_hz in bands:
            waiting.append(
                pool.submit(_excite_band, padded, sr, band_hz, settings)
            )
            if len(waiting) >= workers:
                harmonics += waiting.popleft().result()
                finished += 1
                progress.advance(
                    sum(costs[:finished]) / all_costs,
                    f"band {finished} of {len(bands)}",
                )
        while waiting:
            harmonics += waiting.popleft().result()
            finished += 1
            progress.advance(
                sum(costs[:finished]) / all_costs,
                f"band {finished} of {len(bands)}",
            )
    return harmonics[:, pre : pre + n]


def _bands_at_once(band_count: int, song_bytes: int) -> int:
    affordable = int(
        EXCITER_WORKING_BYTES // (EXCITER_COPIES_PER_BAND * song_bytes)
    )
    return max(
        1,
        min(
            band_count,
            compute_worker_count(KIND_COMPUTE),
            affordable,
            EXCITER_MAX_BANDS_AT_ONCE,
        ),
    )


def _compute_band_centers_hz(low_hz: float, ceiling_hz: float) -> np.ndarray:
    count = int(
        np.floor(np.log2(ceiling_hz / low_hz) * EXCITER_BANDS_PER_OCTAVE)
    )
    return low_hz * 2.0 ** (np.arange(count + 1) / EXCITER_BANDS_PER_OCTAVE)


def _measure_band_powers_db(
    y: np.ndarray, sr: int, centers_hz: np.ndarray
) -> np.ndarray:
    mono = np.mean(y, axis=0)
    freqs, psd = welch(
        mono, fs=sr, nperseg=min(EXCITER_NPERSEG, mono.shape[-1])
    )
    half_band = 2.0 ** (0.5 / EXCITER_BANDS_PER_OCTAVE)
    powers = np.array(
        [
            np.sum(
                psd[
                    (freqs >= center / half_band) & (freqs < center * half_band)
                ]
            )
            for center in centers_hz
        ]
    )
    result: np.ndarray = 10.0 * np.log10(
        np.maximum(powers, EXCITER_POWER_FLOOR)
    )
    return result


def _find_cutoff_index(dry_db: np.ndarray) -> int | None:
    for k in range(4, dry_db.shape[0]):
        level_below = np.median(dry_db[k - 4 : k])
        if level_below - np.max(dry_db[k:]) >= EXCITER_CUTOFF_DROP_DB:
            return k
    return None


def _project_levels_db(
    dry_db: np.ndarray, centers_hz: np.ndarray, cutoff: int
) -> np.ndarray:
    log_f = np.log2(centers_hz)
    below = np.arange(dry_db.shape[0]) < cutoff
    valid = below & (dry_db > np.max(dry_db[below]) - EXCITER_TREND_RANGE_DB)
    trend = np.full_like(dry_db, -np.inf)
    for _ in range(3):
        if np.count_nonzero(valid) < 3:
            return np.full_like(dry_db, -np.inf)
        slope = np.polyfit(log_f[valid], dry_db[valid], 1)[0]
        slope = float(
            np.clip(
                slope,
                EXCITER_FILL_SLOPE_MIN_DB_PER_OCTAVE,
                EXCITER_FILL_SLOPE_DB_PER_OCTAVE,
            )
        )
        intercept = float(np.mean(dry_db[valid] - slope * log_f[valid]))
        trend = intercept + slope * log_f
        valid = valid & (dry_db >= trend - EXCITER_HOLE_DEPTH_DB)
    result: np.ndarray = np.minimum(
        trend, np.median(dry_db[max(0, cutoff - 4) : cutoff])
    )
    return result


def _find_holes(
    dry_db: np.ndarray, centers_hz: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    start = int(np.searchsorted(centers_hz, EXCITER_HOLE_MIN_HZ))
    cutoff = _find_cutoff_index(dry_db)
    if cutoff is not None:
        start = min(start, cutoff)
    if start < 4 or start >= dry_db.shape[0]:
        return None
    trend_db = _project_levels_db(dry_db, centers_hz, start)
    trend_db = trend_db + EXCITER_FILL_BOOST_DB
    is_hole = (np.arange(dry_db.shape[0]) >= start) & (
        dry_db < trend_db - EXCITER_HOLE_DEPTH_DB
    )
    return is_hole, trend_db


def _compute_fill_gains(
    dry_db: np.ndarray,
    harmonics_db: np.ndarray,
    centers_hz: np.ndarray,
    mix: float,
) -> np.ndarray:
    found = _find_holes(dry_db, centers_hz)
    if found is None:
        return np.zeros_like(dry_db)
    is_hole, trend_db = found
    deficit_power = 10.0 ** (trend_db / 10.0) - 10.0 ** (dry_db / 10.0)
    harmonics_power = 10.0 ** (harmonics_db / 10.0)
    has_harmonics = harmonics_db > 10.0 * np.log10(EXCITER_POWER_FLOOR) + 1.0
    gains = np.sqrt(
        mix
        * np.maximum(deficit_power, 0.0)
        / np.maximum(harmonics_power, EXCITER_POWER_FLOOR)
    )
    gains = np.where(is_hole & has_harmonics, gains, 0.0)
    result: np.ndarray = np.minimum(
        gains, 10.0 ** (EXCITER_MAX_FILL_GAIN_DB / 20.0)
    )
    return result


def _build_fill_filter(
    centers_hz: np.ndarray, gains: np.ndarray, sr: int
) -> np.ndarray:
    grid_hz = np.linspace(0.0, sr / 2.0, EXCITER_NPERSEG // 2 + 1)
    curve = np.interp(
        np.log2(np.maximum(grid_hz, 1.0)),
        np.log2(centers_hz),
        gains,
        left=0.0,
        right=0.0,
    )
    result: np.ndarray = firwin2(
        EXCITER_FIR_TAPS, np.clip(grid_hz / (sr / 2.0), 0.0, 1.0), curve
    )
    return result


def _fill_block(
    dry: np.ndarray,
    harmonics: np.ndarray,
    sr: int,
    centers_hz: np.ndarray,
    active: np.ndarray,
    mix: float,
) -> np.ndarray:
    gains = _compute_fill_gains(
        _measure_band_powers_db(dry, sr, centers_hz),
        _measure_band_powers_db(harmonics, sr, centers_hz),
        centers_hz,
        mix,
    )
    gains = np.where(active, gains, 0.0)
    if not np.any(gains > 0.0):
        return np.zeros_like(harmonics)
    result: np.ndarray = signal.oaconvolve(
        harmonics,
        _build_fill_filter(centers_hz, gains, sr)[None, :],
        mode="same",
        axes=-1,
    )
    return result


def _holes_anywhere(
    y: np.ndarray, sr: int, centers_hz: np.ndarray, block: int
) -> np.ndarray:
    holes = np.zeros(centers_hz.shape[0], dtype=bool)
    n = y.shape[-1]
    starts = range(0, max(n - block, 0) + 1, block // 2) if n > block else [0]
    for start in starts:
        found = _find_holes(
            _measure_band_powers_db(
                y[:, start : start + block], sr, centers_hz
            ),
            centers_hz,
        )
        if found is not None:
            holes |= found[0]
    return holes


@passthrough_empty_audio
def apply_exciter(
    y: np.ndarray,
    sr: int,
    low_hz: float = EXCITER_LOW_HZ,
    high_hz: float = EXCITER_HIGH_HZ,
    drive: float | None = None,
    oversample: int = 4,
    mix: float = 1.0,
    progress: MasteringProgress | None = None,
) -> np.ndarray:
    validate_sample_rate(sr)
    progress = progress or MasteringProgress()
    y = stereo(y, sr=sr)
    mix = float(np.clip(mix, 0.0, 1.0))
    if mix <= 0.0 or y.shape[-1] < EXCITER_MIN_SAMPLES:
        return y

    ceiling_hz = min(high_hz, sr / 2.0 * EXCITER_NYQUIST_FRACTION)
    if not (0.0 < low_hz < ceiling_hz - 100.0):
        low_hz = max(1000.0, ceiling_hz * 0.1)

    edges_hz = np.geomspace(low_hz, ceiling_hz, EXCITER_BAND_COUNT + 1)
    settings = ExciterSettings(
        drive=drive, oversample=oversample, ceiling_hz=ceiling_hz
    )
    progress.begin(STAGE_HARMONICS)
    centers_hz = _compute_band_centers_hz(low_hz, ceiling_hz)
    active = centers_hz >= edges_hz[1]
    n = y.shape[-1]
    block = int(round(EXCITER_BLOCK_SECONDS * sr))
    block += block % 2
    holes = _holes_anywhere(y, sr, centers_hz, block) & active
    if not np.any(holes):
        progress.begin(STAGE_TREBLE_FILL)
        return y

    def feeds(band_hz: tuple[float, float]) -> bool:
        plan = _plan_band(sr, band_hz, settings)
        if plan is None:
            return False
        step = 2.0 ** (1.0 / EXCITER_BANDS_PER_OCTAVE)
        reach = (centers_hz >= plan.guard_low / step) & (
            centers_hz <= plan.guard_high * step
        )
        return bool(np.any(holes & reach))

    harmonics = _generate_harmonics(y, sr, edges_hz, settings, progress, feeds)
    progress.begin(STAGE_TREBLE_FILL)
    if n <= block:
        result: np.ndarray = y + _fill_block(
            y, harmonics, sr, centers_hz, active, mix
        )
        return result

    hop = block // 2
    window = signal.windows.hann(block, sym=False)[None, :]
    total = (int(np.ceil((n + hop) / hop)) + 1) * hop
    pad = ((0, 0), (hop, total - hop - n))
    y_pad = np.pad(y, pad, mode="reflect")
    h_pad = np.pad(harmonics, pad, mode="reflect")
    del harmonics
    air = np.zeros_like(y_pad)
    for start in range(0, total - block + 1, hop):
        progress.advance(start / total)
        seg = slice(start, start + block)
        air[:, seg] += window * _fill_block(
            y_pad[:, seg], h_pad[:, seg], sr, centers_hz, active, mix
        )
    del y_pad, h_pad
    result = air[:, hop : hop + n]
    result += y
    return result


@passthrough_empty_audio
def apply_bass_enhancer(
    y: np.ndarray,
    sr: int,
    f_lo: float = 35.0,
    f_hi: float = 140.0,
    f_hp: float = 75.0,
    f_lp: float = 600.0,
    mix: float = 0.28,
    drive: float = 2.0,
) -> np.ndarray:
    validate_sample_rate(sr)
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    if mix <= 0.0 or y.shape[-1] < 256:
        return y

    ny = sr / 2.0
    wn_lo = np.clip(f_lo / ny, 0.001, 0.45)
    wn_hi = np.clip(f_hi / ny, wn_lo + 0.01, 0.48)
    bass = sosfiltfilt(
        butter(2, [wn_lo, wn_hi], btype="band", output="sos"), y, axis=-1
    )
    rms_b = float(np.sqrt(np.mean(bass**2)))
    if rms_b < 1e-9:
        return y

    u = np.mean(bass, axis=0) / (3.0 * rms_b)

    harm = np.tanh(drive * u) + 0.25 * (u * np.abs(u))
    harm = sosfiltfilt(
        butter(2, np.clip(f_hp / ny, 0.001, 0.45), btype="high", output="sos"),
        harm,
    )
    harm = sosfiltfilt(
        butter(2, np.clip(f_lp / ny, 0.01, 0.85), btype="low", output="sos"),
        harm,
    )

    rms_h = float(np.sqrt(np.mean(harm**2)))
    harm = harm * (mix * rms_b / (rms_h + 1e-12))
    result: np.ndarray = y + harm[None, :]
    return result


def stereo(*y_s, lr=True, sr=44100):
    validate_sample_rate(sr)
    for y in y_s:
        validate_audio_not_empty(y)
    stereo_result = None

    if lr and len(y_s) == 2:
        a, b = y_s
        a = stereo(a)
        b = stereo(b)
        _l, _r = pad_audio(a, b)
        y_s = [np.vstack([_l[0], _r[1]])]

    for y in y_s:
        was_mono = y.ndim == 1
        if was_mono:
            y = y[np.newaxis, :]
            y = np.vstack([y, y])
        if y.ndim > 2:
            y = np.vstack([y[0], y[1]])
        if not was_mono and y.shape[0] > 2 and y.shape[1] < y.shape[0]:
            y = y.T

        y = np.asarray(y, dtype=np.float64)

        if stereo_result is None:
            stereo_result = y
        else:
            region_s = max(stereo_result.shape[-1], y.shape[-1]) / sr
            stereo_result = mix_audio(
                stereo_result,
                y,
                sr,
                weight=0.5,
                fade_duration=min(2.0, region_s),
            )
    return stereo_result


def pad_audio(y1: np.ndarray, y2: np.ndarray):
    y1 = stereo(y1)
    y2 = stereo(y2)
    max_len = max(y1.shape[1], y2.shape[1])
    y1_padded = np.zeros((y1.shape[0], max_len), dtype=np.float64)
    y2_padded = np.zeros((y2.shape[0], max_len), dtype=np.float64)
    y1_padded[:, : y1.shape[1]] = y1
    y2_padded[:, : y2.shape[1]] = y2
    return y1_padded, y2_padded


def mix_audio(
    y1: np.ndarray,
    y2: np.ndarray,
    sr: int,
    weight: float = 0.3,
    fade_duration: float = 2.0,
    duck_depth: float = 0.3,
    cutoff_hz: int | None = None,
):
    validate_sample_rate(sr)
    validate_audio_not_empty(y1)
    validate_audio_not_empty(y2)

    y1 = np.asarray(y1, dtype=np.float64)
    y2 = np.asarray(y2, dtype=np.float64)

    y1, y2 = stereo(y1), stereo(y2)
    y1_padded, y2_padded = pad_audio(y1, y2)

    y1_padded = y1_padded.T
    y2_padded = y2_padded.T

    if cutoff_hz is None:
        y1_filtered = y1_padded
    else:
        nyquist = 0.5 * sr
        normal_cutoff = cutoff_hz / nyquist
        b, a = butter(4, normal_cutoff, btype="low", analog=False)
        y1_filtered = lfilter(b, a, y1_padded, axis=0)

    window_size = int(sr * 0.1)
    envelope = np.abs(y2_padded.mean(axis=1))
    envelope = np.convolve(
        envelope, np.ones(window_size) / window_size, mode="same"
    )

    if np.max(envelope) > 0:
        envelope = envelope / np.max(envelope)
    envelope = envelope[:, np.newaxis]

    y1_processed = (y1_padded * (1 - envelope)) + (y1_filtered * envelope)
    duck_mask = 1.0 - (envelope * (1.0 - duck_depth))
    y_length = len(y1_padded)

    validate_fade_duration(fade_duration, y_length / sr)
    fade_samples = max(1, min(int(fade_duration * sr), y_length))
    t = np.linspace(0, np.pi / 2, fade_samples).reshape(-1, 1)
    fade_in, fade_out = np.sin(t), np.cos(t)

    mask1 = np.ones((y_length, 1)) * weight
    mask1[-fade_samples:] *= fade_out

    mask2 = np.zeros((y_length, 1))
    mask2[:fade_samples] = (1.0 - weight) * fade_in
    mask2[fade_samples:] = 1.0 - weight

    y1_weighted = y1_processed * mask1 * duck_mask
    y2_weighted = y2_padded * mask2
    y_mixed = y1_weighted + y2_weighted

    max_val = np.max(np.abs(y_mixed))
    if max_val > 1.0:
        y_mixed /= max_val

    if y_mixed.shape[0] > y_mixed.shape[1]:
        y_mixed = y_mixed.T

    return y_mixed


@passthrough_empty_audio
def freq_cut(y: np.ndarray, sr: int, low_cut: int | None, high_cut: int | None):
    validate_sample_rate(sr)
    y = np.array(y, dtype=np.float64)
    if y.size == 0:
        return y

    y -= np.mean(y, axis=-1, keepdims=True)
    nyquist = sr / 2.0
    min_len = 64

    if y.shape[-1] > min_len:
        if high_cut and 0 < high_cut < nyquist:
            sos = butter(4, high_cut / nyquist, btype="low", output="sos")
            y = sosfiltfilt(sos, y, axis=-1)

        if low_cut and 0 < low_cut < nyquist:
            sos = butter(4, low_cut / nyquist, btype="high", output="sos")
            y = sosfiltfilt(sos, y, axis=-1)

    return y


class SmartMastering:
    _profiling_data: dict[str, float] = {}
    _profiling: bool

    def update_bands(self) -> None:
        count = self.multiband_params.num_bands
        freq_min = self.low_cut or 30.0
        freq_max = self.high_cut or min(
            self.resampling_target / 2 - 100.0, 18000.0
        )
        fcs = generate_bands(freq_min, freq_max, count)
        self.bands = self.multiband_params.make_bands(fcs, freq_min, freq_max)

    @property
    def slope_db(self) -> float:
        return self._slope_db

    @slope_db.setter
    def slope_db(self, value: float) -> None:
        self._slope_db = value
        self.update_bands()

    @classmethod
    def enable_profiling(cls, enabled: bool = True) -> None:
        cls._profiling_data.clear()
        cls._profiling = enabled

    @classmethod
    def get_profile(cls) -> dict[str, float]:
        return dict(cls._profiling_data)

    @classmethod
    def _profile(cls, name: str, duration: float) -> None:
        if not getattr(cls, "_profiling", False):
            return
        cls._profiling_data[name] = (
            cls._profiling_data.get(name, 0.0) + duration
        )

    def _timed(self, name, fn, *args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        self._profile(name, time.perf_counter() - start)
        return result

    def __init__(
        self,
        config: SmartMasteringConfig | None = None,
    ) -> None:
        cfg = config or SmartMasteringConfig()
        self.resampling_target = 44100
        self.sr = (
            validate_sample_rate(cfg.sample_rate)
            if cfg.sample_rate is not None
            else self.resampling_target
        )
        self._slope_db = (
            cfg.slope_db
            if cfg.slope_db is not None
            else SmartMasteringConfig().slope_db
        )
        self.slope_hz = cfg.slope_hz or SmartMasteringConfig().slope_hz
        self.smoothing_fraction = (
            cfg.smoothing_fraction
            if cfg.smoothing_fraction is not None
            else DEFAULT_SMOOTHING_OCTAVES
        )

        self.multiband_params = (
            cfg.multiband or SmartMasteringConfig().multiband
        )
        self.limiter_defaults = cfg.limiter or SmartMasteringConfig().limiter
        self.target_lufs = cfg.target_lufs or SmartMasteringConfig().target_lufs
        self.low_cut = cfg.low_cut or SmartMasteringConfig().low_cut
        self.high_cut = cfg.high_cut or SmartMasteringConfig().high_cut
        self.correction_strength = (
            cfg.correction_strength
            if cfg.correction_strength is not None
            else SmartMasteringConfig().correction_strength
        )
        self.phase_type = cfg.phase_type or SmartMasteringConfig().phase_type
        self.work_lufs = cfg.work_lufs
        self.max_correction_db = cfg.max_correction_db
        self.max_treble_boost_db = cfg.max_treble_boost_db
        self.treble_from_hz = cfg.treble_from_hz
        self.presence_db = cfg.presence_db
        self.presence_hz = cfg.presence_hz
        self.presence_octaves = cfg.presence_octaves
        self.mud_db = cfg.mud_db
        self.mud_hz = cfg.mud_hz
        self.mud_octaves = cfg.mud_octaves
        self.exciter_mix = cfg.exciter_mix
        self.stereo_width = cfg.stereo_width
        self.width_from_hz = cfg.width_from_hz
        self.max_side_ratio = cfg.max_side_ratio
        self.min_stereo_width = cfg.min_stereo_width
        self.bass_db, self.bass_hz, self.bass_octaves = (
            cfg.bass_db,
            cfg.bass_hz,
            cfg.bass_octaves,
        )
        self.warmth_db, self.warmth_hz, self.warmth_octaves = (
            cfg.warmth_db,
            cfg.warmth_hz,
            cfg.warmth_octaves,
        )
        self.air_db, self.air_hz, self.air_octaves = (
            cfg.air_db,
            cfg.air_hz,
            cfg.air_octaves,
        )
        self.bass_enhance_mix = cfg.bass_enhance_mix
        self.bass_mono_hz = cfg.bass_mono_hz
        self.expansion_db = cfg.expansion_db
        self.expansion_low_hz = cfg.expansion_low_hz
        self.expansion_high_hz = cfg.expansion_high_hz
        self.expansion_bands = cfg.expansion_bands
        self.expansion_window_ms = cfg.expansion_window_ms
        self.expansion_attack_ms = cfg.expansion_attack_ms
        self.expansion_release_ms = cfg.expansion_release_ms
        self.expansion_ratio = cfg.expansion_ratio
        self.pre_limiter_rise_lu = cfg.pre_limiter_rise_lu
        self.balance_channels = cfg.balance_channels
        self.max_balance_db = cfg.max_balance_db
        self.heal_strength = cfg.heal_strength
        self.final_match_db = cfg.final_match_db
        self.treble_knee_hz = cfg.treble_knee_hz
        self.treble_slope_db = cfg.treble_slope_db
        self.tone_room_db = cfg.tone_room_db
        self.tone_flavor = cfg.tone_flavor
        self.presence_flavor = cfg.presence_flavor
        self.keep_source_loudness = cfg.keep_source_loudness
        self.groove = GrooveSettings(
            pump_db=cfg.groove_pump_db,
            kick_db=cfg.groove_kick_db,
            bass_duck_db=cfg.groove_bass_duck_db,
            bass_on_kicks=cfg.groove_bass_on_kicks,
        )
        self.loudest_lufs = cfg.loudest_lufs
        self.keep_dynamics = cfg.keep_dynamics
        self.contrast = cfg.contrast
        own_slope = self.slope_db != USUAL_SLOPE_DB
        self.genre_tone_db = 0.0 if own_slope else cfg.genre_tone_db
        self._limiter_drive = LIMITER_START_DRIVE_DB
        self._goal_lufs = self.target_lufs
        self._source_range: float | None = None
        self._final_aim: np.ndarray | None = None

        self.update_bands()
        self.nperseg = int(2 ** np.ceil(np.log2(self.sr / 5)))

    def _measure_spectrum(
        self, y_mono: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        NPERSEG = self.nperseg
        FLOOR_DB = -120.0
        CEILING_DB = 20.0

        if len(y_mono) < NPERSEG:
            y_mono_padded = np.pad(y_mono, (0, NPERSEG - len(y_mono)))
        else:
            y_mono_padded = y_mono

        f_axis, psd = signal.welch(
            y_mono_padded,
            fs=self.sr,
            nperseg=NPERSEG,
            noverlap=int(NPERSEG * 0.75),
            window=("kaiser", 18),
            scaling="density",
            average="mean",
            detrend="constant",
        )
        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-24))
        psd_db = np.clip(psd_db, FLOOR_DB, CEILING_DB)
        return psd_db, f_axis

    def _heard_spectrum(
        self, y: np.ndarray, smoothing_fraction: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        mono = np.mean(y, axis=0) if y.ndim > 1 else y
        psd_db, f_axis = self._measure_spectrum(mono)
        power = self._smooth_target_curve(
            10.0 ** (psd_db / 10.0), f_axis, smoothing_fraction
        )
        level_db: np.ndarray = 10.0 * np.log10(np.maximum(power, POWER_FLOOR))
        return level_db, f_axis

    def _final_match_db(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if self.final_match_db <= 0.0:
            return None
        measured_db, f_axis = self._heard_spectrum(y, FINAL_MATCH_OCTAVES)
        wanted_db = self._final_aim
        if wanted_db is None or wanted_db.shape != f_axis.shape:
            wanted_db = self._build_target_spectrum(f_axis) + self._tone_curve(
                f_axis
            )
        lo = float(self.low_cut or 28.0)
        hi = float(self.high_cut or f_axis[-1])
        band = (f_axis >= lo) & (f_axis <= hi)
        band &= measured_db > measured_db[band].max() - FINAL_MATCH_RANGE_DB
        if np.count_nonzero(band) < 8:
            return None
        weights = 1.0 / np.maximum(f_axis[band], 1.0)
        offset = np.average(
            measured_db[band] - wanted_db[band], weights=weights
        )
        correction_db = np.zeros_like(measured_db)
        correction_db[band] = np.clip(
            wanted_db[band] + offset - measured_db[band],
            -self.final_match_db,
            self.final_match_db,
        )
        correction_db = self._smooth_target_curve(
            correction_db, f_axis, FINAL_MATCH_OCTAVES
        )
        if np.max(np.abs(correction_db[band])) < FINAL_MATCH_MIN_DB:
            return None
        return f_axis, correction_db

    def _build_target_spectrum(self, f_axis: np.ndarray) -> np.ndarray:
        min_freq = self.low_cut if self.low_cut else 25.0
        max_freq = self.high_cut if self.high_cut else f_axis[-1]
        f_axis_safe = np.clip(f_axis, min_freq, max_freq)
        octaves = np.log2(f_axis_safe / self.slope_hz)
        result: np.ndarray = -self.slope_db * octaves
        if self.treble_slope_db:
            above = np.log2(f_axis_safe / self.treble_knee_hz)
            bend = TREBLE_BEND_OCTAVES * np.logaddexp(
                0.0, above / TREBLE_BEND_OCTAVES
            )
            result = result - self.treble_slope_db * bend
        return result

    def _aim_db(self, input_db: np.ndarray, f_axis: np.ndarray) -> np.ndarray:
        wanted = self._build_target_spectrum(f_axis) + self._tone_curve(f_axis)
        lo = float(self.low_cut or 28.0)
        hi = float(self.high_cut or f_axis[-1])
        band = (f_axis >= lo) & (f_axis <= hi)
        if not np.any(band):
            return np.array(input_db, copy=True)
        weights = 1.0 / np.maximum(f_axis[band], 1.0)
        wanted = wanted + np.average(
            input_db[band] - wanted[band], weights=weights
        )
        if self.tone_room_db <= 0.0:
            aim = wanted
        else:
            presence = self._presence_curve(f_axis)
            flavored = (
                input_db
                + self.tone_flavor * (self._tone_curve(f_axis) - presence)
                + self.presence_flavor * presence
            )
            off = flavored - wanted
            below = np.log2(self.bass_hz / np.maximum(f_axis, 1.0))
            room = self.tone_room_db * (1.0 + np.clip(below, 0.0, 1.0))
            muddy = np.exp(
                -0.5
                * (
                    np.log2(np.maximum(f_axis, 1.0) / self.mud_hz)
                    / (max(self.mud_octaves, 0.1) / 2.355)
                )
                ** 2
            )
            room = np.where(
                off > 0.0, room * (1.0 - MUD_ROOM_CUT * muddy), room
            )
            aim = wanted + off / (1.0 + (off / room) ** 4)
        if self.genre_tone_db > 0.0:
            from korshmer.audio_processing import mix_profiles

            aim = aim + mix_profiles.curve_moves(
                aim, f_axis, self.genre_tone_db
            )
        aim[~band] = input_db[~band]
        result: np.ndarray = aim
        return result

    def _smooth_target_curve(
        self,
        target_db: np.ndarray,
        f_axis: np.ndarray,
        smoothing_fraction: float | None = None,
    ) -> np.ndarray:
        if smoothing_fraction is None:
            smoothing_fraction = self.smoothing_fraction

        target_db = np.asarray(target_db, dtype=float)
        if not smoothing_fraction or smoothing_fraction <= 0 or len(f_axis) < 8:
            return np.copy(target_db)

        f = np.maximum(np.asarray(f_axis, dtype=float), 1.0)
        log_f = np.log2(f)
        pts_per_oct = 48
        grid = np.arange(log_f[1], log_f[-1], 1.0 / pts_per_oct)
        if len(grid) < 4:
            return np.copy(target_db)

        on_grid = np.interp(grid, log_f[1:], target_db[1:])
        sigma = max(smoothing_fraction * pts_per_oct / 2.355, 0.5)
        smoothed_grid = gaussian_filter1d(on_grid, sigma, mode="nearest")
        smoothed: np.ndarray = np.interp(log_f, grid, smoothed_grid)
        smoothed[0] = smoothed[1]
        return smoothed

    def _presence_curve(self, f_axis: np.ndarray) -> np.ndarray:
        f = np.maximum(np.asarray(f_axis, dtype=float), 1.0)
        sigma = max(self.presence_octaves, 0.1) / 2.355
        curve: np.ndarray = self.presence_db * np.exp(
            -0.5 * (np.log2(f / self.presence_hz) / sigma) ** 2
        )
        return curve

    def _tone_curve(self, f_axis: np.ndarray) -> np.ndarray:
        f = np.maximum(np.asarray(f_axis, dtype=float), 1.0)
        total: np.ndarray = np.zeros_like(f)
        for db, hz, octaves in (
            (self.bass_db, self.bass_hz, self.bass_octaves),
            (self.warmth_db, self.warmth_hz, self.warmth_octaves),
            (self.presence_db, self.presence_hz, self.presence_octaves),
            (self.mud_db, self.mud_hz, self.mud_octaves),
        ):
            if db:
                sigma = max(octaves, 0.1) / 2.355
                total += db * np.exp(-0.5 * (np.log2(f / hz) / sigma) ** 2)
        if self.air_db:
            width = max(self.air_octaves, 0.2) / 4.0
            total += self.air_db / (
                1.0 + np.exp(-np.log2(f / self.air_hz) / width)
            )
        return total

    def _phase(self, y: np.ndarray, tp: str) -> np.ndarray:
        if y.ndim == 2 and y.shape[1] < y.shape[0]:
            result: np.ndarray = self._phase(y.T, tp).T
            return result

        y_mono = np.mean(y, axis=0) if y.ndim > 1 else y

        input_db, f_axis = self._heard_spectrum(y_mono, self.smoothing_fraction)
        lo = float(self.low_cut or 28.0)
        hi = float(self.high_cut or f_axis[-1])
        band = (f_axis >= lo) & (f_axis <= hi)

        aim_db = self._aim_db(input_db, f_axis)
        correction_db = (aim_db - input_db) * self.correction_strength
        correction_db[~band] = 0.0

        lim = max(float(self.max_correction_db), 1e-3)
        correction_db = lim * np.tanh(correction_db / lim)
        treble = f_axis >= self.treble_from_hz
        correction_db[treble] = np.minimum(
            correction_db[treble], self.max_treble_boost_db
        )
        correction_db = self._smooth_target_curve(
            correction_db, f_axis, 1.0 / 6.0
        )
        source_db, source_f = self._heard_spectrum(y_mono, FINAL_MATCH_OCTAVES)
        self._final_aim = self._aim_db(source_db, source_f)

        audible_band = (f_axis >= 80.0) & (f_axis <= 8000.0)
        center_gain = (
            np.median(correction_db[audible_band])
            if np.any(audible_band)
            else 0.0
        )
        return self._apply_curve(y, correction_db - center_gain, tp)

    def _apply_curve(
        self, y: np.ndarray, correction_db: np.ndarray, tp: str
    ) -> np.ndarray:
        orig_len = y.shape[-1]
        H_lin = 10.0 ** (correction_db / 20.0)

        if tp == "minimal":
            log_mag = np.log(np.maximum(H_lin, 1e-12))
            cepstrum = np.fft.irfft(log_mag)
            n = len(cepstrum)
            lifter = np.zeros(n)
            lifter[0] = 1.0
            lifter[1 : n // 2] = 2.0
            if n % 2 == 0:
                lifter[n // 2] = 1.0

            causal_cepstrum = cepstrum * lifter
            min_phase_spectrum = np.exp(np.fft.rfft(causal_cepstrum))
            h_ir = np.fft.irfft(min_phase_spectrum)

            FIR_LEN = min(len(h_ir), 4096)
            h_ir_cut = h_ir[:FIR_LEN]
            window = np.ones(FIR_LEN)
            fade_size = FIR_LEN // 2
            if fade_size > 0:
                window[-fade_size:] = np.hamming(fade_size * 2)[fade_size:]

            h_ir_final = (h_ir_cut * window).reshape(
                (1,) * (y.ndim - 1) + (-1,)
            )
            out = signal.oaconvolve(y, h_ir_final, mode="full")

        elif tp == "linear":
            H_full = np.concatenate([H_lin, H_lin[-2:0:-1]])
            h = np.real(np.fft.ifft(H_full))
            h_centered = np.fft.fftshift(h)
            FIR_LEN = min(len(h), 4096)
            center = len(h_centered) // 2
            half_len = FIR_LEN // 2
            h_final = h_centered[center - half_len : center + half_len]
            h_final *= signal.windows.hamming(len(h_final))
            h_final = h_final.reshape((1,) * (y.ndim - 1) + (-1,))
            out = signal.oaconvolve(y, h_final, mode="same")
        else:
            raise InvalidAudioInputError(f"Unknown phase type: {tp}")

        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        out = (
            out[..., :orig_len]
            if out.shape[-1] > orig_len
            else np.pad(
                out,
                (*((0, 0),) * (out.ndim - 1), (0, orig_len - out.shape[-1])),
            )
        )
        return out

    def _compress_band(
        self, band: np.ndarray, cfg: MultibandBand, f_lo: float
    ) -> np.ndarray:
        sr = self.sr
        win = int(np.clip(sr * 1.5 / max(f_lo, 30.0), sr * 0.003, sr * 0.025))
        power = _peak_power(band, win)
        det_db: np.ndarray = 10.0 * np.log10(power + 1e-14)

        active = det_db > (det_db.max() - 80.0)
        if np.count_nonzero(active) < 16 or det_db.max() < -90.0:
            return band

        if self.multiband_params.relative_threshold:
            ref_db = 10.0 * np.log10(np.mean(power[active]) + 1e-14)
            thr = ref_db + cfg.base_threshold
        else:
            thr = cfg.base_threshold

        over = det_db - thr
        knee = max(cfg.knee_db, 1e-6)
        slope = 1.0 - 1.0 / max(cfg.ratio, 1.0)

        gr = np.zeros_like(over)
        hi = over > knee / 2.0
        kn = (over > -knee / 2.0) & ~hi
        gr[hi] = over[hi] * slope
        gr[kn] = slope * (over[kn] + knee / 2.0) ** 2 / (2.0 * knee)
        del over, hi, kn, power, active

        ac = np.exp(-1.0 / (sr * cfg.attack_ms / 1000.0 + 1e-9))
        rc = np.exp(-1.0 / (sr * cfg.release_ms / 1000.0 + 1e-9))
        gr = _decoupled_envelope(np.ascontiguousarray(gr), ac, rc)
        downward_gain = 10.0 ** (-gr / 20.0)
        del gr

        upward_gain = np.ones_like(det_db)
        if cfg.upward_boost_db > 0.0:
            noise_floor_db = cfg.upward_floor_db
            l_thr = cfg.upward_low_thr_db
            h_thr = cfg.upward_high_thr_db
            max_boost = cfg.upward_boost_db

            up_boost_db = np.zeros_like(det_db)

            in_zone = (det_db >= l_thr) & (det_db < h_thr)
            if np.any(in_zone):
                x = (det_db[in_zone] - l_thr) / max(h_thr - l_thr, 1e-3)
                up_boost_db[in_zone] = (
                    max_boost * 0.5 * (1.0 + np.cos(np.pi * x))
                )

            ramp_zone = (det_db > noise_floor_db) & (det_db < l_thr)
            if np.any(ramp_zone):
                x_r = (det_db[ramp_zone] - noise_floor_db) / max(
                    l_thr - noise_floor_db, 1e-3
                )
                up_boost_db[ramp_zone] = (
                    max_boost * 0.5 * (1.0 - np.cos(np.pi * x_r))
                )

            up_env_db = _decoupled_envelope(
                np.ascontiguousarray(up_boost_db), ac, rc
            )
            upward_gain = 10.0 ** (up_env_db / 20.0)
            del up_boost_db, up_env_db

        del det_db
        total_gain = downward_gain * upward_gain
        del downward_gain, upward_gain

        if self.multiband_params.auto_makeup:
            e_in = float(np.sum(band**2))
            shaped = band * total_gain
            np.square(shaped, out=shaped)
            e_out = float(np.sum(shaped))
            del shaped
            if e_out > 1e-20:
                total_gain = total_gain * min(np.sqrt(e_in / e_out), 1.41)
        result: np.ndarray = band * total_gain
        return result

    def _multiband_compress(
        self, y: np.ndarray, progress: MasteringProgress | None = None
    ) -> np.ndarray:
        progress = progress or MasteringProgress()
        was_1d = y.ndim == 1
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))

        lo = float(self.low_cut or 28.0)
        hi = float(self.high_cut or self.sr / 2.0 * 0.98)
        sorted_bands = sorted(self.bands, key=lambda b: b.fc)
        kept = [b for b in sorted_bands if lo * 1.05 < b.fc < hi * 0.95]

        if y2.shape[-1] < 512 or not kept:
            return y

        fcs = [b.fc for b in kept]
        cfgs = kept + [sorted_bands[-1]]

        out = np.zeros_like(y2)
        current = y2
        for i, cfg in enumerate(cfgs):
            progress.advance(i / len(cfgs))
            if i < len(fcs):
                wn = float(np.clip(fcs[i] / (self.sr / 2.0), 1e-4, 0.985))
                sos = signal.butter(2, wn, btype="low", output="sos")
                band = _zero_phase(sos, current)
                if current is y2:
                    current = current - band
                else:
                    current -= band
            else:
                band = current
            f_lo = fcs[i - 1] if i > 0 else lo
            out += self._compress_band(band, cfg, f_lo)

        return out[0] if was_1d else out

    def _upward_expand(
        self, y: np.ndarray, progress: MasteringProgress | None = None
    ) -> np.ndarray:
        progress = progress or MasteringProgress()
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
        if (
            self.expansion_db <= 0.0
            or self.expansion_bands < 1
            or y2.shape[-1] < EXPANSION_MIN_SAMPLES
        ):
            return y
        sr = self.sr
        nyq = sr / 2.0
        lo = float(np.clip(self.expansion_low_hz, 20.0, nyq * 0.9))
        hi = float(np.clip(self.expansion_high_hz, lo * 1.1, nyq * 0.95))
        edges = np.geomspace(lo, hi, self.expansion_bands + 1)
        max_boost = float(min(self.expansion_db, 10.0))
        ratio = float(np.clip(self.expansion_ratio, 0.0, 1.0))
        det_win = max(1, int(sr * 0.01))
        ref_win = max(det_win + 1, int(sr * self.expansion_window_ms / 1000.0))
        ac = float(np.exp(-1.0 / (sr * self.expansion_attack_ms / 1000.0)))
        rc = float(np.exp(-1.0 / (sr * self.expansion_release_ms / 1000.0)))

        out = np.array(y2, copy=True)
        for index, (f_lo, f_hi) in enumerate(pairwise(edges)):
            progress.advance(index / self.expansion_bands)
            sos = signal.butter(
                2, [f_lo / nyq, f_hi / nyq], btype="band", output="sos"
            )
            band = _zero_phase(sos, y2)
            power = _peak_power(band, det_win)
            det_db: np.ndarray = 10.0 * np.log10(power + 1e-14)
            if det_db.max() < -90.0:
                continue
            ref_db = 10.0 * np.log10(
                uniform_filter1d(power, size=ref_win, mode="nearest") + 1e-14
            )
            below_db = ref_db - det_db
            boost_db = np.clip(below_db * ratio, 0.0, max_boost)
            boost_db[det_db < -80.0] = 0.0
            boost_db = _decoupled_envelope(
                np.ascontiguousarray(boost_db), ac, rc
            )
            gain = 10.0 ** (boost_db / 20.0) - 1.0
            band *= gain[None, :]
            out += band
        return out[0] if np.ndim(y) == 1 else out

    def _mono_safe_width(
        self,
        mid: np.ndarray,
        side: np.ndarray,
        side_presence: np.ndarray,
        width: float,
    ) -> float:
        if self.max_side_ratio is None:
            return width
        mid_power = float(np.mean(mid**2))
        rest = side - side_presence
        high_power = float(np.mean(side_presence**2))
        low_power = float(np.mean(rest**2))
        shared = float(np.mean(rest * side_presence))
        if high_power <= WIDTH_POWER_FLOOR:
            return width
        room = self.max_side_ratio * mid_power - low_power
        reach = shared * shared + high_power * room
        if room <= 0.0 or reach <= 0.0:
            return self.min_stereo_width
        safe = (np.sqrt(reach) - shared) / high_power
        return float(np.clip(safe, self.min_stereo_width, width))

    def _stereo_widen(
        self, y: np.ndarray, width: float | None = None
    ) -> np.ndarray:
        automatic = width is None
        width = self.stereo_width if width is None else width
        mono_hz = self.bass_mono_hz
        if y.ndim < 2 or y.shape[0] != 2:
            return y
        if y.shape[-1] < SIDE_FILTER_MIN_SAMPLES:
            return y

        mid = (y[0] + y[1]) * 0.5
        side = (y[0] - y[1]) * 0.5

        if mono_hz:
            sos = signal.butter(
                2, mono_hz / (self.sr / 2.0), btype="high", output="sos"
            )
            side = signal.sosfiltfilt(sos, side)

        sos_w = signal.butter(
            2,
            min(self.width_from_hz / (self.sr / 2.0), 0.95),
            btype="high",
            output="sos",
        )
        side_presence = signal.sosfiltfilt(sos_w, side)
        if automatic:
            width = self._mono_safe_width(mid, side, side_presence, width)
        if abs(width - 1.0) >= 1e-3:
            side = side + (width - 1.0) * side_presence

        return np.stack([mid + side, mid - side])

    def _limiter_gain_db(
        self,
        peak: np.ndarray,
        limit_lin: float,
        lookahead_samp: int,
        sr: float,
        release_fast_ms: float,
        release_slow_ms: float,
        slow_weight: float,
    ) -> np.ndarray:
        req_db = 20.0 * np.log10(
            np.minimum(1.0, limit_lin / np.maximum(peak, 1e-12))
        )
        L = max(1, int(lookahead_samp))
        gmin = minimum_filter1d(
            req_db, size=L, origin=-(L // 2), mode="constant", cval=0.0
        )
        gs = uniform_filter1d(
            gmin, size=L, origin=(L - 1) // 2, mode="constant", cval=0.0
        )
        gs = np.minimum(gs, req_db)

        rc_fast = float(np.exp(-1.0 / (sr * release_fast_ms / 1000.0)))
        rc_slow = float(np.exp(-1.0 / (sr * release_slow_ms / 1000.0)))
        result: np.ndarray = _limiter_release(
            np.ascontiguousarray(gs), rc_fast, rc_slow, float(slow_weight)
        )
        return result

    def _limiter_prepare(
        self, y: np.ndarray, p: LimiterParams
    ) -> list[np.ndarray]:
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
        kernel = _build_oversampling_kernel(self.sr, p.os_factor, p.kaiser_beta)

        def up(a):
            return _raised_rate(a, p.os_factor, kernel)

        if not p.split_hz or y2.shape[-1] < 512:
            return [up(y2)]

        wn = float(np.clip(p.split_hz / (self.sr / 2.0), 1e-4, 0.45))
        sos = signal.butter(2, wn, btype="low", output="sos")
        lo = _zero_phase(sos, y2)
        low_band = up(lo)
        np.subtract(y2, lo, out=lo)
        return [low_band, up(lo)]

    def _limit_band_inplace(
        self,
        x: np.ndarray,
        ceiling_lin: float,
        lookahead_ms: float,
        release_fast_ms: float,
        release_slow_ms: float,
        slow_weight: float,
        os_factor: int,
    ) -> np.ndarray:
        n_ch, n_os = x.shape
        n = n_os // os_factor
        view = x[:, : n * os_factor].reshape(n_ch, n, os_factor)
        peak = np.maximum(view.max(axis=2), -view.min(axis=2)).max(axis=0)
        peak = peak.astype(np.float64)

        lookahead = max(1, int(round(lookahead_ms * self.sr / 1000.0)))
        gain_db = self._limiter_gain_db(
            peak,
            ceiling_lin,
            lookahead,
            self.sr,
            release_fast_ms,
            release_slow_ms,
            slow_weight,
        )
        view *= (10.0 ** (gain_db / 20.0)).astype(x.dtype)[None, :, None]
        return gain_db

    @staticmethod
    def _soft_clip_inplace(x: np.ndarray, knee: float, limit: float) -> None:
        span = float(limit) - float(knee)
        block = 1 << 20
        for s0 in range(0, x.shape[-1], block):
            xb = x[:, s0 : s0 + block]
            a = np.abs(xb)
            over = a > knee
            if np.any(over):
                xb[over] = np.sign(xb[over]) * (
                    knee + span * np.tanh((a[over] - knee) / span)
                )

    def _limit_oversampled(
        self,
        bands_os: list[np.ndarray],
        drive_db: float,
        ceil_db: float,
        p: LimiterParams,
    ) -> np.ndarray:
        os_factor = p.os_factor
        limit_lin = 10.0 ** ((ceil_db - p.margin_db) / 20.0)
        lim1 = limit_lin * 10.0 ** (p.clip_ceiling_db / 20.0)
        drive = 10.0 ** (drive_db / 20.0)

        if len(bands_os) == 2:
            ceil_lo = lim1 * p.band_ceiling_lo
            lo = bands_os[0] * drive
            self._limit_band_inplace(
                lo,
                ceil_lo * 10.0 ** (p.bass_clip_db / 20.0),
                p.lo_lookahead_ms,
                p.lo_release_fast_ms,
                p.lo_release_slow_ms,
                p.lo_slow_weight,
                os_factor,
            )
            self._soft_clip_inplace(lo, p.bass_clip_knee * ceil_lo, ceil_lo)
            x = lo
            for first in range(0, x.shape[-1], LIMITER_BLOCK):
                part = slice(first, first + LIMITER_BLOCK)
                x[:, part] += bands_os[1][:, part] * drive
        else:
            x = bands_os[0] * drive

        if p.transient_clip_db > 0.0:
            clip_at = lim1 * 10.0 ** (p.transient_clip_db / 20.0)
            _band_limited_clip_inplace(
                x,
                clip_at * 10.0 ** (-p.transient_knee_db / 20.0),
                clip_at,
                _build_oversampling_kernel(self.sr, os_factor, p.kaiser_beta),
            )

        self._limit_band_inplace(
            x,
            lim1,
            p.lookahead_ms,
            p.release_fast_ms,
            p.release_slow_ms,
            p.slow_weight,
            os_factor,
        )

        knee = float(p.clip_knee * limit_lin)
        span = float(limit_lin) - knee
        block = 1 << 20
        for s0 in range(0, x.shape[-1], block):
            xb = x[:, s0 : s0 + block]
            a = np.abs(xb)
            over = a > knee
            if np.any(over):
                xb[over] = np.sign(xb[over]) * (
                    knee + span * np.tanh((a[over] - knee) / span)
                )

        result = _lowered_rate(
            x,
            os_factor,
            _build_oversampling_kernel(self.sr, os_factor, p.kaiser_beta),
        )
        del x
        return result

    def _hold_true_peak(
        self, y: np.ndarray, ceil_db: float, p: LimiterParams
    ) -> np.ndarray:
        held = np.atleast_2d(np.asarray(y, dtype=np.float64))
        limit = 10.0 ** ((ceil_db - TRUE_PEAK_GUARD_DB) / 20.0)
        kernel = _build_oversampling_kernel(self.sr, p.os_factor, p.kaiser_beta)
        lookahead = max(1, int(round(p.lookahead_ms * self.sr / 1000.0)))
        for _ in range(TRUE_PEAK_PASSES):
            peaks = _strict_true_peaks(held, p.os_factor, kernel)
            if peaks.max(initial=0.0) <= limit * TRUE_PEAK_TOLERANCE:
                break
            gain_db = self._limiter_gain_db(
                peaks,
                limit,
                lookahead,
                self.sr,
                p.release_fast_ms,
                p.release_slow_ms,
                p.slow_weight,
            )
            held *= 10.0 ** (gain_db / 20.0)
        else:
            top = _strict_true_peaks(held, p.os_factor, kernel).max(initial=0.0)
            if top > limit * TRUE_PEAK_TOLERANCE:
                held *= limit / top
        return held[0] if np.ndim(y) == 1 else held

    def _apply_limiter(
        self,
        y: np.ndarray,
        drive_db: float,
        ceil_db: float,
        progress: MasteringProgress | None = None,
        **overrides,
    ) -> np.ndarray:
        progress = progress or MasteringProgress()
        p = (
            replace(self.limiter_defaults, **overrides)
            if overrides
            else self.limiter_defaults
        )
        was_1d = np.ndim(y) == 1
        orig_len = np.shape(y)[-1]
        x_os = self._limiter_prepare(y, p)
        progress.advance(LIMITER_PREPARE_SHARE)
        out = self._limit_oversampled(x_os, drive_db, ceil_db, p)
        out = self._hold_true_peak(out[..., :orig_len], ceil_db, p)
        return out[0] if was_1d else out

    def _limit_to_target(
        self,
        y: np.ndarray,
        target_lufs: float | None,
        p: LimiterParams | None = None,
        progress: MasteringProgress | None = None,
    ) -> np.ndarray:
        p = p or self.limiter_defaults
        progress = progress or MasteringProgress()
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
        orig_len = y2.shape[-1]
        x_os = self._limiter_prepare(y2, p)
        progress.advance(LIMITER_PREPARE_SHARE)

        current = self._measure_lufs(y2)
        if target_lufs is None or current is None:
            return self._hold_true_peak(
                self._limit_oversampled(x_os, 0.0, p.ceil_db, p)[
                    ..., :orig_len
                ],
                p.ceil_db,
                p,
            )

        norm = 10.0 ** ((target_lufs - current) / 20.0)
        for band_os in x_os:
            band_os *= norm
        drive = float(np.clip(self._limiter_drive, 0.0, p.max_drive_db))
        history: list[tuple[float, float]] = []
        best: np.ndarray | None = None
        best_err = np.inf

        for _it in range(max(1, p.max_iterations)):
            progress.advance(
                LIMITER_PREPARE_SHARE
                + (1.0 - LIMITER_PREPARE_SHARE)
                * _it
                / max(LIMITER_EXPECTED_PASSES, _it + 1),
                f"pass {_it + 1}",
            )
            out = self._hold_true_peak(
                self._limit_oversampled(x_os, drive, p.ceil_db, p)[
                    ..., :orig_len
                ],
                p.ceil_db,
                p,
            )
            measured = self._measure_lufs(out)
            if measured is None:
                best = out
                break
            err = target_lufs - measured

            if abs(err) < best_err:
                best_err, best = abs(err), out
                self._limiter_drive = drive

            if abs(err) <= p.loudness_tol_lu:
                break

            history.append((drive, measured))
            if (
                len(history) >= 2
                and abs(history[-1][0] - history[-2][0]) > 1e-3
            ):
                s = (history[-1][1] - history[-2][1]) / (
                    history[-1][0] - history[-2][0]
                )
                if s < p.min_efficiency_lu_per_db:
                    break
                s = float(np.clip(s, 0.25, 1.2))
            else:
                s = LIMITER_FIRST_SLOPE

            new_drive = float(np.clip(drive + err / s, 0.0, p.max_drive_db))
            if abs(new_drive - drive) < 0.02:
                break
            drive = new_drive

        if best is None:
            raise RuntimeError("Limiter produced no output")
        return best

    def _limit(
        self, work: np.ndarray, progress: MasteringProgress
    ) -> np.ndarray:
        lp = self.limiter_defaults
        if lp.drive_db is None:
            result: np.ndarray = self._timed(
                "limiter",
                self._limit_to_target,
                work,
                self._goal_lufs,
                lp,
                progress,
            )
            return result
        result = self._timed(
            "limiter",
            self._apply_limiter,
            work,
            lp.drive_db,
            lp.ceil_db,
            progress,
        )
        return result

    def _preview_limit(self, work: np.ndarray) -> np.ndarray:
        p = self.limiter_defaults
        drive = LIMITER_START_DRIVE_DB if p.drive_db is None else p.drive_db
        y2 = np.atleast_2d(np.asarray(work, dtype=np.float64))
        current = self._measure_lufs(y2)
        if p.drive_db is None and current is not None:
            y2 = y2 * 10.0 ** ((self._goal_lufs - current) / 20.0)
        x_os = self._limiter_prepare(y2, p)
        preview: np.ndarray = self._hold_true_peak(
            self._limit_oversampled(x_os, drive, p.ceil_db, p)[
                ..., : y2.shape[-1]
            ],
            p.ceil_db,
            p,
        )
        reached = self._measure_lufs(preview)
        if p.drive_db is None and reached is not None:
            self._limiter_drive = float(
                np.clip(
                    drive + (self._goal_lufs - reached) / LIMITER_FIRST_SLOPE,
                    0.0,
                    p.max_drive_db,
                )
            )
        return preview

    def _loudness_goal(self, source_lufs: float | None) -> float:
        if not self.keep_source_loudness or source_lufs is None:
            return float(self.target_lufs)
        louder = min(float(source_lufs), float(self.loudest_lufs))
        return float(max(self.target_lufs, louder))

    def _finish_loudness(
        self, work: np.ndarray, progress: MasteringProgress
    ) -> np.ndarray:
        self._limiter_drive = LIMITER_START_DRIVE_DB
        self._goal_lufs = self._goal_for_range(work)
        if self.final_match_db <= 0.0:
            return self._limit(work, progress)
        match = self._final_match_db(self._preview_limit(work))
        progress.advance(FIRST_LIMIT_SHARE, "matching the tone")
        if match is None:
            return self._limit(
                work, _ProgressPart(progress, FIRST_LIMIT_SHARE, 1.0)
            )
        _f_axis, correction_db = match
        matched = self._timed(
            "final_match", self._apply_curve, work, correction_db, "minimal"
        )
        before = self._measure_lufs(work)
        after = self._measure_lufs(matched)
        if before is not None and after is not None:
            matched *= 10.0 ** ((before - after) / 20.0)
        return self._limit(
            matched, _ProgressPart(progress, FIRST_LIMIT_SHARE, 1.0)
        )

    @staticmethod
    def _k_weighting_coeffs(sr: float):
        f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
        k = np.tan(np.pi * f0 / sr)
        vh = 10.0 ** (g / 20.0)
        vb = vh**0.4996667741545416
        a0 = 1.0 + k / q + k * k
        b1 = np.array(
            [
                (vh + vb * k / q + k * k) / a0,
                2.0 * (k * k - vh) / a0,
                (vh - vb * k / q + k * k) / a0,
            ]
        )
        a1 = np.array(
            [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
        )

        f0, q = 38.13547087602444, 0.5003270373238773
        k = np.tan(np.pi * f0 / sr)
        a0 = 1.0 + k / q + k * k
        b2 = np.array([1.0, -2.0, 1.0])
        a2 = np.array(
            [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
        )
        return b1, a1, b2, a2

    def _measure_lufs(self, y: np.ndarray) -> float | None:
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
        b1, a1, b2, a2 = self._k_weighting_coeffs(self.sr)
        y_filt = signal.lfilter(b1, a1, y2, axis=-1)
        y_filt = signal.lfilter(b2, a2, y_filt, axis=-1)
        y_sq = np.sum(y_filt**2, axis=0)

        n_samples = y_sq.shape[0]
        win_size = int(self.sr * 0.4)
        hop_size = max(1, int(self.sr * 0.1))

        if n_samples == 0:
            return None
        if n_samples < win_size:
            ms = np.array([np.mean(y_sq)])
        else:
            cs = np.concatenate([[0.0], np.cumsum(y_sq)])
            starts = np.arange(0, n_samples - win_size + 1, hop_size)
            ms = (cs[starts + win_size] - cs[starts]) / win_size

        abs_threshold = 10.0 ** ((-70.0 + 0.691) / 10.0)
        ms_gated = ms[ms > abs_threshold]
        if len(ms_gated) == 0:
            return None

        gamma_rel = 0.1 * np.mean(ms_gated)
        ms_final = ms_gated[ms_gated > gamma_rel]
        loudness_ms = np.mean(ms_final) if len(ms_final) else np.mean(ms_gated)
        return float(-0.691 + 10.0 * np.log10(max(loudness_ms, 1e-12)))

    def _loudness_contour(self, y: np.ndarray) -> np.ndarray:
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
        b1, a1, b2, a2 = self._k_weighting_coeffs(self.sr)
        power = np.zeros(y2.shape[-1])
        for channel in y2:
            weighted = signal.lfilter(b2, a2, signal.lfilter(b1, a1, channel))
            power += weighted * weighted
        win = max(1, int(self.sr * CONTOUR_WINDOW_S))
        hop = max(1, int(self.sr * CONTOUR_HOP_S))
        cs = np.concatenate([[0.0], np.cumsum(power)])
        centres = np.arange(0, len(power), hop)
        lo = np.clip(centres - win // 2, 0, len(power))
        hi = np.clip(centres + win // 2, 0, len(power))
        mean = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)
        contour: np.ndarray = -0.691 + 10.0 * np.log10(np.maximum(mean, 1e-12))
        return contour

    @staticmethod
    def _loudness_range(contour_db: np.ndarray) -> float | None:
        heard = contour_db[contour_db > CONTOUR_SILENCE_LUFS]
        if len(heard) < 2:
            return None
        level = 10.0 * np.log10(np.mean(10.0 ** (heard / 10.0)))
        heard = heard[heard > level - CONTOUR_GATE_LU]
        if len(heard) < 2:
            return None
        low, high = np.percentile(
            heard, (RANGE_LOW_PERCENTILE, RANGE_HIGH_PERCENTILE)
        )
        return float(high - low)

    def _limited_at_goal(self, work: np.ndarray) -> np.ndarray:
        p = replace(self.limiter_defaults, os_factor=1)
        y2 = np.atleast_2d(np.asarray(work, dtype=np.float64))
        current = self._measure_lufs(y2)
        if current is not None:
            y2 = y2 * 10.0 ** ((self._goal_lufs - current) / 20.0)
        bands = self._limiter_prepare(y2, p)
        drive = LIMITER_START_DRIVE_DB if p.drive_db is None else p.drive_db
        limited: np.ndarray = self._limit_oversampled(
            bands, drive, p.ceil_db, p
        )
        reached = self._measure_lufs(limited)
        if p.drive_db is None and reached is not None:
            drive = float(
                np.clip(
                    drive + (self._goal_lufs - reached) / LIMITER_FIRST_SLOPE,
                    0.0,
                    p.max_drive_db,
                )
            )
            limited = self._limit_oversampled(bands, drive, p.ceil_db, p)
        return limited

    def _goal_for_range(self, work: np.ndarray) -> float:
        goal = self._goal_lufs
        if self.keep_dynamics <= 0.0 or not self._source_range:
            return goal
        floor = KEEP_RANGE_SHARE * self.keep_dynamics * self._source_range
        lowest = goal - MAX_GOAL_DROP_LU
        for _ in range(RANGE_STEPS):
            reached = self._loudness_range(
                self._loudness_contour(self._limited_at_goal(work))
            )
            if reached is None or reached >= floor - RANGE_TOLERANCE_LU:
                break
            if self._goal_lufs <= lowest:
                break
            self._goal_lufs = max(lowest, self._goal_lufs - (floor - reached))
        self._limiter_drive = LIMITER_START_DRIVE_DB
        return self._goal_lufs

    def _keep_contour(
        self, y: np.ndarray, wanted_db: np.ndarray | None
    ) -> np.ndarray:
        if wanted_db is None or self.keep_dynamics <= 0.0:
            return y
        heard_db = self._loudness_contour(y)
        if heard_db.shape != wanted_db.shape:
            return y
        active = (wanted_db > CONTOUR_SILENCE_LUFS) & (
            heard_db > CONTOUR_SILENCE_LUFS
        )
        if np.count_nonzero(active) < 2:
            return y
        active &= wanted_db > wanted_db[active].max() - CONTOUR_GATE_LU
        if np.count_nonzero(active) < 2:
            return y

        def level(db):
            return 10.0 * np.log10(np.mean(10.0 ** (db[active] / 10.0)))

        quieter = np.minimum(wanted_db - level(wanted_db), 0.0)
        ride = (wanted_db - level(wanted_db)) - (heard_db - level(heard_db))
        ride = ride + (self.contrast - 1.0) * quieter
        ride = np.where(active, ride, 0.0)
        ride = self.keep_dynamics * np.clip(ride, -MAX_RIDE_DB, MAX_RIDE_DB)
        ride = gaussian_filter1d(
            ride, CONTOUR_SMOOTH_S / CONTOUR_HOP_S, mode="nearest"
        )
        if np.max(np.abs(ride)) < FINAL_MATCH_MIN_DB:
            return y
        hop = max(1, int(self.sr * CONTOUR_HOP_S))
        at = np.arange(len(ride)) * hop
        gain = 10.0 ** (np.interp(np.arange(y.shape[-1]), at, ride) / 20.0)
        before = self._measure_lufs(y)
        kept = y * gain
        after = self._measure_lufs(kept)
        if before is not None and after is not None:
            kept *= 10.0 ** ((before - after) / 20.0)
        result: np.ndarray = kept
        return result

    def _balance_channels(self, y: np.ndarray) -> np.ndarray:
        if not self.balance_channels or y.ndim < 2 or y.shape[0] != 2:
            return y
        left = self._measure_lufs(y[:1])
        right = self._measure_lufs(y[1:])
        if left is None or right is None:
            return y
        diff = float(
            np.clip(left - right, -self.max_balance_db, self.max_balance_db)
        )
        gains = 10.0 ** (np.array([-diff, diff]) / 40.0)
        balanced: np.ndarray = y * gains[:, None]
        return balanced

    def _apply_lufs(self, y: np.ndarray, target_lufs: float) -> np.ndarray:
        current = self._measure_lufs(y)
        if current is None:
            return y
        gain_lin = 10.0 ** ((target_lufs - current) / 20.0)
        result: np.ndarray = y * gain_lin
        return result

    @staticmethod
    def _validate_input(y, sr) -> None:
        if y is None:
            raise InvalidAudioInputError(EMPTY_AUDIO_MESSAGE)
        if sr is not None:
            try:
                validate_sample_rate(sr)
            except ValueError as exc:
                raise InvalidAudioInputError(
                    str(exc), recovery_hint=SAMPLE_RATE_HINT
                ) from exc
        if not isinstance(y, np.ndarray) or y.ndim == 0:
            raise InvalidAudioInputError(
                "Audio must be a 1D or 2D numpy array.",
                recovery_hint=AUDIO_SHAPE_HINT,
            )
        if y.size == 0:
            return
        if y.ndim > 2:
            raise InvalidAudioInputError(
                f"Audio must be 1D or 2D, got {y.ndim} dimensions.",
                recovery_hint=AUDIO_SHAPE_HINT,
            )
        if not (
            np.issubdtype(y.dtype, np.floating)
            or np.issubdtype(y.dtype, np.integer)
        ):
            raise InvalidAudioInputError(
                f"Audio must be numeric, got dtype {y.dtype}.",
                recovery_hint=AUDIO_DTYPE_HINT,
            )
        if np.issubdtype(y.dtype, np.floating) and not np.all(np.isfinite(y)):
            raise InvalidAudioInputError(
                "Audio contains NaN or infinite values.",
                recovery_hint=AUDIO_FINITE_HINT,
            )

    def _grooves(self) -> bool:
        g = self.groove
        return max(g.pump_db, g.kick_db, g.bass_duck_db) > 0.0

    def _enabled_stages(self) -> tuple[str, ...]:
        skipped = set()
        if self.bass_enhance_mix <= 0.0:
            skipped.add(STAGE_BASS)
        if self.exciter_mix <= 0.0:
            skipped.update((STAGE_HARMONICS, STAGE_TREBLE_FILL))
        if self.heal_strength <= 0.0:
            skipped.add(STAGE_HEAL)
        if self.expansion_db <= 0.0:
            skipped.add(STAGE_DETAILS)
        if not self._grooves():
            skipped.add(STAGE_GROOVE)
        if self.multiband_params.intensity <= 0.0:
            skipped.add(STAGE_DYNAMICS)
        return tuple(
            stage for stage in MASTERING_STAGE_SHARES if stage not in skipped
        )

    def process(
        self,
        y: np.ndarray,
        sr: int | None = None,
        progress_callback: ProgressCallback | None = None,
        stop_callback: StopCallback | None = None,
    ) -> tuple[np.ndarray, int]:
        self._validate_input(y, sr)
        if sr is not None:
            self.sr = validate_sample_rate(sr)
        if is_empty_audio(y):
            return np.array(y, copy=True), self.sr

        if np.issubdtype(y.dtype, np.integer):
            y = y.astype(np.float64) / (float(np.iinfo(y.dtype).max) + 1.0)

        if y.ndim == 2 and y.shape[0] > y.shape[1]:
            y = y.T

        orig_len = y.shape[-1]
        orig_sr = self.sr
        _require_free_memory(orig_len, orig_sr, self.resampling_target)
        progress = MasteringProgress(
            progress_callback, stop_callback, self._enabled_stages()
        )
        progress.begin(STAGE_PREPARE)

        y_resamp = y
        if self.sr != self.resampling_target:
            y_resamp = resample(y_resamp, self.sr, self.resampling_target)
            self.sr = self.resampling_target

        expected_len = int(round(orig_len * self.sr / orig_sr))
        work = stereo(y_resamp)
        del y_resamp

        work = freq_cut(work, self.sr, low_cut=self.low_cut, high_cut=None)

        work = self._balance_channels(work)
        self._goal_lufs = self._loudness_goal(self._measure_lufs(work))
        work = self._apply_lufs(work, self.work_lufs)
        contour = (
            self._loudness_contour(work) if self.keep_dynamics > 0.0 else None
        )
        self._source_range = (
            None if contour is None else self._loudness_range(contour)
        )

        if self.heal_strength > 0.0:
            progress.begin(STAGE_HEAL)
            findings: dict = {}
            work = self._timed(
                "healing",
                heal,
                work,
                self.sr,
                self.heal_strength,
                progress.advance,
                findings,
            )
            logger.info("Healing found %s", findings)

        progress.begin(STAGE_TONE)
        work = self._timed("eq", self._phase, work, self.phase_type)

        if self.multiband_params.intensity > 0.0:
            progress.begin(STAGE_DYNAMICS)
            work = self._timed(
                "multiband", self._multiband_compress, work, progress
            )

        if self.bass_enhance_mix > 0.0:
            progress.begin(STAGE_BASS)
            work = self._timed(
                "bass_enhancer",
                apply_bass_enhancer,
                work,
                self.sr,
                mix=self.bass_enhance_mix,
            )

        if self.exciter_mix > 0.0:
            work = self._timed(
                "exciter",
                apply_exciter,
                work,
                self.sr,
                low_hz=EXCITER_LOW_HZ,
                high_hz=self.high_cut or EXCITER_HIGH_HZ,
                mix=self.exciter_mix,
                progress=progress,
            )

        if self.expansion_db > 0.0:
            progress.begin(STAGE_DETAILS)
            work = self._timed("expansion", self._upward_expand, work, progress)

        if self._grooves():
            progress.begin(STAGE_GROOVE)
            work = self._timed(
                "groove", apply_groove, stereo(work), self.sr, self.groove
            )

        progress.begin(STAGE_WIDTH)
        work = self._timed("stereo_widen", self._stereo_widen, stereo(work))

        work = self._balance_channels(work)
        work = freq_cut(
            work, self.sr, low_cut=self.low_cut, high_cut=self.high_cut
        )
        work = self._timed("dynamics", self._keep_contour, work, contour)
        del contour

        pre_lufs = self._measure_lufs(work)
        rise_cap = self.work_lufs + self.pre_limiter_rise_lu
        if pre_lufs is not None and pre_lufs > rise_cap:
            logger.info(
                "Pre-limiter loudness %.2f LUFS exceeds %.2f LUFS; renormalizing",
                pre_lufs,
                rise_cap,
            )
            work = work * 10.0 ** ((rise_cap - pre_lufs) / 20.0)

        progress.begin(STAGE_LOUDNESS)
        y_lim = self._finish_loudness(work, progress)
        del work

        if y_lim.shape[-1] != expected_len:
            if y_lim.shape[-1] > expected_len:
                y_lim = y_lim[..., :expected_len]
            else:
                y_lim = np.pad(
                    y_lim,
                    (
                        *((0, 0),) * (y_lim.ndim - 1),
                        (0, expected_len - y_lim.shape[-1]),
                    ),
                )

        progress.finish()
        return y_lim, self.sr


def validation_report(master: SmartMastering, y: np.ndarray, sr: int):
    validate_sample_rate(sr)
    y = np.asarray(y, dtype=np.float64)
    input_mono = np.mean(y, axis=0) if y.ndim > 1 else y
    f_axis, psd_in = signal.welch(
        input_mono,
        fs=sr,
        nperseg=master.nperseg,
        noverlap=master.nperseg // 2,
        window="hann",
        scaling="density",
        average="median",
    )
    y_out, _ = master.process(y, sr=sr)
    output_mono = np.mean(y_out, axis=0) if y_out.ndim > 1 else y_out
    _, psd_out = signal.welch(
        output_mono,
        fs=sr,
        nperseg=master.nperseg,
        noverlap=master.nperseg // 2,
        window="hann",
        scaling="density",
        average="median",
    )
    in_db = 10.0 * np.log10(np.maximum(psd_in, 1e-24))
    out_db = 10.0 * np.log10(np.maximum(psd_out, 1e-24))
    return f_axis, in_db, out_db


def benchmark(
    master: SmartMastering, duration_sec: float = 5.0, sr: int = 44100
) -> dict:
    import numpy as _np

    master.enable_profiling(True)
    n_samples = int(duration_sec * sr)
    test_audio = _np.random.randn(2, n_samples).astype(_np.float64)
    _ = master.process(test_audio, sr=sr)
    return master.get_profile()
