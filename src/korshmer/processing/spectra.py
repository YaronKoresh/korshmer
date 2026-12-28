import logging
import shutil
import sys
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

GPU = "cuda"
FFT_LENGTH = 2048
HOP_LENGTH = 512
HPSS_KERNEL = 31
BLOCK_VALUES = 1 << 26


@lru_cache(maxsize=1)
def gpu():
    if "torch" not in sys.modules and shutil.which("nvidia-smi") is None:
        return None
    from korshmer.processing.device import get_device_manager

    found = get_device_manager().select_device()
    return found if found == GPU else None


def _on_gpu(values, dims, work, instead):
    device = gpu() if np.ndim(values) == dims else None
    if device is None:
        return instead()
    try:
        return work(device)
    except RuntimeError as exc:
        logger.warning(f"The GPU step failed ({exc}); using the cpu")
        return instead()


def _magnitude_blocks(audio, n_fft, hop_length, device):
    import torch

    sound = torch.from_numpy(np.array(audio, dtype=np.float32)).to(device)
    sound = torch.nn.functional.pad(sound, (n_fft // 2, n_fft // 2))
    window = torch.hann_window(n_fft, device=device)
    frames = 1 + (len(sound) - n_fft) // hop_length
    block = max(1, BLOCK_VALUES // n_fft)
    for first in range(0, frames, block):
        last = min(frames, first + block)
        piece = sound[first * hop_length : (last - 1) * hop_length + n_fft]
        yield torch.stft(
            piece,
            n_fft,
            hop_length,
            window=window,
            center=False,
            return_complex=True,
        ).abs()


def _mel_power(audio, sr, n_fft, hop_length, device, mel):
    import librosa
    import torch

    basis = librosa.filters.mel(sr=sr, n_fft=n_fft, **mel)
    basis = torch.from_numpy(np.asarray(basis, dtype=np.float32)).to(device)
    return torch.cat(
        [
            basis @ block**2
            for block in _magnitude_blocks(audio, n_fft, hop_length, device)
        ],
        dim=1,
    )


def magnitudes(audio, n_fft=FFT_LENGTH, hop_length=HOP_LENGTH):
    def on_cpu():
        import librosa

        return np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))

    def on_gpu(device):
        return np.concatenate(
            [
                block.cpu().numpy()
                for block in _magnitude_blocks(audio, n_fft, hop_length, device)
            ],
            axis=1,
        )

    return _on_gpu(audio, 1, on_gpu, on_cpu)


def onset_strength(
    y, sr, hop_length=HOP_LENGTH, n_fft=FFT_LENGTH, fmax=None, n_mels=128, **how
):
    import librosa

    mel = {"fmax": sr / 2 if fmax is None else fmax, "n_mels": n_mels}

    def on_cpu():
        return librosa.onset.onset_strength(
            y=y, sr=sr, hop_length=hop_length, n_fft=n_fft, **mel, **how
        )

    def on_gpu(device):
        power = _mel_power(y, sr, n_fft, hop_length, device, mel)
        return librosa.onset.onset_strength(
            S=librosa.power_to_db(power.cpu().numpy()),
            sr=sr,
            hop_length=hop_length,
            n_fft=n_fft,
            **how,
        )

    return _on_gpu(y, 1, on_gpu, on_cpu)


def _medians(values, size, dim, mode):
    import torch

    reach = size // 2
    order = np.pad(np.arange(values.shape[dim]), (reach, reach), mode=mode)
    padded = values.index_select(dim, torch.from_numpy(order).to(values.device))
    other = 1 - dim
    step = max(1, BLOCK_VALUES // (size * values.shape[dim]))
    return torch.cat(
        [
            block.unfold(dim, size, 1).median(dim=-1).values
            for block in padded.split(step, dim=other)
        ],
        dim=other,
    )


def _row_medians(values, kernel, mode):
    from scipy.ndimage import median_filter

    return np.stack(
        [median_filter(row, size=kernel, mode=mode) for row in values]
    )


def held_and_hits(magnitude, kernel=HPSS_KERNEL, mode="symmetric"):
    def on_cpu():
        named = {"symmetric": "reflect", "edge": "nearest"}[mode]
        turned = np.ascontiguousarray(magnitude.T)
        held = _row_medians(magnitude, kernel, named)
        return held, _row_medians(turned, kernel, named).T

    def on_gpu(device):
        import torch

        values = torch.from_numpy(np.array(magnitude, dtype=np.float32))
        values = values.to(device)
        return tuple(
            _medians(values, kernel, dim, mode).cpu().numpy() for dim in (1, 0)
        )

    return _on_gpu(magnitude, 2, on_gpu, on_cpu)


def hpss(spectrum, margin=1.0):
    from librosa.util import softmask

    magnitude = np.abs(spectrum)
    held, hits = held_and_hits(magnitude)
    even = margin == 1
    return (
        spectrum * softmask(held, hits * margin, power=2, split_zeros=even),
        spectrum * softmask(hits, held * margin, power=2, split_zeros=even),
    )


def harmonic(audio, margin=1.0):
    return _one_side(audio, margin, 0)


def percussive(audio, margin=1.0):
    return _one_side(audio, margin, 1)


def _one_side(audio, margin, side):
    import librosa

    part = hpss(librosa.stft(audio), margin)[side]
    return librosa.istft(part, dtype=audio.dtype, length=len(audio))
