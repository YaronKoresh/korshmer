import librosa
import numpy as np
import pytest

from korshmer.processing import spectra

RATE = 22050


@pytest.fixture
def song():
    rng = np.random.default_rng(5)
    t = np.arange(12 * RATE) / RATE
    sound = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.002 * rng.normal(size=t.size)
    for beat in np.arange(0, 12, 0.5):
        at = int(beat * RATE)
        size = min(1500, t.size - at)
        sound[at : at + size] += rng.normal(size=size) * np.geomspace(
            0.4, 0.001, size
        )
    return sound.astype(np.float32)


@pytest.fixture(params=["processor", "torch"])
def device(request, monkeypatch):
    if request.param == "torch":
        pytest.importorskip("torch")
        monkeypatch.setattr(spectra, "BLOCK_VALUES", 1 << 18)
        monkeypatch.setattr(spectra, "gpu", lambda: "cpu")
    else:
        monkeypatch.setattr(spectra, "gpu", lambda: None)
    return request.param


@pytest.mark.parametrize(
    "how",
    [
        {},
        {"aggregate": np.median},
        {"hop_length": 64, "n_fft": 1024, "lag": 4, "fmax": 8000},
        {"hop_length": 128, "n_mels": 64},
    ],
)
def test_the_hits_of_a_song_are_the_same(song, device, how):
    found = spectra.onset_strength(y=song, sr=RATE, **how)

    expected = librosa.onset.onset_strength(y=song, sr=RATE, **how)
    assert found.shape == expected.shape
    assert np.allclose(found, expected, atol=2e-3)


def test_the_spectrum_is_the_same(song, device):
    found = spectra.magnitudes(song, 1024, 256)

    expected = np.abs(librosa.stft(song, n_fft=1024, hop_length=256))
    assert np.allclose(found, expected, atol=1e-3)


@pytest.mark.parametrize("margin", [1.0, 2.0])
def test_held_notes_and_hits_are_told_apart_the_same_way(song, device, margin):
    spectrum = librosa.stft(song)

    found = spectra.hpss(spectrum, margin)

    expected = librosa.decompose.hpss(spectrum, margin=margin)
    for mine, theirs in zip(found, expected, strict=True):
        assert np.allclose(mine, theirs, atol=1e-3)
    held = librosa.effects.harmonic(song, margin=margin)
    hits = librosa.effects.percussive(song, margin=margin)
    assert np.allclose(spectra.harmonic(song, margin), held, atol=1e-5)
    assert np.allclose(spectra.percussive(song, margin), hits, atol=1e-5)


def test_a_smaller_filter_with_held_edges_is_the_same(song, device):
    from scipy.ndimage import median_filter

    band = np.abs(librosa.stft(song))[10:400]

    found = spectra.held_and_hits(band, 17, "edge")

    for mine, size in zip(found, ((1, 17), (17, 1)), strict=True):
        assert np.array_equal(
            mine, median_filter(band, size=size, mode="nearest")
        )


def test_a_gpu_that_runs_out_of_memory_does_not_stop_the_work(
    song, monkeypatch
):
    def full(*_args):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(spectra, "gpu", lambda: "cuda")
    monkeypatch.setattr(spectra, "_magnitude_blocks", full)

    found = spectra.magnitudes(song)

    assert np.array_equal(found, np.abs(librosa.stft(song)))


def test_a_computer_without_a_gpu_does_not_load_the_gpu_library(monkeypatch):
    spectra.gpu.cache_clear()
    monkeypatch.setattr(spectra.shutil, "which", lambda _name: None)
    monkeypatch.delitem(spectra.sys.modules, "torch", raising=False)

    assert spectra.gpu() is None
    assert "torch" not in spectra.sys.modules
    spectra.gpu.cache_clear()
