import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, istft, lfilter, sosfiltfilt, stft, welch

from korshmer.audio_processing import sound_healing

RATE = 44100
FRAME = 2048
OVERLAP = 1536


def _time(seconds=4):
    return np.arange(int(seconds * RATE)) / RATE


def _tone(time):
    return 0.2 * sum(
        np.sin(2 * np.pi * 220 * k * time) / k for k in range(1, 8)
    )


def _pad(time):
    return 0.05 * sum(np.sin(2 * np.pi * f * time) for f in (330, 495, 990))


def _db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)


def _flickering(audio, columns):
    _f, _t, spectrum = stft(audio, RATE, nperseg=FRAME, noverlap=OVERLAP)
    for column in columns:
        spectrum[28:34, column : column + 2] *= 0.03
    _t, back = istft(spectrum, RATE, nperseg=FRAME, noverlap=OVERLAP)
    return back[: len(audio)]


def _partial_db(audio):
    _f, _t, spectrum = stft(audio, RATE, nperseg=FRAME, noverlap=OVERLAP)
    return 20 * np.log10(np.abs(spectrum[30:32]).max(axis=0) + 1e-12)


def _pink(seconds=10):
    white = np.random.default_rng(0).normal(0, 1, int(seconds * RATE))
    return lfilter(
        [0.049922035, -0.095993537, 0.050612699, -0.004408786],
        [1, -2.494956002, 2.017265875, -0.522189400],
        white,
    )


def _band(audio, low, high):
    sos = butter(2, [low, high], btype="band", fs=RATE, output="sos")
    return sosfiltfilt(sos, audio)


def _scoop_db(audio):
    freqs, power = welch(audio, RATE, nperseg=8192)

    def level(low, high):
        return 10 * np.log10(power[(freqs >= low) & (freqs < high)].mean())

    return (level(200, 300) + level(1100, 1500)) / 2 - level(500, 650)


def test_a_partial_that_flickers_out_is_filled_back_in():
    time = _time()
    clean = _tone(time) + _pad(time)
    columns = list(range(10, 330, 20))
    holey = _flickering(clean, columns)
    healed = sound_healing.fill_holes(holey)
    clean_db, holey_db, healed_db = (
        _partial_db(clean),
        _partial_db(holey),
        _partial_db(healed),
    )
    before = np.mean([clean_db[c + 1] - holey_db[c + 1] for c in columns])
    after = np.mean([clean_db[c + 1] - healed_db[c + 1] for c in columns])
    assert after < before - 2.0


def test_a_clean_tone_is_left_as_it_was():
    tone = _tone(_time())
    healed = sound_healing.fill_holes(tone)
    assert _db(healed - tone) < _db(tone) - 50.0


def test_the_gaps_between_short_notes_stay_silent():
    time = _time()
    gate = uniform_filter1d((np.mod(time, 0.125) < 0.08).astype(float), 44)
    notes = _tone(time) * gate
    pad = _pad(time)
    healed = sound_healing.fill_holes(notes + pad) - pad
    gaps = (np.mod(time, 0.125) > 0.09) & (np.mod(time, 0.125) < 0.115)
    gaps &= (time > 0.5) & (time < 3.5)
    assert _db(healed[gaps]) < _db(notes) - 35.0


def test_a_tremolo_keeps_its_depth():
    time = _time()
    tremolo = _tone(time) * (1 - 0.25 * (1 + np.sin(2 * np.pi * 5 * time)))
    healed = sound_healing.fill_holes(tremolo)

    def depth(x):
        power = np.convolve(x**2, np.ones(441) / 441, "same")[RATE:-RATE]
        level = 10 * np.log10(power + 1e-12)
        return level.max() - level.min()

    assert depth(healed) == pytest.approx(depth(tremolo), abs=0.3)


def test_a_hollow_scoop_in_the_spectrum_is_filled():
    pink = _pink()
    scooped = pink - 0.5 * _band(pink, 400, 800)
    healed = sound_healing.fill_dips(np.stack([scooped, scooped]), RATE)
    assert _scoop_db(healed[0]) < _scoop_db(scooped) - 2.0
    untouched = sound_healing.fill_dips(np.stack([pink, pink]), RATE)
    assert _scoop_db(untouched[0]) == pytest.approx(_scoop_db(pink), abs=0.3)


def test_a_phasey_band_is_pulled_back_toward_the_middle():
    noise = np.random.default_rng(1).normal(0, 1, 10 * RATE)
    mid = 0.1 * _pink()
    side = 0.3 * _band(noise, 600, 2400)
    stereo = np.stack([mid + side, mid - side])
    repaired = sound_healing.repair_phasey_bands(stereo, RATE)

    def side_to_mid(x):
        band_side = _band((x[0] - x[1]) / 2, 600, 1200)
        band_mid = _band((x[0] + x[1]) / 2, 600, 1200)
        return np.sqrt(np.mean(band_side**2) / np.mean(band_mid**2))

    assert side_to_mid(repaired) < side_to_mid(stereo) / 3


def test_healing_does_nothing_when_turned_off_or_too_short():
    audio = np.stack([_tone(_time(1))] * 2)
    assert np.array_equal(sound_healing.heal(audio, RATE, 0.0), audio)
    short = audio[:, :100]
    assert np.array_equal(sound_healing.heal(short, RATE), short)
