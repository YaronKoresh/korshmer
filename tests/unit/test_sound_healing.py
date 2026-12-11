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


def test_a_deep_scoop_in_the_spectrum_is_mostly_filled():
    pink = _pink()
    scooped = pink - 0.9 * _band(pink, 400, 800)
    healed = sound_healing.fill_dips(np.stack([scooped, scooped]), RATE)
    assert _scoop_db(scooped) - _scoop_db(pink) > 15.0
    assert _scoop_db(healed[0]) - _scoop_db(pink) < 9.0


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


def _vocal_with_gaps(seconds=6):
    time = _time(seconds)
    phrases = uniform_filter1d(((time % 1.5) < 1.0).astype(float), 441)
    pitch = 220 * (1 + 0.01 * np.sin(2 * np.pi * 5 * time))
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    voice = 0.2 * phrases * sum(np.sin(k * phase) / k for k in range(1, 12))
    pad = 0.03 * sum(np.sin(2 * np.pi * f * time) for f in (110, 165))
    return voice + pad, phrases < 0.01


def _with_warble(audio):
    rng = np.random.default_rng(7)
    _f, _t, spectrum = stft(audio, RATE, nperseg=FRAME, noverlap=OVERLAP)
    islands = rng.random(spectrum.shape) < 0.003
    islands[:6] = False
    level = np.abs(spectrum).max() * 0.03
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, spectrum.shape))
    _t, back = istft(
        spectrum + islands * level * phases,
        RATE,
        nperseg=FRAME,
        noverlap=OVERLAP,
    )
    return back[: len(audio)]


def _drums(seconds=4):
    time = _time(seconds)
    noise = np.random.default_rng(2).normal(0, 1, len(time))
    hats = np.exp(-(time % 0.125) * 80) * ((time % 0.125) < 0.05)
    hats = 0.08 * _band(noise, 6000, 16000) * hats
    beat = time % 0.5
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-beat * 30)) * beat)
    kick *= 0.4 * np.exp(-beat * 15) * (beat < 0.2)
    return hats + kick + _tone(time) * 0.5


def test_clicks_are_patched_over():
    clean = _tone(_time()) + _pad(_time())
    clicky = clean.copy()
    spots = np.random.default_rng(3).integers(RATE, 3 * RATE, 20)
    for spot in spots:
        clicky[spot : spot + 3] += 0.4
    fixed, found = sound_healing.remove_clicks(clicky, RATE)
    around = np.concatenate([np.arange(s - 20, s + 25) for s in spots])
    assert found >= 15
    assert _db((fixed - clean)[around]) < _db((clicky - clean)[around]) - 12.0


def test_drum_hits_are_not_mistaken_for_clicks():
    drums = _drums()
    fixed, found = sound_healing.remove_clicks(drums, RATE)
    assert found == 0
    assert np.array_equal(fixed, drums)


def test_separation_warble_is_quieted_in_vocal_gaps():
    clean, gaps = _vocal_with_gaps()
    warbly = _with_warble(clean)
    fixed = sound_healing.suppress_warble(warbly, RATE)
    left = fixed - clean
    assert _db(left[gaps]) < _db((warbly - clean)[gaps]) - 6.0
    assert _db(sound_healing.suppress_warble(clean, RATE) - clean) < (
        _db(clean) - 30.0
    )


def test_warble_damage_is_told_apart_from_clean_singing():
    clean, _gaps = _vocal_with_gaps()
    warbly = _with_warble(clean)
    chunks = sound_healing._sampled_chunks
    assert not sound_healing.warble_damaged(chunks(clean), RATE)
    assert sound_healing.warble_damaged(chunks(warbly), RATE)


def test_steady_hiss_is_reduced_and_clean_music_is_left_alone():
    clean, _gaps = _vocal_with_gaps(8)
    hiss = 0.003 * np.random.default_rng(5).normal(0, 1, len(clean))
    fixed = sound_healing.reduce_noise(clean + hiss, RATE)
    assert _db(_band(fixed, 8000, 16000)) < _db(_band(hiss, 8000, 16000)) - 6.0
    voice = _band(clean, 200, 1000)
    assert _db(_band(fixed, 200, 1000)) == pytest.approx(_db(voice), abs=0.5)
    assert np.array_equal(sound_healing.reduce_noise(clean, RATE), clean)


def test_harsh_bursts_are_softened_and_steady_brightness_is_kept():
    time = _time(8)
    clean = _drums(8)
    burst = _band(np.random.default_rng(9).normal(0, 1, len(time)), 3000, 7000)
    gate = uniform_filter1d(
        (((time % 4) > 1.2) & ((time % 4) < 1.5)) * 1.0, 441
    )
    harsh = clean + 0.15 * burst * gate
    fixed = sound_healing.tame_harshness(harsh, RATE)
    loud = gate > 0.5
    before = _db(_band(harsh, 3000, 7000)[loud])
    assert _db(_band(fixed, 3000, 7000)[loud]) < before - 3.0
    untouched = sound_healing.tame_harshness(clean, RATE)
    assert _db(untouched - clean) < _db(clean) - 60.0


def test_a_short_phasey_burst_is_pulled_back_toward_the_middle():
    time = _time(10)
    mid = 0.1 * _pink()
    noise = np.random.default_rng(4).normal(0, 1, len(time))
    burst = (time > 4) & (time < 5.5)
    side = 0.25 * _band(noise, 600, 2400) * burst + 0.15 * _band(mid, 600, 2400)
    stereo = np.stack([mid + side, mid - side])
    repaired = sound_healing.repair_phasey_bands(stereo, RATE)

    def side_to_mid(x, part):
        band_side = _band((x[0] - x[1]) / 2, 600, 2400)[part]
        band_mid = _band((x[0] + x[1]) / 2, 600, 2400)[part]
        return np.sqrt(np.mean(band_side**2) / np.mean(band_mid**2))

    calm = (time < 3.5) | (time > 6)
    assert side_to_mid(repaired, burst) < side_to_mid(stereo, burst) / 1.8
    assert side_to_mid(repaired, calm) == pytest.approx(
        side_to_mid(stereo, calm), rel=0.05
    )


def test_healing_reports_what_it_found():
    clean = _tone(_time()) + _pad(_time())
    clicky = clean.copy()
    clicky[RATE : RATE + 3] += 0.4
    findings = {}
    sound_healing.heal(np.stack([clicky, clicky]), RATE, findings=findings)
    assert findings == {"clicks": 2, "warble": False, "noise": False}
