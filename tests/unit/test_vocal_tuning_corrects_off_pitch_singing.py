import sys

import librosa
import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from PySide6.QtWidgets import QApplication

from korshmer.audio_processing import clip_polish, vocal_tuning
from korshmer.ui.widgets.arranger.timeline import (
    CLIP_TUNE_LABEL,
    ArrangerTimeline,
)

RATE = 44100


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication(sys.argv)


def _voice(midi, seconds, vibrato=0.3, level=0.2):
    time = np.arange(int(seconds * RATE)) / RATE
    hz = librosa.midi_to_hz(midi) * 2 ** (
        vibrato / 12 * np.sin(2 * np.pi * 5.5 * time)
    )
    phase = 2 * np.pi * np.cumsum(hz) / RATE
    return level * sum(np.sin(k * phase) / k for k in range(1, 8))


def _sung_midi(audio, resolution=0.05):
    f0, _, _ = librosa.pyin(
        audio[int(0.4 * RATE) : -int(0.4 * RATE)],
        fmin=100,
        fmax=1000,
        sr=RATE,
        resolution=resolution,
    )
    return float(np.nanmedian(librosa.hz_to_midi(f0)))


def test_an_off_pitch_voice_is_moved_to_the_nearest_note():
    take = _voice(69.35, 3.0)

    tuned, reading = vocal_tuning.tune_vocal(take, RATE)

    assert tuned.shape == take.shape
    assert _sung_midi(tuned) == pytest.approx(69.0, abs=0.05)
    assert reading.changed
    assert reading.average_cents == pytest.approx(35, abs=10)


def test_a_flat_voice_and_a_sharp_voice_both_land_on_their_notes():
    gap = np.zeros(RATE // 2)
    take = np.concatenate([_voice(63.7, 2.5), gap, _voice(67.25, 2.5)])

    tuned, _reading = vocal_tuning.tune_vocal(take, RATE)

    first = tuned[: int(2.5 * RATE)]
    second = tuned[int(3.0 * RATE) :]
    assert _sung_midi(first) == pytest.approx(64.0, abs=0.05)
    assert _sung_midi(second) == pytest.approx(67.0, abs=0.05)


def test_a_voice_in_tune_is_kept_as_it_was():
    take = _voice(69.0, 3.0, vibrato=0.0)

    tuned, reading = vocal_tuning.tune_vocal(take, RATE)

    assert not reading.changed
    np.testing.assert_array_equal(tuned, take)
    assert "already in tune" in vocal_tuning.summary(reading)


def test_tuning_keeps_the_level_and_both_channels_of_the_voice():
    take = _voice(69.35, 3.0)
    stereo = np.stack([take, 0.5 * take], axis=1)

    tuned, _reading = vocal_tuning.tune_vocal(stereo, RATE)

    assert tuned.shape == stereo.shape
    for channel in range(2):
        before = np.sqrt(np.mean(stereo[:, channel] ** 2))
        after = np.sqrt(np.mean(tuned[:, channel] ** 2))
        assert after == pytest.approx(before, rel=0.1)


def _song(pitches):
    song = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0)
    for number, pitch in enumerate(pitches):
        piano.notes.append(
            pretty_midi.Note(90, pitch, number * 0.5, number * 0.5 + 0.5)
        )
    song.instruments.append(piano)
    return song


def test_the_key_of_the_song_chooses_the_notes_the_voice_goes_to():
    key = vocal_tuning.song_key(_song([60, 62, 64, 65, 67, 69, 71, 72] * 2))
    take = _voice(61.4, 3.0)

    tuned, reading = vocal_tuning.tune_vocal(take, RATE, key)

    assert key[0] == "C Major"
    assert reading.key == "C Major" and reading.from_song
    assert _sung_midi(tuned, 0.01) == pytest.approx(62.0, abs=0.05)


def test_a_song_with_too_few_notes_gives_no_key():
    assert vocal_tuning.song_key(None) is None
    assert vocal_tuning.song_key(_song([60, 64])) is None


def test_fixing_a_clip_with_the_tune_step_writes_a_tuned_file(tmp_path):
    path = tmp_path / "take.wav"
    sf.write(str(path), _voice(69.35, 3.0), RATE)

    result = clip_polish.fix_clip(
        clip_polish.ClipAudio(str(path), 0.0),
        (clip_polish.TUNE,),
        lambda seconds: seconds * 2.0,
        folder=str(tmp_path / "edits"),
    )

    assert result["path"] != str(path)
    assert f"_{clip_polish.TUNE_TAG}_" in result["path"]
    assert result["tuning"].changed
    assert result["made"] == [result["path"]]


def test_a_music_clip_is_not_tuned(tmp_path):
    path = tmp_path / "band.wav"
    sf.write(str(path), _voice(69.35, 3.0), RATE)
    stages = []

    result = clip_polish.fix_clip(
        clip_polish.ClipAudio(str(path), 0.0),
        (clip_polish.TUNE,),
        lambda seconds: seconds * 2.0,
        report=lambda stage, done, total: stages.append(stage),
        folder=str(tmp_path / "edits"),
        kind="music",
    )

    assert result["path"] == str(path)
    assert "tuning" not in result
    assert clip_polish.TUNE_STAGE not in stages


def test_a_tuned_file_drops_the_tags_of_earlier_fixes(tmp_path):
    path = tmp_path / "take_improved_0123abcd.wav"
    sf.write(str(path), np.zeros(RATE), RATE)

    tuned = clip_polish.fixed_clip_path(str(path), clip_polish.TUNE_TAG)

    assert "improved" not in tuned
    assert "take_tuned_" in tuned


def test_right_clicking_a_clip_offers_to_tune_the_voice(qapp, tmp_path):
    timeline = ArrangerTimeline()
    timeline.resize(1100, 600)
    timeline.show()
    qapp.processEvents()
    path = tmp_path / "take.wav"
    sf.write(str(path), _voice(69.35, 3.0), RATE)
    clip = timeline.add_audio_clip(str(path), 0.0)
    item = timeline.piano_roll._clip_items[clip.id]
    spot = timeline.piano_roll.mapFromScene(item.sceneBoundingRect().center())

    labels = [label for label, _run in timeline.clip_menu_actions(spot)]

    assert CLIP_TUNE_LABEL in labels
    assert labels.index(CLIP_TUNE_LABEL) == (
        labels.index("Fix Clip Automatically") + 1
    )


def test_the_voice_returns_to_the_recording_in_step_after_a_tuned_note():
    flat = _voice(69.4, 1.5, vibrato=0.0)
    steady = _voice(69.0, 1.5, vibrato=0.0)
    take = np.concatenate([flat, steady])

    tuned, reading = vocal_tuning.tune_vocal(take, RATE)

    assert reading.changed
    tail = slice(int(2.4 * RATE), int(2.9 * RATE))
    match = np.corrcoef(tuned[tail], take[tail])[0, 1]
    assert match > 0.95


def test_tuning_leaves_no_level_dip_where_the_correction_ends():
    take = np.concatenate([_voice(60.4, 1.0), _voice(60.0, 1.0)])

    tuned, reading = vocal_tuning.tune_vocal(take, RATE)

    assert reading.changed
    frame = int(0.01 * RATE)
    count = len(take) // frame
    before = take[: count * frame].reshape(count, frame)
    after = tuned[: count * frame].reshape(count, frame)
    ratio = np.sqrt((after**2).mean(axis=1) / (before**2).mean(axis=1))
    assert 20 * np.log10(ratio[5 : count - 5].min()) > -1.5


def _formant_voice(midi, seconds):
    from scipy.signal import lfilter

    time = np.arange(int(seconds * RATE)) / RATE
    phase = librosa.midi_to_hz(midi) * time
    pulses = np.zeros_like(time)
    pulses[np.flatnonzero(np.diff(np.floor(phase)) > 0)] = 1.0
    voice = lfilter([1.0], [1.0, -0.97], pulses)
    for centre, width in ((700, 90), (1200, 110), (2600, 160)):
        pole = np.exp(-np.pi * width / RATE)
        angle = 2 * np.pi * centre / RATE
        voice = lfilter(
            [1 - pole], [1, -2 * pole * np.cos(angle), pole * pole], voice
        )
    return 0.5 * voice / np.abs(voice).max()


def _first_formant(audio):
    spectrum = np.abs(librosa.stft(audio, n_fft=4096, hop_length=1024)).mean(1)
    cepstrum = np.fft.irfft(np.log(spectrum + 1e-9))
    cepstrum[30:-29] = 0.0
    envelope = np.exp(np.fft.rfft(cepstrum).real)
    hz = np.fft.rfftfreq(4096, 1 / RATE)
    low = (hz > 300) & (hz < 1500)
    return float(hz[low][envelope[low].argmax()])


def _frames(seconds):
    return int(seconds * vocal_tuning.ANALYSIS_RATE / vocal_tuning.HOP)


def test_a_shifted_voice_keeps_its_vowel_instead_of_sounding_like_a_chipmunk():
    take = _formant_voice(57, 2.0)
    pitch = np.full(_frames(2.0), librosa.midi_to_hz(57))
    before = _first_formant(take)

    for shift in (-3.0, 3.0):
        moved = vocal_tuning.retuned(
            take, RATE, pitch, np.full(len(pitch), shift)
        )
        assert _sung_midi(moved[:, 0]) == pytest.approx(57 + shift, abs=0.05)
        assert _first_formant(moved[:, 0]) == pytest.approx(before, rel=0.08)


def test_a_shift_larger_than_the_limit_is_held_at_the_limit():
    take = _formant_voice(57, 2.0)
    pitch = np.full(_frames(2.0), librosa.midi_to_hz(57))

    moved = vocal_tuning.retuned(take, RATE, pitch, np.full(len(pitch), 9.0))

    assert _sung_midi(moved[:, 0]) == pytest.approx(
        57 + vocal_tuning.MAX_SHIFT, abs=0.05
    )


def test_a_note_moving_to_another_note_stays_clear_while_it_glides():
    take = _formant_voice(57, 3.0)
    frames = _frames(3.0)
    pitch = np.full(frames, librosa.midi_to_hz(57))
    times = np.arange(frames) / frames * 3.0
    shift = np.interp(times, [1.4, 1.6], [-2.0, 2.0])

    moved = vocal_tuning.retuned(take, RATE, pitch, shift)[:, 0]
    level = librosa.feature.rms(y=moved, frame_length=1024, hop_length=256)[0]
    steady = librosa.feature.rms(y=take, frame_length=1024, hop_length=256)[0]

    middle = slice(int(0.3 * len(level)), int(0.7 * len(level)))
    assert level[middle].min() > 0.5 * np.median(steady)


def test_unvoiced_sound_passes_through_untouched():
    take = np.random.default_rng(1).normal(0.0, 0.05, int(1.0 * RATE))
    pitch = np.full(_frames(1.0), np.nan)
    pitch[_frames(0.3) : _frames(0.6)] = 220.0
    shift = np.full(len(pitch), 2.0)

    moved = vocal_tuning.retuned(take, RATE, pitch, shift)[:, 0]

    assert np.array_equal(moved[: int(0.25 * RATE)], take[: int(0.25 * RATE)])
    assert np.array_equal(moved[int(0.7 * RATE) :], take[int(0.7 * RATE) :])
