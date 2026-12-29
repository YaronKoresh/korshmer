import os

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from korshmer.midi.transcription_cleanup import (
    MODEL_HOP,
    MODEL_LOWEST_PITCH,
    MODEL_RATE,
    MODEL_WINDOW_HOP_SAMPLES,
    model_frame_times,
    model_note_activation,
    restore_octave_doublings,
)

FPS = 100.0
SAMPLE_RATE = 22050
TEMPO = 120.0


def render(notes, seconds):
    audio = np.zeros(int(seconds * SAMPLE_RATE))
    for pitch, start, end, velocity in notes:
        t = np.arange(int((end - start) * SAMPLE_RATE)) / SAMPLE_RATE
        hz = 440.0 * 2 ** ((pitch - 69) / 12)
        tone = sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3))
        tone = tone * np.exp(-2 * t) * (velocity / 127)
        tone[:64] *= np.linspace(0, 1, 64)
        first = int(start * SAMPLE_RATE)
        audio[first : first + len(tone)] += tone
    return (0.8 * audio / np.abs(audio).max()).astype(np.float32)


def frames(seconds):
    return np.arange(int(seconds * FPS)) / FPS


def activation(seconds, lit=(), level=0.4):
    act = np.full((int(seconds * FPS), 88), 0.05)
    for pitch, start, end in lit:
        act[int(start * FPS) : int(end * FPS), pitch - MODEL_LOWEST_PITCH] = (
            level
        )
    return act


def midi_of(notes, is_drum=False):
    midi = pretty_midi.PrettyMIDI(initial_tempo=TEMPO)
    inst = pretty_midi.Instrument(0, is_drum=is_drum)
    inst.notes = [pretty_midi.Note(v, p, s, e) for p, s, e, v in notes]
    midi.instruments.append(inst)
    return midi


def pitches(midi):
    return sorted(n.pitch for inst in midi.instruments for n in inst.notes)


CHORD = [(48, 0.5, 1.5, 100), (52, 0.5, 1.5, 90), (55, 0.5, 1.5, 90)]


def test_heard_octave_above_a_chord_note_is_restored():
    midi = midi_of(CHORD)
    act = activation(3.0, lit=[(60, 0.5, 1.5)])

    assert restore_octave_doublings(midi, act, frames(3.0)) == 1
    added = [n for n in midi.instruments[0].notes if n.pitch == 60][0]
    assert (added.start, added.end) == (0.5, 1.5)
    assert added.velocity == 85
    assert pitches(midi) == [48, 52, 55, 60]


def test_harmonic_level_activation_adds_nothing():
    midi = midi_of(CHORD)
    act = activation(3.0, lit=[(60, 0.5, 1.5)], level=0.15)

    assert restore_octave_doublings(midi, act, frames(3.0)) == 0
    assert pitches(midi) == [48, 52, 55]


def test_lone_notes_are_not_doubled():
    midi = midi_of([(48, 0.5, 1.0, 100), (52, 1.0, 1.5, 100)])
    act = activation(3.0, lit=[(60, 0.5, 1.0), (64, 1.0, 1.5)], level=0.9)

    assert restore_octave_doublings(midi, act, frames(3.0)) == 0
    assert pitches(midi) == [48, 52]


def test_an_octave_already_found_is_not_added_twice():
    midi = midi_of([*CHORD, (60, 0.5, 1.5, 70)])
    act = activation(3.0, lit=[(60, 0.5, 1.5)], level=0.9)

    assert restore_octave_doublings(midi, act, frames(3.0)) == 0
    assert pitches(midi) == [48, 52, 55, 60]


def test_drum_tracks_are_left_alone():
    midi = midi_of(CHORD, is_drum=True)
    act = activation(3.0, lit=[(60, 0.5, 1.5)], level=0.9)

    assert restore_octave_doublings(midi, act, frames(3.0)) == 0


def test_notes_above_the_model_range_are_skipped():
    midi = midi_of([(100, 0.5, 1.5, 90), (104, 0.5, 1.5, 90)])
    act = activation(3.0, level=0.9)

    assert restore_octave_doublings(midi, act, frames(3.0)) == 0


@pytest.mark.parametrize("output", [None, {}, {"note": np.zeros((0, 88))}])
def test_missing_model_output_gives_no_activation(output):
    assert model_note_activation(output) is None


def test_model_activation_comes_with_frame_times():
    act, times = model_note_activation({"note": np.zeros((500, 88))})

    assert act.shape == (500, 88)
    assert len(times) == 500
    assert np.all(np.diff(times) > 0)


def test_each_stitched_window_starts_where_its_audio_starts():
    times = model_frame_times(1000)
    per_window = 142

    for window in range(1, 1000 // per_window):
        first = window * per_window
        start = window * MODEL_WINDOW_HOP_SAMPLES / MODEL_RATE
        assert times[first] == pytest.approx(start)
        assert times[first - 1] < times[first]
    inside = np.diff(times[:per_window])
    assert np.allclose(inside, MODEL_HOP / MODEL_RATE)


def test_frame_times_match_the_model_when_it_can_be_loaded():
    try:
        from basic_pitch import constants
        from basic_pitch.note_creation import model_frames_to_time
    except Exception as exc:
        pytest.skip(f"basic-pitch not available: {exc}")

    counts_overlap = hasattr(constants, "N_OVERLAPPING_FRAMES")
    allowed = 1e-8 if counts_overlap else MODEL_HOP / MODEL_RATE
    assert np.allclose(
        model_frame_times(1000), model_frames_to_time(1000), atol=allowed
    )


@pytest.fixture
def convert(monkeypatch, tmp_path):
    from korshmer import track_processor as tp

    def run(stem, notes, lit):
        audio = render(notes, 4.0)
        source = str(tmp_path / "song.wav")
        sf.write(source, audio, SAMPLE_RATE)

        def separate(path, job_dir):
            folder = os.path.join(job_dir, "htdemucs_6s", "song")
            os.makedirs(folder)
            sf.write(os.path.join(folder, f"{stem}.wav"), audio, SAMPLE_RATE)

        def predict(path, midi_tempo=TEMPO, **settings):
            output = {"note": activation(4.0, lit=lit, level=0.9)}
            return output, midi_of(notes), None

        replacements = {
            "DATA_DIR": str(tmp_path / "data"),
            "trim_audio_silence": lambda path, job_dir: path,
            "analyse_tempo": lambda path: TEMPO,
            "normalize_detected_tempo": lambda tempo: tempo,
            "detect_key_and_mode": lambda path: (0, "Major"),
            "_apply_demucs_patches": lambda: None,
            "_apply_torchaudio_patches": lambda: None,
            "run_demucs": separate,
            "_get_basic_pitch_predict": lambda: predict,
        }
        for name, value in replacements.items():
            monkeypatch.setattr(tp, name, value)
        files = tp.process_track(
            source,
            "Original",
            "Auto",
            "Auto (Detect)",
            "1/16",
            selected_stems=[stem],
        )
        return sorted(
            note.pitch
            for path in files
            if path.endswith(".mid")
            for inst in pretty_midi.PrettyMIDI(path).instruments
            for note in inst.notes
        )

    return run


def test_conversion_restores_octaves_in_chords(convert):
    chord = [(48, 1.0, 2.0, 100), (52, 1.0, 2.0, 90), (55, 1.0, 2.0, 90)]

    assert 60 in convert("piano", chord, lit=[(60, 0.5, 2.5)])


def test_conversion_keeps_bass_free_of_restored_octaves(convert):
    chord = [(36, 1.0, 2.0, 100), (43, 1.0, 2.0, 90)]

    assert 48 not in convert("bass", chord, lit=[(48, 0.5, 2.5)])
