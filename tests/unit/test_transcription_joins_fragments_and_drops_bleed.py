import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from korshmer.audio_processing.transcription_prep import attack_profile
from korshmer.midi.transcription_cleanup import (
    PITCH_FLUX_BINS,
    PITCH_FLUX_LOWEST,
    drop_stem_bleed,
    join_unstruck_fragments,
)

SAMPLE_RATE = 22050


def render(notes, seconds):
    audio = np.zeros(int(seconds * SAMPLE_RATE))
    for pitch, start, end in notes:
        t = np.arange(int((end - start) * SAMPLE_RATE)) / SAMPLE_RATE
        hz = 440.0 * 2 ** ((pitch - 69) / 12)
        tone = sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3))
        tone = tone * np.exp(-1.5 * t)
        tone[:32] *= np.linspace(0, 1, 32)
        first = int(start * SAMPLE_RATE)
        audio[first : first + len(tone)] += tone
    return (0.8 * audio / np.abs(audio).max()).astype(np.float32)


def inst_of(notes, is_drum=False):
    inst = pretty_midi.Instrument(0, is_drum=is_drum)
    inst.notes = [pretty_midi.Note(v, p, s, e) for p, s, e, v in notes]
    return inst


def spans(inst):
    return sorted(
        (n.pitch, round(n.start, 2), round(n.end, 2)) for n in inst.notes
    )


TIMES = np.arange(0, 4.0, 0.01)


def flat(*peaks, level=8.0):
    strength = np.ones_like(TIMES)
    for at in peaks:
        strength[int(round(at * 100))] = level
    return strength


def test_fragments_of_one_held_note_become_one_note():
    inst = inst_of([(60, 1.0, 1.6, 90), (60, 1.62, 2.4, 70)])

    assert join_unstruck_fragments(inst, TIMES, flat(1.0)) == 1
    assert spans(inst) == [(60, 1.0, 2.4)]
    assert inst.notes[0].velocity == 90


def test_a_struck_repeat_stays_two_notes():
    inst = inst_of([(60, 1.0, 1.6, 90), (60, 1.6, 2.4, 90)])

    assert join_unstruck_fragments(inst, TIMES, flat(1.0, 1.6)) == 0
    assert spans(inst) == [(60, 1.0, 1.6), (60, 1.6, 2.4)]


def test_a_detected_onset_keeps_the_repeat():
    inst = inst_of([(60, 1.0, 1.6, 90), (60, 1.6, 2.4, 90)])

    assert join_unstruck_fragments(inst, TIMES, flat(1.0), [1.0, 1.62]) == 0


def test_a_stricter_ratio_joins_weaker_attacks():
    inst = inst_of([(40, 1.0, 1.6, 90), (40, 1.6, 2.4, 90)])
    strength = flat(1.0, 1.6, level=3.5)

    assert join_unstruck_fragments(inst, TIMES, strength, ratio=4.0) == 1


def test_separated_or_different_notes_are_not_joined():
    inst = inst_of([(60, 1.0, 1.4, 90), (60, 1.6, 2.0, 90), (62, 2.0, 2.4, 90)])

    assert join_unstruck_fragments(inst, TIMES, flat()) == 0
    assert len(inst.notes) == 3


def test_drum_fragments_are_left_alone():
    inst = inst_of([(36, 1.0, 1.1, 90), (36, 1.1, 1.2, 90)], is_drum=True)

    assert join_unstruck_fragments(inst, TIMES, flat()) == 0


def test_attack_profile_peaks_where_notes_start(tmp_path):
    path = str(tmp_path / "tones.wav")
    sf.write(path, render([(60, 0.5, 1.5), (64, 1.5, 2.5)], 3.0), SAMPLE_RATE)

    times, strength = attack_profile(path)

    for start in (0.5, 1.5):
        near = (times > start - 0.05) & (times < start + 0.05)
        assert strength[near].max() >= 3.0
    held = (times > 0.9) & (times < 1.3)
    assert strength[held].max() < 3.0


def test_attack_profile_of_silence_is_missing(tmp_path):
    path = str(tmp_path / "silence.wav")
    sf.write(path, np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)

    assert attack_profile(path) is None


def test_attack_profile_of_unreadable_file_is_missing(tmp_path):
    assert attack_profile(str(tmp_path / "missing.wav")) is None


def test_quieter_copy_in_another_stem_is_dropped():
    piano = inst_of([(60, 1.0, 2.0, 100)])
    guitar = inst_of([(60, 1.05, 1.9, 60), (64, 1.0, 2.0, 80)])

    assert drop_stem_bleed([[piano], [guitar]]) == 1
    assert spans(piano) == [(60, 1.0, 2.0)]
    assert spans(guitar) == [(64, 1.0, 2.0)]


def test_doubling_inside_one_stem_is_kept():
    piano = inst_of([(60, 1.0, 2.0, 100)])
    strings = inst_of([(60, 1.0, 2.0, 50)])

    assert drop_stem_bleed([[piano, strings]]) == 0


def test_equally_loud_doublings_are_kept():
    piano = inst_of([(60, 1.0, 2.0, 90)])
    guitar = inst_of([(60, 1.0, 2.0, 88)])

    assert drop_stem_bleed([[piano], [guitar]]) == 0


def test_a_longer_quiet_note_mostly_outside_the_loud_one_is_kept():
    piano = inst_of([(60, 1.0, 1.4, 100)])
    pad = inst_of([(60, 1.0, 3.0, 50)])

    assert drop_stem_bleed([[piano], [pad]]) == 0
    assert len(pad.notes) == 1


def test_drum_hits_are_not_bleed():
    drums = inst_of([(38, 1.0, 1.2, 100)], is_drum=True)
    piano = inst_of([(38, 1.0, 1.2, 40)])

    assert drop_stem_bleed([[drums], [piano]]) == 0


def _heard(levels_by_pitch, seconds=3.0, fps=100.0):
    level = np.full((PITCH_FLUX_BINS, int(seconds * fps)), -80.0)
    for pitch, db in levels_by_pitch.items():
        level[pitch - PITCH_FLUX_LOWEST] = db
    return level, fps


def test_a_copy_far_quieter_in_its_own_audio_is_dropped():
    piano = inst_of([(60, 1.0, 2.0, 60)])
    guitar = inst_of([(60, 1.0, 2.0, 110)])
    levels = [_heard({60: -10.0}), _heard({60: -40.0})]

    assert drop_stem_bleed([[piano], [guitar]], levels=levels) == 1
    assert spans(piano) == [(60, 1.0, 2.0)]
    assert guitar.notes == []


def test_a_real_doubling_heard_in_both_stems_is_kept():
    piano = inst_of([(60, 1.0, 2.0, 100)])
    guitar = inst_of([(60, 1.05, 1.9, 50)])
    levels = [_heard({60: -12.0}), _heard({60: -18.0})]

    assert drop_stem_bleed([[piano], [guitar]], levels=levels) == 0
    assert len(guitar.notes) == 1


def test_a_stem_without_levels_falls_back_to_velocity():
    piano = inst_of([(60, 1.0, 2.0, 100)])
    guitar = inst_of([(60, 1.05, 1.9, 60)])

    assert drop_stem_bleed([[piano], [guitar]], levels=[None, None]) == 1


@pytest.fixture
def convert(monkeypatch, tmp_path):
    pytest.importorskip("basic_pitch")
    import os

    from korshmer import track_processor as tp

    def run(stem_notes, sounding, stem_sounding=None):
        audio = render(sounding, 4.0)
        stem_sounding = stem_sounding or {}
        source = str(tmp_path / "song.wav")
        sf.write(source, audio, SAMPLE_RATE)

        def separate(path, job_dir):
            folder = os.path.join(job_dir, "htdemucs_6s", "song")
            os.makedirs(folder)
            for stem in stem_notes:
                own = stem_sounding.get(stem)
                sf.write(
                    os.path.join(folder, f"{stem}.wav"),
                    audio if own is None else render(own, 4.0),
                    SAMPLE_RATE,
                )

        def predict(path, midi_tempo=120.0, **settings):
            stem = next(s for s in stem_notes if s in os.path.basename(path))
            midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
            midi.instruments.append(inst_of(stem_notes[stem]))
            return {}, midi, None

        replacements = {
            "DATA_DIR": str(tmp_path / "data"),
            "trim_audio_silence": lambda path, job_dir: path,
            "analyse_tempo": lambda path: 120.0,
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
            quantize_strength=0.0,
            selected_stems=list(stem_notes),
            export_format="Separate",
        )
        return [
            (n.pitch, round(n.start, 2), round(n.end, 2))
            for path in files
            if path.endswith(".mid")
            for inst in pretty_midi.PrettyMIDI(path).instruments
            for n in inst.notes
        ]

    return run


def test_conversion_checks_attacks_with_a_stricter_bass_rule(
    convert, monkeypatch
):
    from korshmer import track_processor as tp

    ratios = {}

    def spy(inst, times, strength, onsets=(), ratio=None):
        ratios[inst.notes[0].pitch if inst.notes else None] = ratio
        return join_unstruck_fragments(inst, times, strength, onsets, ratio)

    monkeypatch.setattr(tp, "join_unstruck_fragments", spy)
    convert(
        {"bass": [(36, 1.0, 2.0, 90)], "piano": [(60, 1.0, 2.0, 90)]},
        [(36, 1.0, 2.0), (60, 1.0, 2.0)],
    )

    assert ratios[36] == tp.BASS_FRAGMENT_ATTACK_RATIO
    assert ratios[60] == tp.FRAGMENT_ATTACK_RATIO
    assert ratios[36] > ratios[60]


def test_conversion_keeps_a_note_struck_twice(convert):
    pieces = [(60, 1.0, 1.7, 90), (60, 1.7, 2.6, 90)]

    notes = convert({"piano": pieces}, [(60, 1.0, 1.7), (60, 1.7, 2.6)])

    assert [n[0] for n in notes] == [60, 60]


def test_conversion_drops_a_note_leaking_into_another_stem(convert):
    stems = {
        "piano": [(60, 1.0, 2.0, 110)],
        "guitar": [(60, 1.0, 2.0, 40), (67, 1.0, 2.0, 90)],
    }

    notes = convert(
        stems,
        [(60, 1.0, 2.0), (67, 1.0, 2.0)],
        {"piano": [(60, 1.0, 2.0)], "guitar": [(67, 1.0, 2.0)]},
    )

    assert sorted(n[0] for n in notes) == [60, 67]


def test_conversion_keeps_a_part_both_stems_really_play(convert):
    stems = {
        "piano": [(60, 1.0, 2.0, 110)],
        "guitar": [(60, 1.0, 2.0, 40)],
    }

    notes = convert(stems, [(60, 1.0, 2.0)])

    assert sorted(n[0] for n in notes) == [60, 60]
