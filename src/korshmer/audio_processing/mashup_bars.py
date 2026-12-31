import librosa
import numpy as np

from korshmer.audio_processing import mashup
from korshmer.processing import spectra

NEAR_PULSES = 0.12
PULSE_STEP = 0.0025
WINDOW_S = 12.0
HOP_S = 6.0
LOST_SHARE = 0.5
FEWEST_WINDOWS = 4
SPLIT_GAP = 1.4
BROKEN_BAR = 0.09
NEAR_SIZES = 7
RUN_BEATS = 32
MOST_MARK = 3.0
MOST_SURE = 6.0
CHANGE_REACHES = (8, 16)
CHANGE_NEAR = 2
CHORD_CUES = ((7, (2, 4)), (3, (1, 2, 4)))
KICK_WORTH = 0.8
SNARE_WORTH = 0.5
CHORD_WORTH = 1.0
CHANGE_WORTH = 1.0
MEL_BANDS = 24
FLOOR = 1e-9
FULL_TURN = 2 * np.pi


def _local_waves(hits, pulses):
    rate = mashup.SAMPLE_RATE / mashup.ONSET_HOP
    size, step = int(WINDOW_S * rate), int(HOP_S * rate)
    count = min(len(strength) for strength in hits)
    waves = [
        (strength[:count] - strength[:count].mean()) / (strength.std() + FLOOR)
        for strength in hits
    ]
    times = np.arange(size) / rate
    shape = np.hanning(size)
    turns = [
        np.exp(-1j * FULL_TURN * fold * pulses[:, None] * times)
        for fold in (1, 2)
    ]
    starts = range(0, count - size + 1, step)
    found = [
        sum(
            np.abs(turn @ (wave[start : start + size] * shape))
            for wave in waves
            for turn in turns
        )
        for start in starts
    ]
    return np.asarray(found).reshape(len(starts), len(pulses))


def tempo_turns(hits, pulse):
    scale = np.arange(1 - NEAR_PULSES, 1 + NEAR_PULSES, PULSE_STEP)
    found = _local_waves(hits, pulse * scale)
    if len(found) < 2 * FEWEST_WINDOWS:
        return []
    near = np.abs(scale - 1.0) <= 2 * PULSE_STEP
    lost = found[:, near].max(axis=1) < LOST_SHARE * found.max(axis=1)
    out = []
    for first, last in np.flatnonzero(
        np.diff(np.r_[0, lost.astype(np.int8), 0])
    ).reshape(-1, 2):
        if last - first >= FEWEST_WINDOWS:
            best = scale[np.argmax(found[first:last], axis=1)]
            out.append(
                (
                    first * HOP_S,
                    (last - 1) * HOP_S + WINDOW_S,
                    float(pulse * np.median(best)),
                )
            )
    return out


def _turn_time(times, others, strength, low, high):
    edges = np.arange(low, high, 60.0 / 120.0)

    def heard(beats, first, last):
        inside = beats[(beats >= first) & (beats < last)]
        return len(inside) * mashup.on_beat(inside, strength)

    scores = [
        heard(times, low, edge) + heard(others, edge, high) for edge in edges
    ]
    return float(edges[int(np.argmax(scores))])


def with_turns(times, hits):
    count = min(len(strength) for strength in hits)
    seconds = count * mashup.ONSET_HOP / mashup.SAMPLE_RATE
    pulse = 1.0 / float(np.median(np.diff(times)))
    for first, last, other in tempo_turns(hits, pulse):
        low, high = (
            int(max(0.0, at) * mashup.SAMPLE_RATE / mashup.ONSET_HOP)
            for at in (first, min(last, seconds))
        )
        start = low * mashup.ONSET_HOP / mashup.SAMPLE_RATE
        part = [strength[low:high] for strength in hits]
        rough = np.arange(
            0.0,
            high * mashup.ONSET_HOP / mashup.SAMPLE_RATE - start,
            1.0 / other,
        )
        found = mashup.on_one_grid(rough, part)
        step = float(np.median(np.diff(found)))
        reach = np.arange(
            found[0] + start - WINDOW_S // step * step, last + WINDOW_S, step
        )
        reach = reach[(reach >= 0.0) & (reach < seconds)]
        begin = 0.0
        if first > 0:
            begin = _turn_time(
                times,
                reach,
                hits[0],
                max(0.0, first - WINDOW_S / 2),
                first + WINDOW_S,
            )
        end = seconds
        if last < seconds - WINDOW_S:
            end = _turn_time(
                reach, times, hits[0], last - WINDOW_S, last + WINDOW_S / 2
            )
        times = _joined(
            _joined(
                times[times < begin], reach[(reach >= begin) & (reach < end)]
            ),
            times[times >= end],
        )
    return times


def _joined(before, after):
    if not len(before) or not len(after):
        return np.r_[before, after]
    step = float(np.median(np.diff(before))) if len(before) > 1 else 0.0
    return np.r_[before[before <= after[0] - (1 + SPLIT_GAP) / 2 * step], after]


def runs_of(beats):
    if len(beats) < 3:
        return [(0, len(beats))]
    gaps = np.diff(beats)
    usual = float(np.median(gaps))
    cuts = 1 + np.flatnonzero(gaps > SPLIT_GAP * usual)
    edges = [0, *cuts.tolist(), len(beats)]
    return list(zip(edges[:-1], edges[1:], strict=True))


def in_runs(change, beats):
    return np.concatenate(
        [change(beats[first:last]) for first, last in runs_of(beats)]
    )


def broken_bars(starts):
    from scipy.ndimage import median_filter

    sizes = np.diff(starts)
    if len(sizes) < 3:
        return ()
    usual = median_filter(sizes, size=NEAR_SIZES, mode="nearest")
    return tuple(
        np.flatnonzero(np.abs(sizes / usual - 1.0) > BROKEN_BAR).tolist()
    )


def _marked(values):
    values = np.asarray(values, dtype=np.float64)
    found = (values - values.mean()) / (values.std() + FLOOR)
    return np.clip(found, -MOST_MARK, MOST_MARK)


def _sure(marks, bar_beats):
    marks = _marked(marks)
    spread = marks.std() / np.sqrt(max(1.0, len(marks) / bar_beats)) + FLOOR
    found = [marks[at::bar_beats].mean() / spread for at in range(bar_beats)]
    return np.clip(found, -MOST_SURE, MOST_SURE)


def _backbeat(snare):
    if len(snare) != 4:
        return -snare
    out = np.zeros(4)
    for at in range(4):
        one, two, three, four = (snare[(at + step) % 4] for step in range(4))
        even = (two + four - one - three) / 2
        half = three - (one + two + four) / 3
        out[at] = max(even, half)
    return out


def _changes(spectrum, frames):
    power = librosa.feature.melspectrogram(
        S=np.square(spectrum, dtype=np.float64),
        sr=mashup.SAMPLE_RATE,
        n_mels=MEL_BANDS,
    )
    logs = np.log(power + 1e-6 * power.max() + 1e-12)
    totals = np.cumsum(np.pad(logs, ((0, 0), (1, 0))), axis=1)
    ends = np.r_[frames[1:], logs.shape[1]]
    beats = (totals[:, ends] - totals[:, frames]) / np.maximum(ends - frames, 1)
    count = beats.shape[1]
    sums = np.cumsum(np.pad(beats, ((0, 0), (1, 0))), axis=1)
    out = []
    for reach in CHANGE_REACHES:
        found = np.zeros(count)
        at = np.arange(reach, count - reach + 1)
        for size in (4, reach):
            after = (sums[:, at + size] - sums[:, at]) / size
            before = (sums[:, at] - sums[:, at - size]) / size
            found[at] += np.linalg.norm(after - before, axis=0)
        near = np.array(
            [
                found[max(0, n - CHANGE_NEAR) : n + CHANGE_NEAR + 1].max()
                for n in range(count)
            ]
        )
        out.append(np.where(found >= near, found, 0.0))
    return out


def bar_marks(audio, beats, bar_beats):
    mono = mashup._mono(audio)
    spectrum = spectra.magnitudes(mono, 2048, mashup.ONSET_HOP)
    frames = librosa.time_to_frames(
        beats, sr=mashup.SAMPLE_RATE, hop_length=mashup.ONSET_HOP
    )
    frames = np.clip(frames, 0, spectrum.shape[1] - 1)
    kick, snare = (
        _sure(mashup._strikes(spectrum, frames, band), bar_beats)
        for band in (mashup.KICK_HZ, mashup.SNARE_HZ)
    )
    low = librosa.resample(
        mono, orig_sr=mashup.SAMPLE_RATE, target_sr=mashup.TURN_RATE
    )
    turns = []
    for octaves, reaches in CHORD_CUES:
        chords = mashup._beat_chords(low, beats, octaves)
        chords = chords / (np.linalg.norm(chords, axis=0) + FLOOR)
        turns += [
            _sure(mashup._chord_turns(chords, reach), bar_beats)
            for reach in reaches
        ]
    changes = [_sure(found, bar_beats) for found in _changes(spectrum, frames)]
    return {
        "kick": KICK_WORTH * kick,
        "snare": SNARE_WORTH * _backbeat(snare),
        "chords": CHORD_WORTH * np.mean(turns, axis=0),
        "changes": CHANGE_WORTH * np.mean(changes, axis=0),
    }


def first_of_bar(audio, beats, bar_beats=mashup.BAR_BEATS):
    if len(beats) < bar_beats * 2:
        return 0
    return int(np.argmax(sum(bar_marks(audio, beats, bar_beats).values())))


def barred(audio, beats, bar_beats=mashup.BAR_BEATS):
    placed, downbeat = np.zeros(0), 0
    for number, (first, last) in enumerate(runs_of(beats)):
        run = beats[first:last]
        if number and len(run) < RUN_BEATS:
            break
        own = first_of_bar(audio, run, bar_beats)
        if not number:
            placed, downbeat = run, own
            continue
        spare = (len(placed) + own - downbeat) % bar_beats
        placed = np.r_[placed[: len(placed) - spare], run]
    return placed, downbeat
