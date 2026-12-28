import logging
from dataclasses import dataclass

import numpy as np

from korshmer.audio_processing import mashup
from korshmer.processing import spectra

logger = logging.getLogger(__name__)

DRUMS = "drums"
BASS = "bass"
REST = "rest"
LAYERS = (DRUMS, BASS, REST)
EDGE_S = 0.012
MARGIN_S = 1.0
GAP_BEATS = 0.5
BUILD_BARS = 3
CLASH_GAIN = 0.25
BASS_BELOW_HZ = 160.0
HIT_MARGIN = 1.5
HISS_FROM_HZ = 7000.0
LEVELS_DB = {
    "intro": (-7.0, -4.0),
    "verse": (-3.5, -3.0),
    "chorus": (0.0, 0.0),
    "break": (-5.0, -4.0),
    "bridge": (-7.0, -4.0),
    "release": (-2.0, -5.0),
    "outro": (-1.0, -6.0),
}
BUILD_LEVELS_DB = (-5.0, -2.0)


@dataclass(frozen=True)
class Shape:
    gains: dict
    level_db: np.ndarray

    @property
    def changed(self):
        return any(np.any(gain < 1.0) for gain in self.gains.values())

    def thin(self, layer, bar_beats):
        bars = len(self.level_db)
        gain = self.gains[layer][: bars * bar_beats]
        return gain.reshape(bars, bar_beats).mean(axis=1) < 0.5


def _quiet(gain, first, last, bar_beats, value=0.0):
    gain[max(0, first) * bar_beats : max(0, last) * bar_beats] = value


def shape_of(parts, number, bar_beats, clashes=False):
    part = parts[number]
    bars, kind = part.bars, part.kind
    before = parts[number - 1].kind if number else None
    gains = {layer: np.ones(bars * bar_beats) for layer in LAYERS}
    drums, bass = gains[DRUMS], gains[BASS]
    if clashes:
        gains[BASS][:] = gains[REST][:] = CLASH_GAIN
    levels = np.linspace(*LEVELS_DB.get(kind, (0.0, 0.0)), bars)
    leads = number + 1 < len(parts) and mashup.leads_into_chorus(parts, number)
    if kind == "intro":
        _quiet(drums, 0, bars // 2, bar_beats)
        _quiet(bass, 0, bars // 4, bar_beats)
    elif kind == "verse" and before != "verse":
        _quiet(drums, 0, min(4, bars // 4), bar_beats)
    elif kind == "break":
        _quiet(drums, 0, bars // 2, bar_beats)
    elif kind == "bridge":
        _quiet(drums, 0, bars, bar_beats)
        _quiet(bass, 0, bars // 2, bar_beats)
    elif kind == "release":
        _quiet(drums, bars // 2, bars, bar_beats)
    elif kind == "outro":
        _quiet(drums, bars // 2, bars, bar_beats)
        _quiet(bass, bars - bars // 4, bars, bar_beats)
    if leads and bars > BUILD_BARS:
        first = bars - BUILD_BARS
        _quiet(bass, first, bars - 1, bar_beats)
        _quiet(drums, first, bars - 1, bar_beats)
        levels[first:] = np.linspace(*BUILD_LEVELS_DB, BUILD_BARS)
    return Shape(gains, levels)


def shapes_of(parts, bar_beats, clashing=()):
    return [
        shape_of(parts, number, bar_beats, number in clashing)
        for number in range(len(parts))
    ]


def planned_db(shapes):
    return np.concatenate([shape.level_db for shape in shapes])


def planned_thin(shapes, bar_beats):
    return {
        layer: np.concatenate(
            [shape.thin(layer, bar_beats) for shape in shapes]
        )
        for layer in LAYERS
    }


def split_by_ear(audio):
    bass = mashup._band(audio, None, BASS_BELOW_HZ)
    above = audio - bass
    drums = np.stack(
        [
            spectra.percussive(above[:, side], margin=HIT_MARGIN)
            for side in range(above.shape[1])
        ],
        axis=1,
    )
    return {DRUMS: drums.astype(np.float32), BASS: bass}


def split_by_model(audio, should_stop=None):
    from korshmer.audio_processing import separation_engine

    mix = np.ascontiguousarray(audio.T, dtype=np.float32)
    try:
        return {
            layer: found[:, : len(audio)].T
            for layer in (DRUMS, BASS)
            for found in (
                separation_engine.specialist_layer(mix, layer, should_stop),
            )
        }
    except InterruptedError:
        raise
    except Exception as exc:
        logger.warning(f"Drums and bass are split by ear: {exc}")
        return split_by_ear(audio)


def _curve(gain, start, length, beat):
    at = (np.arange(length) - start) / beat
    steps = gain[np.clip(at.astype(np.int64), 0, len(gain) - 1)]
    size = max(1, int(EDGE_S * mashup.SAMPLE_RATE))
    padded = np.pad(steps, (size, size), mode="edge")
    total = np.cumsum(np.r_[0.0, padded])
    even = (total[size:] - total[:-size]) / size
    return even[size // 2 : size // 2 + length].astype(np.float32)


def _quiet_spans(shape, start, length, beat, margin):
    low = np.min([shape.gains[layer] for layer in LAYERS], axis=0) < 1.0
    spans = []
    for at in np.flatnonzero(low):
        first = 0 if at == 0 else max(0, int(start + at * beat - margin))
        last = min(length, int(start + (at + 1) * beat + margin))
        if at == len(low) - 1:
            last = length
        if spans and first <= spans[-1][1]:
            spans[-1][1] = last
        else:
            spans.append([first, last])
    return spans


def shaped(pieces, starts, shapes, beat, split):
    margin = int(MARGIN_S * mashup.SAMPLE_RATE)
    spans = [
        (number, first, last)
        for number, shape in enumerate(shapes)
        for first, last in _quiet_spans(
            shape, starts[number], len(pieces[number]), beat, margin
        )
    ]
    if not spans:
        return pieces
    whole = np.concatenate([pieces[n][a:b] for n, a, b in spans])
    if not np.any(whole):
        return pieces
    layers = split(whole)
    out = list(pieces)
    taken = 0
    for number, first, last in spans:
        if out[number] is pieces[number]:
            out[number] = pieces[number].copy()
        here = slice(taken, taken + last - first)
        taken += last - first
        size = len(pieces[number])
        rest = _curve(shapes[number].gains[REST], starts[number], size, beat)
        rest = rest[first:last]
        made = pieces[number][first:last] * rest[:, None]
        for layer in (DRUMS, BASS):
            gain = _curve(
                shapes[number].gains[layer], starts[number], size, beat
            )[first:last]
            made += layers[layer][here] * (gain - rest)[:, None]
        out[number][first:last] = made
    return out


def with_gaps(music, parts, bar, beat):
    out = music
    size = int(GAP_BEATS * beat)
    edge = int(EDGE_S * mashup.SAMPLE_RATE)
    at = 0
    for number, part in enumerate(parts):
        at += part.bars * bar
        if not mashup.leads_into_chorus(parts, number):
            continue
        if out is music:
            out = music.copy()
        out[at - size : at] = 0.0
        out[at - size - edge : at - size] *= mashup._ramp(edge, False)[:, None]
    return out
