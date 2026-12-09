import math
from dataclasses import dataclass

import numpy as np

AUTO_STYLE = "Auto"
LONG_SONG_BARS = 32
LONG_BARS = 8
SHORT_BARS = 4
BREAK_FROM = 0.4
BREAK_TO = 0.9
MIN_PAUSE_S = 0.2
VOICE_FLOOR_DB = -35.0
VOICE_HOP_S = 0.02
BRIDGE_S = 0.15
BLOCK_BARS = 4


@dataclass(frozen=True)
class RemixChoice:
    style: str = AUTO_STYLE
    new_tune: bool = False
    lead: bool = False
    structure: bool = False


@dataclass(frozen=True)
class StructurePlan:
    intro_s: float
    cut_at: float | None
    break_s: float
    end_s: float
    bars: int = SHORT_BARS

    def moved(self, seconds):
        later = self.intro_s
        if self.cut_at is not None and seconds >= self.cut_at:
            later += self.break_s
        return seconds + later


def voiced_spans(mono, sample_rate, hop_s=VOICE_HOP_S, floor_db=VOICE_FLOOR_DB):
    mono = np.asarray(mono, dtype=np.float64)
    hop = max(int(hop_s * sample_rate), 1)
    frames = len(mono) // hop
    if frames == 0:
        return []
    power = (mono[: frames * hop].reshape(frames, hop) ** 2).mean(axis=1)
    level = 10 * np.log10(power + 1e-12)
    loud = level > level.max() + floor_db
    bridge = max(int(BRIDGE_S / hop_s), 1)
    spans = []
    start = None
    quiet = 0
    for index, on in enumerate(loud):
        if on:
            if start is None:
                start = index
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet > bridge:
                spans.append((start * hop_s, (index - quiet + 1) * hop_s))
                start, quiet = None, 0
    if start is not None:
        spans.append((start * hop_s, (frames - quiet) * hop_s))
    return spans


def placed_spans(spans, clip_start, clip_offset, clip_duration):
    out = []
    for start, end in spans:
        start = max(start, clip_offset)
        end = min(end, clip_offset + clip_duration)
        if end > start:
            out.append(
                (
                    clip_start + start - clip_offset,
                    clip_start + end - clip_offset,
                )
            )
    return out


def _bars(total_s, bar_s):
    return LONG_BARS if total_s / bar_s >= LONG_SONG_BARS else SHORT_BARS


def _pause(spans, sung_from, sung_to):
    low = sung_from + BREAK_FROM * (sung_to - sung_from)
    high = sung_from + BREAK_TO * (sung_to - sung_from)
    best = None
    for (_s, end), (start, _e) in zip(spans, spans[1:], strict=False):
        middle = 0.5 * (end + start)
        if start - end < MIN_PAUSE_S or not low <= middle <= high:
            continue
        if best is None or start - end > best[1] - best[0]:
            best = (end, start)
    return best


def _bars_up(seconds, bar_s):
    return max(math.ceil(seconds / bar_s - 1e-9), 0)


def _block_after(seconds, origin, block_s):
    return origin + math.ceil((seconds - origin) / block_s - 1e-9) * block_s


def plan_structure(spans, bar_s, origin=0.0, block_bars=BLOCK_BARS):
    if not spans or bar_s <= 0:
        return None
    sung_from, sung_to = spans[0][0], spans[-1][1]
    bars = _bars(sung_to - sung_from, bar_s)
    block_s = block_bars * bar_s
    intro_s = _bars_up(origin + bars * bar_s - sung_from, bar_s) * bar_s
    pause = _pause(spans, sung_from, sung_to)
    cut_at, break_s = None, 0.0
    if pause is not None:
        quiet_from = _block_after(pause[0] + intro_s, origin, block_s)
        needed = quiet_from + bars * bar_s - (pause[1] + intro_s)
        break_s = max(bars, _bars_up(needed, bar_s)) * bar_s
        cut_at = 0.5 * (pause[0] + pause[1])
    last = sung_to + intro_s + break_s
    end_s = _block_after(last, origin, block_s) + bars * bar_s
    return StructurePlan(intro_s, cut_at, break_s, end_s, bars)


def plan_summary(plan):
    if plan is None:
        return ""
    parts = [f"a {plan.bars}-bar intro"]
    if plan.cut_at is not None:
        parts.append("a break before the last part")
    parts.append(f"a {plan.bars}-bar outro")
    return ", ".join(parts)


def file_spans(path):
    from korshmer.audio_processing import clip_polish

    data, sample_rate = clip_polish._read(path)
    return voiced_spans(data.mean(axis=1), sample_rate)
