import math
from dataclasses import dataclass, field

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
CUT_REACH = 0.3
LEAD_S = 0.2
TAIL_S = 0.4
LIKE_MIN = 0.75
LIKE_REACH = 0.25
LIKE_STEP = 4
MIN_SHARED_FRAMES = 10
TEASER_BARS = 2
TEASER_REACH = 2.0
LEVEL_SMOOTH_S = 0.25
PROFILE_RATE = 22050
PROFILE_HOP = 512
PROFILE_FFT = 4096
MIN_HOOK_SECTIONS = 3


@dataclass(frozen=True)
class RemixChoice:
    style: str = AUTO_STYLE
    new_tune: bool = False
    lead: bool = False
    structure: bool = False
    harmony: object = field(default=None, compare=False, repr=False)
    heard: object = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Placement:
    src_from: float
    src_to: float
    shift: float

    @property
    def dest_to(self):
        return self.src_to + self.shift


@dataclass(frozen=True)
class StructurePlan:
    pieces: tuple
    end_s: float
    bars: int = SHORT_BARS
    teaser: bool = False
    break_after: int | None = None
    repeat: bool = False


@dataclass(frozen=True, eq=False)
class VoiceProfile:
    start: float
    hop_s: float
    level_db: np.ndarray
    chroma: np.ndarray

    def frame(self, seconds):
        index = int(round((seconds - self.start) / self.hop_s))
        return min(max(index, 0), len(self.level_db))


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


def _bars_up(seconds, bar_s):
    return max(math.ceil(seconds / bar_s - 1e-9), 0)


def _block_after(seconds, origin, block_s):
    return origin + math.ceil((seconds - origin) / block_s - 1e-9) * block_s


def _quiet_near(spans, seconds, reach, profile):
    if profile is not None:
        low = profile.frame(seconds - reach)
        high = max(profile.frame(seconds + reach), low + 1)
        size = max(int(LEVEL_SMOOTH_S / profile.hop_s), 1)
        level = np.convolve(profile.level_db, np.ones(size) / size, "same")
        part = level[low:high]
        if len(part):
            return profile.start + (low + int(np.argmin(part))) * profile.hop_s
    gaps = [
        0.5 * (end + start)
        for (_s, end), (start, _e) in zip(spans, spans[1:], strict=False)
        if abs(0.5 * (end + start) - seconds) <= reach
    ]
    if gaps:
        return min(gaps, key=lambda middle: abs(middle - seconds))
    return seconds


def song_sections(spans, section_s, origin=0.0, profile=None):
    sung_from, sung_to = spans[0][0], spans[-1][1]
    cuts = [sung_from - LEAD_S]
    boundary = _block_after(sung_from + 0.5 * section_s, origin, section_s)
    while boundary < sung_to - 0.5 * section_s:
        cut = _quiet_near(spans, boundary, CUT_REACH * section_s, profile)
        if (
            cut - cuts[-1] >= 0.5 * section_s
            and sung_to - cut >= 0.25 * section_s
        ):
            cuts.append(cut)
        boundary += section_s
    cuts.append(sung_to + TAIL_S)
    return list(zip(cuts, cuts[1:], strict=False))


def likeness(profile, first, second):
    a0, a1 = profile.frame(first[0]), profile.frame(first[1])
    b0, b1 = profile.frame(second[0]), profile.frame(second[1])
    size = min(a1 - a0, b1 - b0)
    if size < MIN_SHARED_FRAMES:
        return 0.0
    loud = profile.level_db > profile.level_db.max() + VOICE_FLOOR_DB
    reach = int(LIKE_REACH * size)
    best = 0.0
    for move in range(-reach, reach + 1, LIKE_STEP):
        shared = size - abs(move)
        if shared < size // 2:
            continue
        a = a0 + max(move, 0)
        b = b0 + max(-move, 0)
        both = loud[a : a + shared] & loud[b : b + shared]
        if both.sum() < MIN_SHARED_FRAMES:
            continue
        match = np.sum(
            profile.chroma[:, a : a + shared]
            * profile.chroma[:, b : b + shared],
            axis=0,
        )
        best = max(best, float(match[both].mean()))
    return best


def _loudness(profile, section):
    level = profile.level_db[
        profile.frame(section[0]) : profile.frame(section[1])
    ]
    loud = level[level > profile.level_db.max() + VOICE_FLOOR_DB]
    return float(np.mean(loud)) if len(loud) else -np.inf


def hook_of(sections, profile):
    if profile is None or len(sections) < MIN_HOOK_SECTIONS:
        return None
    count = len(sections)
    like = np.eye(count)
    for i in range(count):
        for j in range(i + 1, count):
            like[i, j] = like[j, i] = likeness(
                profile, sections[i], sections[j]
            )
    groups = [
        [j for j in range(count) if j == i or like[i, j] >= LIKE_MIN]
        for i in range(count)
    ]
    largest = max(len(group) for group in groups)
    if largest > 1:
        group = max(
            (g for g in groups if len(g) == largest),
            key=lambda g: float(np.mean([like[a, b] for a in g for b in g])),
        )
        return tuple(group)
    loudest = max(range(count), key=lambda i: _loudness(profile, sections[i]))
    return (loudest,)


def _teaser(spans, section, bar_s):
    inside = [
        (max(start, section[0]), min(end, section[1]))
        for start, end in spans
        if end > section[0] and start < section[1]
    ]
    if not inside:
        return None
    first = inside[0][0]
    longest = TEASER_BARS * bar_s
    last = None
    for span in inside:
        if span[1] - first > longest:
            break
        last = span
    if last is None:
        last = inside[0]
        if last[1] - first > TEASER_REACH * longest:
            return None
    return (
        max(first - LEAD_S, section[0]),
        min(last[1] + TAIL_S, section[1]),
    )


def _middle_break(sections):
    sung_from, sung_to = sections[0][0], sections[-1][1]
    low = sung_from + BREAK_FROM * (sung_to - sung_from)
    high = sung_from + BREAK_TO * (sung_to - sung_from)
    inside = [
        index
        for index, (_start, end) in enumerate(sections[:-1])
        if low <= end <= high
    ]
    if not inside:
        return None
    middle = 0.5 * (sung_from + sung_to)
    return min(inside, key=lambda index: abs(sections[index][1] - middle))


def _shift_to(seconds, after, bar_s):
    return math.ceil((after - seconds) / bar_s - 1e-9) * bar_s


def plan_structure(
    spans, bar_s, origin=0.0, block_bars=BLOCK_BARS, profile=None
):
    if not spans or bar_s <= 0:
        return None
    sung_from, sung_to = spans[0][0], spans[-1][1]
    bars = _bars(sung_to - sung_from, bar_s)
    sections = song_sections(spans, bars * bar_s, origin, profile)
    hook = hook_of(sections, profile)
    pieces = []
    teaser = None
    if hook is not None:
        teaser = _teaser(spans, sections[hook[0]], bar_s)
    shift = _bars_up(origin + bars * bar_s - sung_from, bar_s) * bar_s
    if teaser is not None:
        lead = _shift_to(teaser[0], origin + (bars // 2) * bar_s, bar_s)
        pieces.append(Placement(teaser[0], teaser[1], lead))
        shift = max(
            shift, _shift_to(sung_from, teaser[1] + lead + bar_s, bar_s)
        )
    if hook is not None and hook[0] < len(sections) - 1:
        break_after = hook[0]
    else:
        break_after = _middle_break(sections)
    for index, (start, end) in enumerate(sections):
        pieces.append(Placement(start, end, shift))
        if index == break_after:
            shift += bars * bar_s
    repeat = hook is not None
    if repeat:
        again = sections[hook[-1]]
        last = pieces[-1].dest_to
        pieces.append(
            Placement(again[0], again[1], _shift_to(again[0], last, bar_s))
        )
    last = max(piece.dest_to for piece in pieces)
    end_s = _block_after(last, origin, block_bars * bar_s) + bars * bar_s
    return StructurePlan(
        tuple(pieces), end_s, bars, teaser is not None, break_after, repeat
    )


def plan_summary(plan):
    if plan is None:
        return ""
    intro = f"a {plan.bars}-bar intro"
    parts = [intro + (" teasing the hook" if plan.teaser else "")]
    if plan.break_after is not None:
        parts.append("a break in the middle")
    if plan.repeat:
        parts.append("the hook again at the end")
    parts.append(f"a {plan.bars}-bar outro")
    return ", ".join(parts)


def voice_profile(mono, sample_rate, start=0.0):
    import librosa

    mono = np.asarray(mono, dtype=np.float32)
    if sample_rate != PROFILE_RATE:
        mono = librosa.resample(
            mono, orig_sr=int(sample_rate), target_sr=PROFILE_RATE
        )
    if len(mono) < PROFILE_FFT:
        return None
    rms = librosa.feature.rms(
        y=mono, frame_length=PROFILE_FFT // 2, hop_length=PROFILE_HOP
    )[0]
    chroma = librosa.feature.chroma_stft(
        y=mono, sr=PROFILE_RATE, hop_length=PROFILE_HOP, n_fft=PROFILE_FFT
    )
    frames = min(len(rms), chroma.shape[1])
    chroma = chroma[:, :frames]
    chroma = chroma / (np.linalg.norm(chroma, axis=0) + 1e-9)
    return VoiceProfile(
        start,
        PROFILE_HOP / PROFILE_RATE,
        20 * np.log10(rms[:frames] + 1e-9),
        chroma,
    )


def file_profile(path, clip_start=0.0, clip_offset=0.0):
    from korshmer.audio_processing import clip_polish

    data, sample_rate = clip_polish._read(path)
    return voice_profile(
        data.mean(axis=1), sample_rate, clip_start - clip_offset
    )


def file_spans(path):
    from korshmer.audio_processing import clip_polish

    data, sample_rate = clip_polish._read(path)
    return voiced_spans(data.mean(axis=1), sample_rate)
