import pytest

from korshmer.audio_processing import mashup


class _Done(Exception):
    pass


def test_mashup_progress_never_goes_back(monkeypatch):
    takes = ["a", "b"]

    def plan(takes, bar_beats, step):
        for number in range(len(takes)):
            step(number, len(takes) * 2)
        return 120.0, ["a", "b"], (), None

    class Stems:
        def __init__(self, chosen, bpm, bar_beats, step):
            self.step = step

    def render(parts, stems):
        for done in range(1, 4):
            stems.step(done)
        raise _Done

    monkeypatch.setattr(mashup, "plan", plan)
    monkeypatch.setattr(
        mashup, "arrange", lambda chosen, bar_beats: [_Part()] * 20
    )
    monkeypatch.setattr(mashup, "Stems", Stems)
    monkeypatch.setattr(mashup, "render", render)
    seen = []
    with pytest.raises(_Done):
        mashup.build_mashup(
            takes, step=lambda done, total: seen.append(done / total)
        )
    assert seen == sorted(seen)
    assert seen[-1] <= 1.0


class _Part:
    vocal = None
