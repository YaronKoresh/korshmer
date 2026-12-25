import threading

from korshmer.ui.widgets.audio import visualizer as visualizer_module
from korshmer.ui.widgets.audio.visualizer import AudioVisualizer


def _slow_analysis(monkeypatch):
    release = threading.Event()
    started = threading.Event()

    def features(path):
        started.set()
        release.wait(5)
        return [0.0], 1.0

    monkeypatch.setattr(
        visualizer_module, "calculate_waveform_features", features
    )
    return started, release


def test_stopping_waits_for_every_running_analysis(qapp, monkeypatch):
    started, release = _slow_analysis(monkeypatch)
    view = AudioVisualizer()
    view.analyze_audio("first.wav")
    assert started.wait(5)
    first = view.worker
    view.analyze_audio("second.wav")
    second = view.worker
    threading.Timer(0.2, release.set).start()
    view.stop_analysis()
    assert not first.isRunning()
    assert not second.isRunning()


def test_the_window_stops_the_analysis_when_it_closes(qapp, monkeypatch):
    from korshmer import __main__ as studio

    stopped = []

    class _View:
        def stop_analysis(self, timeout_ms):
            stopped.append(timeout_ms)

    holder = type("Holder", (), {})()
    holder.visualizer = _View()
    holder._stop_thread = lambda name, thread, timeout_ms: None
    studio.MainWindow._stop_background_threads(holder, timeout_ms=5)
    assert stopped == [5]
