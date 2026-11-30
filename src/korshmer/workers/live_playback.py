import soundfile as sf
from PySide6.QtCore import Signal

from korshmer.workers.base import TaskWorker


class LivePlaybackThread(TaskWorker):
    audio_started = Signal(object, int)
    audio_finished = Signal(str)
    audio_failed = Signal(str)

    def __init__(self, render, fluid_dir, sf3_path, output_path, synth=None):
        super().__init__()
        self.render = render
        self.fluid_dir = fluid_dir
        self.sf3_path = sf3_path
        self.output_path = output_path
        self.synth = synth

    def _started(self):
        if self.is_running:
            self.audio_started.emit(self.render.audio, self.render.sample_rate)

    def execute(self):
        synth = self.synth
        if synth is None:
            from korshmer.live_render import LIVE_SYNTH

            synth = LIVE_SYNTH
        try:
            audio = self.render.run(
                synth,
                self.fluid_dir,
                self.sf3_path,
                stop_callback=lambda: not self.is_running,
                on_start=self._started,
            )
        except Exception as e:
            self.audio_failed.emit(str(e))
            raise
        if not self.is_running:
            return None
        if audio is None:
            self.audio_failed.emit("There is nothing to play in the editor.")
            return None
        sf.write(
            self.output_path, audio, self.render.sample_rate, subtype="FLOAT"
        )
        self.audio_finished.emit(self.output_path)
        return self.output_path
