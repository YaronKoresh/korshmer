import logging
import numbers
import os
import shutil
import time
from dataclasses import replace
from functools import partial

import pretty_midi
from PySide6.QtWidgets import QFileDialog, QMessageBox

from korshmer.constants import DATA_DIR, FLUID_DIR, NOTE_NAMES, SF3_PATH
from korshmer.event_bus import Event, publish
from korshmer.midi_generation.heard_music import beds_of, with_heard_music
from korshmer.midi_generation.remix_harmony import (
    LAYER_MODE,
    compose_backing,
    detected_key,
    remix_options,
)
from korshmer.mixins.files import audio_file_filter
from korshmer.mixins.path_guard import reject_unsafe_path
from korshmer.utils.filesystem import sanitize_filename
from korshmer.utils.tempo import validate_bpm

GENERATOR_TITLE = "MIDI Generator"
REMIX_TITLE = "Make a Remix"
MIX_CHOICE_TITLE = "Export Editor Mix (only what is selected)"
MIX_CHOICE_SILENT = "What is selected is muted or empty, nothing to export."
MIX_NAME_LENGTH = 200
REMIX_END_NAME = "Remix end"
REMIX_END_CONTROL = 110
MUSIC_RENDERING = "Make Music: rendering the song to a file..."
MUSIC_READY = "Make Music: your mastered song is ready"
MUSIC_NO_FILE = "Make Music: the song is in the editor, but no file was made"
REMIX_NO_MELODY = (
    "Remix: no sung melody could be heard in the vocal, so no backing was made"
)


def _layers_dir():
    from korshmer.project_management.song_folder import midi_folder

    return midi_folder(DATA_DIR)


def mix_file_path(folder, names):
    if len(names) == 1:
        name = sanitize_filename(names[0])[:MIX_NAME_LENGTH].rstrip(" .")
    else:
        name = f"EditorMix_{time.strftime('%Y%m%d_%H%M%S')}"
    path = os.path.join(folder, f"{name}.wav")
    number = 2
    while os.path.exists(path):
        path = os.path.join(folder, f"{name} ({number}).wav")
        number += 1
    return path


class EditorActionsMixin:
    def _editor(self):
        return getattr(self, "arranger", None)

    def _editor_tab_active(self):
        tabs = getattr(self, "tabs", None)
        arranger = self._editor()
        if tabs is None or arranger is None:
            return False
        return tabs.currentWidget() is arranger

    def _show_editor_tab(self):
        tabs = getattr(self, "tabs", None)
        arranger = self._editor()
        if tabs is not None and arranger is not None:
            tabs.setCurrentWidget(arranger)

    def _current_bpm(self):
        try:
            value = self.spin_bpm.value()
        except AttributeError:
            return 120.0
        return validate_bpm(value)

    def _editor_midi(self):
        arranger = self._editor()
        if arranger is None:
            return None
        try:
            return arranger.get_midi_from_editor()
        except Exception as e:
            logging.error(f"Could not read editor content: {e}")
            return None

    def _editor_grid_offset(self):
        roll = getattr(self._editor(), "piano_roll", None)
        value = getattr(roll, "grid_offset", None)
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            return float(value) if value > 0 else None
        return None

    def _resolve_key(self, pm=None):
        root = self.combo_root.currentText()
        scale = self.combo_scale.currentText()
        needs_root = "Auto" in root
        needs_scale = "Auto" in scale
        if not needs_root and not needs_scale:
            return root, scale
        detected_root, detected_scale = self._detected_key(pm)
        if needs_root:
            root = detected_root
        if needs_scale:
            scale = detected_scale
        if root not in NOTE_NAMES:
            root = "C"
        return root, scale

    @staticmethod
    def _detected_key(pm):
        return detected_key(pm)

    def on_piano_roll_quantize(self):
        arranger = self._editor()
        if arranger is None:
            return
        strength = 1.0
        slider = getattr(self, "slider_quantize", None)
        if slider is not None:
            strength = max(0.05, slider.value() / 100.0)
        arranger.quantize_selected(strength=strength)
        publish(Event.STATUS_UPDATE, text="Quantized selection")

    def on_piano_roll_humanize(self):
        arranger = self._editor()
        if arranger is None:
            return
        timing = 0.01
        velocity = 8
        slider_t = getattr(self, "slider_human_time", None)
        slider_v = getattr(self, "slider_human_vel", None)
        if slider_t is not None:
            timing = max(0.001, slider_t.value() / 100.0)
        if slider_v is not None:
            velocity = max(1, int(slider_v.value()))
        arranger.humanize_selected(timing, velocity)
        publish(Event.STATUS_UPDATE, text="Humanized selection")

    def on_piano_roll_transpose_up(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.transpose_selected(1)

    def on_piano_roll_transpose_down(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.transpose_selected(-1)

    def on_piano_roll_octave_up(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.transpose_selected(12)

    def on_piano_roll_octave_down(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.transpose_selected(-12)

    def on_piano_roll_remove_slide(self):
        arranger = self._editor()
        if arranger is None:
            return
        removed = arranger.remove_slide_selected()
        if removed:
            publish(
                Event.STATUS_UPDATE,
                text=f"Removed the slide from {removed} note(s)",
            )

    def on_piano_roll_duplicate(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.duplicate_selected()

    def on_piano_roll_delete(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.delete_selected()

    def on_piano_roll_copy(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.copy_selected()

    def on_piano_roll_paste(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.paste()

    def on_piano_roll_select_all(self):
        arranger = self._editor()
        if arranger is not None:
            arranger.select_all()

    def on_piano_roll_add_audio_clip(self):
        self.editor_add_audio_clip_dialog()

    def editor_add_audio_clip_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Audio Clips to Editor",
            str(DATA_DIR),
            audio_file_filter("Audio"),
        )
        if not paths or not hasattr(self, "send_audio_to_editor"):
            return
        added = []
        for path in paths:
            again = {"snapshot": False} if added else {}
            if self.send_audio_to_editor(path, **again):
                added.append(path)
        left = [os.path.basename(p) for p in paths if p not in added]
        text = f"Added {len(added)} of {len(paths)} clips to the editor"
        if left:
            text += f"; could not add {', '.join(left)}"
        if len(paths) > 1:
            publish(Event.STATUS_UPDATE, text=text)

    def pick_stems_folder_for_editor(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select a stems output folder", str(DATA_DIR)
        )
        if not folder:
            return
        if reject_unsafe_path(self, folder):
            return
        if hasattr(self, "load_output_folder_session"):
            loaded = self.load_output_folder_session(folder)
            if loaded is False:
                QMessageBox.information(
                    self,
                    "Stems",
                    "No stems session was found in that folder.\n"
                    "Run Separate Stems first, then pick its output folder.",
                )

    def editor_zoom(self, factor):
        arranger = self._editor()
        if arranger is not None:
            arranger.piano_roll.zoom(factor, 1.0)

    def editor_toggle_snap(self):
        arranger = self._editor()
        if arranger is None:
            return
        enabled = not bool(getattr(arranger.piano_roll, "snap_enabled", True))
        arranger.set_snap(enabled)
        publish(
            Event.STATUS_UPDATE,
            text="Snap on" if enabled else "Snap off",
        )

    def _generator_roles(self):
        boxes = getattr(self, "gen_role_boxes", {})
        return tuple(key for key, box in boxes.items() if box.isChecked())

    def _generator_seed(self):
        field = getattr(self, "spin_gen_seed", None)
        return None if field is None else field.seed()

    def _generator_seed_label(self, used):
        field = getattr(self, "spin_gen_seed", None)
        if field is not None and field.seed() == used:
            return field.label()
        return str(used)

    def _follow_sung_vocals(self, pm, arranger):
        clips = getattr(getattr(arranger, "model", None), "clips", None)
        if pm is None or not clips:
            return pm
        try:
            from korshmer.midi_generation.sung_lead import with_sung_lead

            return with_sung_lead(pm, clips)
        except Exception as e:
            logging.warning(f"Could not follow the sung vocals: {e}")
            return pm

    def _load_composition(self, arranger, composition, options, replace, title):
        instruments = [i for i in composition.tracks if i.notes]
        if not instruments:
            QMessageBox.information(
                self, title, "The generator produced no notes."
            )
            return []
        result = pretty_midi.PrettyMIDI(initial_tempo=options.bpm)
        result.instruments = instruments
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(
            _layers_dir(), f"Generated_{stamp}_seed{composition.seed}.mid"
        )
        try:
            result.write(path)
        except Exception as e:
            logging.exception("Could not save the generated MIDI")
            QMessageBox.critical(
                self, title, f"Could not save the result:\n{e}"
            )
            return []
        arranger.load_midi_file(
            path, replace=replace, tempo=options.bpm, merge_instruments=True
        )
        roll = getattr(arranger, "piano_roll", None)
        if (
            options.grid_offset is None
            and composition.grid_offset > 0
            and hasattr(roll, "set_grid_offset")
        ):
            roll.set_grid_offset(composition.grid_offset)
        publish(Event.OUTPUT_VIEW_REFRESH, output_dir=os.path.dirname(path))
        self._show_editor_tab()
        return instruments

    @staticmethod
    def _remix_options(
        choice, plan, root, scale, bpm, tracks, grid_offset, voiced=None
    ):
        return remix_options(
            choice, plan, root, scale, bpm, tracks, grid_offset, voiced
        )

    @staticmethod
    def _voiced_edges(clips):
        from korshmer.audio_processing.remix_structure import (
            file_spans,
            placed_spans,
        )
        from korshmer.midi_generation.sung_lead import heard_vocal_clips

        spans = []
        for clip in heard_vocal_clips(clips):
            try:
                spans += placed_spans(
                    file_spans(clip.path),
                    clip.start,
                    clip.offset,
                    clip.duration,
                )
            except Exception as e:
                logging.warning(f"Could not hear where the vocal sings: {e}")
        if not spans:
            return None
        return min(s for s, _e in spans), max(e for _s, e in spans)

    @staticmethod
    def _harmony_fits(harmony, plan, bpm):
        return (
            harmony is not None
            and harmony.composition is not None
            and plan is None
            and abs(harmony.bpm - bpm) < 1e-6
        )

    @staticmethod
    def _held_to(pm, end_s):
        marker = pretty_midi.Instrument(program=0, name=REMIX_END_NAME)
        marker.control_changes.append(
            pretty_midi.ControlChange(REMIX_END_CONTROL, 0, float(end_s))
        )
        pm.instruments.append(marker)
        return pm

    def remix_over_vocals(self, clip_id, choice=None, plan=None):
        from korshmer.audio_processing.remix_structure import (
            RemixChoice,
            plan_summary,
        )
        from korshmer.midi_generation.song_match import has_vocal_lead

        arranger = self._editor()
        if arranger is None:
            return None
        choice = choice or RemixChoice()
        bpm = self._current_bpm()
        pm = self._editor_midi()
        if pm is None:
            pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        publish(Event.STATUS_UPDATE, text="Remix: listening to the vocal...")
        pm = self._follow_sung_vocals(pm, arranger)
        if not getattr(choice, "new_tune", False):
            pm = with_heard_music(
                pm,
                arranger.model.clips,
                bpm,
                self._editor_grid_offset(),
                getattr(choice, "heard", None),
            )
        if not has_vocal_lead(pm):
            publish(Event.STATUS_UPDATE, text=REMIX_NO_MELODY)
            QMessageBox.information(self, REMIX_TITLE, REMIX_NO_MELODY)
            return None
        harmony = getattr(choice, "harmony", None)
        if harmony is not None:
            root, scale = harmony.root, harmony.scale
        else:
            root, scale = self._detected_key(pm)
        if plan is not None:
            pm = self._held_to(pm, plan.end_s)
        voiced = self._voiced_edges(arranger.model.clips)
        if voiced is not None:
            pm = self._held_to(pm, voiced[1])
        options = self._remix_options(
            choice,
            plan,
            root,
            scale,
            bpm,
            len(arranger.model.tracks),
            self._editor_grid_offset(),
            voiced,
        )
        try:
            if self._harmony_fits(harmony, plan, bpm):
                composition = harmony.composition
                options = replace(
                    harmony.options, existing_tracks=options.existing_tracks
                )
            else:
                composition = compose_backing(options, pm)
        except Exception as e:
            logging.exception("Remix failed")
            publish(Event.STATUS_UPDATE, text="Remix failed")
            QMessageBox.critical(self, REMIX_TITLE, f"Remix failed:\n{e}")
            return None
        composition.tracks = [
            t for t in composition.tracks if t.name != REMIX_END_NAME
        ]
        instruments = self._load_composition(
            arranger, composition, options, False, REMIX_TITLE
        )
        if not instruments:
            return None
        extras = [
            text
            for text in (
                "new chords around the tuned vocal" if choice.new_tune else "",
                "a lead melody answers it" if choice.lead else "",
                plan_summary(plan),
            )
            if text
        ]
        bedded = bool(beds_of(arranger.model.clips))
        old = "plays softly under them" if bedded else "is muted"
        publish(
            Event.STATUS_UPDATE,
            text=(
                f"Remixed in {composition.style} at {root} {scale}, "
                f"{bpm:.0f} BPM: {len(instruments)} new tracks follow the "
                f"vocal and the old backing {old}"
                + "".join(f"; {text}" for text in extras)
            ),
        )
        return composition

    def run_midi_generator(self):
        try:
            from korshmer.midi_generation import ComposeOptions, compose
        except ImportError as e:
            QMessageBox.warning(
                self, GENERATOR_TITLE, f"Generation engine unavailable: {e}"
            )
            return

        arranger = self._editor()
        if arranger is None:
            return
        pm = self._follow_sung_vocals(self._editor_midi(), arranger)
        root, scale = self._resolve_key(pm)
        bpm = self._current_bpm()
        mode = self.combo_gen_mode.currentText()
        replace = self.chk_gen_replace.isChecked() and mode == "New song"
        options = ComposeOptions(
            root=root,
            scale=scale,
            bpm=bpm,
            bars=self.spin_gen_bars.value(),
            style=self.combo_gen_style.currentText(),
            mood=self.combo_gen_mood.currentText(),
            seed=self._generator_seed(),
            roles=self._generator_roles(),
            mode=mode,
            existing_tracks=0 if replace else len(arranger.model.tracks),
            grid_offset=self._editor_grid_offset(),
        )
        publish(
            Event.STATUS_UPDATE,
            text=(
                f"Layering over the editor in {root} {scale} "
                f"at {bpm:.0f} BPM..."
                if mode == LAYER_MODE
                else f"Generating {options.minutes:g} min in {root} {scale} "
                f"at {bpm:.0f} BPM..."
            ),
        )
        try:
            composition = compose(options, existing=pm)
        except ValueError as e:
            publish(Event.STATUS_UPDATE, text="MIDI Generator needs a setting")
            QMessageBox.warning(self, GENERATOR_TITLE, str(e))
            return
        except Exception as e:
            logging.exception("MIDI Generator failed")
            publish(Event.STATUS_UPDATE, text="MIDI Generator failed")
            QMessageBox.critical(
                self, GENERATOR_TITLE, f"Generation failed:\n{e}"
            )
            return

        instruments = self._load_composition(
            arranger, composition, options, replace, GENERATOR_TITLE
        )
        if not instruments:
            return
        parts = ""
        if mode == LAYER_MODE:
            parts = " | " + ", ".join(
                f"{s.name} {s.bars}" for s in composition.sections
            )
        publish(
            Event.STATUS_UPDATE,
            text=(
                f"Generated {len(instruments)} tracks, "
                f"{composition.total_bars} bars "
                f"(seed {self._generator_seed_label(composition.seed)})"
                f"{parts}"
            ),
        )

    def _song_exports_folder(self):
        vm = getattr(getattr(self, "arranger", None), "vm", None)
        if vm is not None and getattr(vm, "song_folder", None):
            return vm.song_subfolder("Exports")
        export_dir = os.path.join(DATA_DIR, "Exports")
        os.makedirs(export_dir, exist_ok=True)
        return export_dir

    def export_editor_mix_action(self):
        arranger = self._editor()
        if arranger is None:
            return
        pm, clips, names, chosen = arranger.mix_content()
        notes_count = sum(len(i.notes) for i in pm.instruments)
        if notes_count == 0 and not clips:
            QMessageBox.information(
                self,
                "Export Mix",
                MIX_CHOICE_SILENT
                if chosen
                else "The editor is empty, nothing to export.",
            )
            return
        if notes_count > 0 and not os.path.exists(SF3_PATH):
            QMessageBox.warning(
                self,
                "Missing SoundFont",
                f"MIDI lanes need 'soundfont.sf3' in:\n{FLUID_DIR}\n"
                "Only audio clips will be exported.",
            )

        export_dir = self._song_exports_folder()
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            MIX_CHOICE_TITLE if chosen else "Export Editor Mix",
            mix_file_path(export_dir, names),
            "WAV Audio (*.wav)",
        )
        if not save_path:
            return
        if reject_unsafe_path(self, save_path):
            return
        if not save_path.lower().endswith(".wav"):
            save_path += ".wav"

        def on_done(path):
            publish(Event.STATUS_UPDATE, text="Export complete")
            QMessageBox.information(
                self, "Export Mix", f"Mix exported to:\n{path}"
            )

        def on_fail(err):
            publish(Event.STATUS_UPDATE, text="Export failed")
            QMessageBox.critical(self, "Export Mix", f"Export failed:\n{err}")

        publish(Event.STATUS_UPDATE, text="Exporting editor mix...")
        self._render_editor_mix(pm, clips, save_path, on_done, on_fail)

    def _render_editor_mix(self, pm, clips, save_path, on_done, on_fail):
        from korshmer.audio_processors import render_editor_mix
        from korshmer.workers.midi_preview import MidiPreviewThread

        export_dir = os.path.dirname(save_path)
        bpm = self._current_bpm()
        temp_mid = os.path.join(export_dir, "_editor_export.mid")
        if pm is None:
            pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        pm.write(temp_mid)
        publish(Event.CONVERT_BUTTON_STATE, enabled=False)

        thread = getattr(self, "export_thread", None)
        if thread is not None and thread.isRunning():
            thread.stop()
            thread.wait()

        self.export_thread = MidiPreviewThread(
            temp_mid,
            FLUID_DIR,
            SF3_PATH,
            save_path,
            bpm=bpm,
            render_func=partial(render_editor_mix, clips=clips),
        )

        def done(path):
            publish(Event.CONVERT_BUTTON_STATE, enabled=True)
            publish(Event.OUTPUT_VIEW_REFRESH, output_dir=export_dir)
            on_done(path)

        def failed(err):
            publish(Event.CONVERT_BUTTON_STATE, enabled=True)
            on_fail(err)

        self.export_thread.preview_ready.connect(done)
        self.export_thread.preview_failed.connect(failed)
        self.export_thread.start()

    def master_editor_music(self):
        from korshmer.audio_processing.smart_mastering import FINISHED_RECORDS
        from korshmer.audio_processors import process_smart_mastering_file

        arranger = self._editor()
        if arranger is None:
            return None
        records = getattr(arranger, "music_from_records", False)
        pm = self._editor_midi()
        clips = arranger.get_audio_clips()
        finished = getattr(arranger, "finished_clip_id", None)
        if isinstance(finished, int):
            pm = None
            clips = [c for c in arranger.get_all_clips() if c["id"] == finished]
        notes = sum(len(i.notes) for i in pm.instruments) if pm else 0
        if notes == 0 and not clips:
            return None
        name = f"Music_{time.strftime('%Y%m%d_%H%M%S')}.wav"
        save_path = os.path.join(self._song_exports_folder(), name)

        def on_done(path):
            self._run_action(
                process_smart_mastering_file,
                path,
                success_msg=MUSIC_READY,
                is_audio=True,
                progress_label="Mastering",
                **(FINISHED_RECORDS if records is True else {}),
            )

        def on_fail(err):
            publish(Event.STATUS_UPDATE, text=f"{MUSIC_NO_FILE}: {err}")

        publish(Event.STATUS_UPDATE, text=MUSIC_RENDERING)
        self._render_editor_mix(pm, clips, save_path, on_done, on_fail)
        return save_path

    def export_music_clip_action(self):
        from korshmer.video.music_clip import export_music_clip
        from korshmer.workers.base import CallableWorker

        arranger = self._editor()
        if arranger is None:
            return
        pm = self._editor_midi()
        notes_count = (
            sum(len(i.notes) for i in pm.instruments) if pm is not None else 0
        )
        clips = arranger.get_audio_clips()
        if notes_count == 0 and not clips:
            QMessageBox.information(
                self, "Export Clip", "The editor has no notes to show."
            )
            return
        if notes_count > 0 and not os.path.exists(SF3_PATH):
            QMessageBox.warning(
                self,
                "Missing SoundFont",
                f"The clip needs 'soundfont.sf3' in:\n{FLUID_DIR}",
            )
            return
        if shutil.which("ffmpeg") is None:
            QMessageBox.warning(
                self,
                "Missing ffmpeg",
                "Install ffmpeg to export a music clip.",
            )
            return

        export_dir = self._song_exports_folder()
        default_name = f"MusicClip_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Music Clip",
            os.path.join(export_dir, default_name),
            "MP4 Video (*.mp4)",
        )
        if not save_path:
            return
        if reject_unsafe_path(self, save_path):
            return
        if not save_path.lower().endswith(".mp4"):
            save_path += ".mp4"

        bpm = float(arranger.piano_roll.tempo)
        temp_mid = os.path.join(export_dir, "_clip_export.mid")
        if pm is None:
            pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        pm.write(temp_mid)

        publish(Event.STATUS_UPDATE, text="Exporting music clip...")
        publish(Event.CONVERT_BUTTON_STATE, enabled=False)

        thread = getattr(self, "clip_thread", None)
        if thread is not None and thread.isRunning():
            thread.stop()
            thread.wait()

        worker = CallableWorker(
            lambda: export_music_clip(
                temp_mid,
                save_path,
                FLUID_DIR,
                SF3_PATH,
                bpm=bpm,
                clips=clips,
                title=os.path.splitext(os.path.basename(save_path))[0],
                stop_callback=lambda: not worker.is_running,
                progress_callback=worker.report_progress,
            )
        )
        self.clip_thread = worker

        def on_progress(percent, text):
            publish(Event.STATUS_UPDATE, text=f"Music clip: {text}")

        def on_done(path):
            publish(Event.CONVERT_BUTTON_STATE, enabled=True)
            publish(Event.OUTPUT_VIEW_REFRESH, output_dir=export_dir)
            publish(Event.STATUS_UPDATE, text="Clip export complete")
            QMessageBox.information(
                self,
                "Export Clip",
                f"Clip exported to:\n{path}\n"
                "The mastered WAV was saved next to it.",
            )

        def on_fail(err):
            publish(Event.CONVERT_BUTTON_STATE, enabled=True)
            publish(Event.STATUS_UPDATE, text="Clip export failed")
            if err != "Cancelled":
                QMessageBox.critical(
                    self, "Export Clip", f"Export failed:\n{err}"
                )

        worker.progress_signal.connect(on_progress)
        worker.finished_signal.connect(on_done)
        worker.error_signal.connect(on_fail)
        worker.start()
