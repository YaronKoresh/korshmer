import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

from korshmer.constants import INPUT_LIST_FILE
from korshmer.exceptions import InvalidFileError
from korshmer.utils.damaged_file import keep_damaged_file
from korshmer.utils.filesystem import MIDI_EXTENSIONS, sanitize_path

INTERNAL_OUTPUT_NAMES = frozenset(
    {
        "logs",
        "temp_preview.wav",
        "tempo_aligned",
        "plugins",
        "analytics",
        "assets",
        "backups",
        "imports",
        "projects",
        "snapshots",
        "templates",
    }
)
FRIENDLY_OUTPUT_NAMES = {
    "Processed_MIDI": "Edited MIDI",
    "exports": "Exported files",
    "Processed_Audio": "Edited audio",
    "Stems": "Separated instruments",
    "MIDI": "MIDI files",
    "music_only.wav": "Song without the talking",
}
WORKING_FILE_NAMES = frozenset(
    {
        "editor_temp.mid",
        "editor_preview.wav",
        "full_mix_temp.mid",
        "full_mix_preview.wav",
        "temp_preview.wav",
        "temp_spectrum.png",
        "temp_trimmed.wav",
        "stems_session.json",
    }
)
WORKING_FILE_PREFIXES = ("~", ".")
WORKING_FILE_ENDINGS = (".tmp", ".temp", ".part", ".bak", ".lock", ".log")
WORKING_FILE_MARKS = (".temp.", ".tmp.", ".damaged")
RUN_FOLDER_RE = re.compile(
    r"^(\d{4})_(\d{2})_(\d{2})__(\d{2})_(\d{2})_(\d{2})(?:__\d+)?$"
)


class FileManagementService:
    VALID_AUDIO_EXTENSIONS = (
        ".mp3",
        ".wav",
        ".flac",
        ".ogg",
        ".oga",
        ".opus",
        ".aiff",
        ".aif",
        ".au",
        ".m4a",
        ".aac",
    )
    VALID_MIDI_EXTENSIONS = MIDI_EXTENSIONS
    VALID_EXTENSIONS = VALID_AUDIO_EXTENSIONS + VALID_MIDI_EXTENSIONS

    @staticmethod
    def format_size(size):
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.2f} {unit}"
            size /= 1024
        return f"{size:.2f} PB"

    @staticmethod
    def get_path_size(path):
        total_size = 0
        try:
            if os.path.isfile(path):
                return os.path.getsize(path)
            elif os.path.isdir(path):
                for dirpath, _, filenames in os.walk(path):
                    for f in filenames:
                        fp = os.path.join(dirpath, f)
                        if not os.path.islink(fp):
                            total_size += os.path.getsize(fp)
            return total_size
        except OSError as e:
            logging.debug(f"Could not get path size: {e}")
            return 0

    @staticmethod
    def save_file_list(paths):
        try:
            tmp = Path(str(INPUT_LIST_FILE) + ".tmp")
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(paths, f)
                os.replace(tmp, INPUT_LIST_FILE)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        except OSError as e:
            logging.warning(f"Failed to save file list: {e}")

    @staticmethod
    def load_file_list():
        if os.path.exists(INPUT_LIST_FILE):
            try:
                with open(INPUT_LIST_FILE, encoding="utf-8") as f:
                    paths = json.load(f)
                if not isinstance(paths, list):
                    raise ValueError("the file list must be a list")
                result = []
                for p in paths:
                    try:
                        sanitize_path(p)
                    except (InvalidFileError, TypeError) as e:
                        logging.warning(f"Skipping unsafe saved path: {e}")
                        continue
                    if os.path.exists(p):
                        result.append(p)
                return result
            except OSError as e:
                logging.warning(f"Could not load file list: {e}")
            except ValueError as e:
                logging.warning(f"Could not load file list: {e}")
                keep_damaged_file(Path(INPUT_LIST_FILE))
        return []

    @staticmethod
    def resolve_path(path):
        sanitize_path(path)
        return str(Path(path).resolve())

    @staticmethod
    def is_valid_audio(path):
        return path.lower().endswith(
            FileManagementService.VALID_AUDIO_EXTENSIONS
        )

    @staticmethod
    def is_valid_midi(path):
        return path.lower().endswith(
            FileManagementService.VALID_MIDI_EXTENSIONS
        )

    @staticmethod
    def is_valid_file(path):
        return path.lower().endswith(FileManagementService.VALID_EXTENSIONS)

    @staticmethod
    def is_working_file(name):
        name = str(name).lower()
        return (
            name in WORKING_FILE_NAMES
            or name.startswith(WORKING_FILE_PREFIXES)
            or name.endswith(WORKING_FILE_ENDINGS)
            or any(mark in name for mark in WORKING_FILE_MARKS)
        )

    @staticmethod
    def display_name(name):
        name = str(name)
        if name in FRIENDLY_OUTPUT_NAMES:
            return FRIENDLY_OUTPUT_NAMES[name]
        stamp = RUN_FOLDER_RE.match(name)
        if stamp is None:
            return name
        try:
            made = datetime(*(int(part) for part in stamp.groups()))
        except ValueError:
            return name
        return made.strftime("%d %b %Y, %H:%M")

    @staticmethod
    def list_output_files(directory, skip_names=None):
        if skip_names is None:
            skip_names = INTERNAL_OUTPUT_NAMES
        try:
            items = os.listdir(directory)
            items.sort(
                key=lambda x: os.path.getmtime(os.path.join(directory, x)),
                reverse=True,
            )
            result = []
            for name in items:
                full_path = str(Path(os.path.join(directory, name)).resolve())
                if os.path.isdir(full_path) and name in skip_names:
                    continue
                if name.startswith(".") or name.startswith("_"):
                    continue
                if FileManagementService.is_working_file(name):
                    continue
                if name in skip_names:
                    continue
                if os.path.isdir(full_path) or name.endswith(
                    (*MIDI_EXTENSIONS, ".wav", ".mp3", ".png", ".jpg", ".txt")
                ):
                    result.append((name, full_path))
            return result
        except (RuntimeError, AttributeError, OSError) as e:
            logging.debug(f"Could not list output files: {e}")
            return []

    @staticmethod
    def get_file_stats(path):
        try:
            stats = os.stat(path)
            from datetime import datetime

            return {
                "size": FileManagementService.get_path_size(path),
                "size_formatted": FileManagementService.format_size(
                    FileManagementService.get_path_size(path)
                ),
                "created": datetime.fromtimestamp(stats.st_ctime).strftime(
                    "%d/%m/%Y %H:%M"
                ),
                "modified": datetime.fromtimestamp(stats.st_mtime).strftime(
                    "%d/%m/%Y %H:%M"
                ),
                "is_dir": os.path.isdir(path),
                "basename": os.path.basename(path),
            }
        except OSError:
            return None

    @staticmethod
    def find_source_for_comparison(midi_path, source_paths):
        from korshmer.audio_processing.stem_session import StemSession

        midi_path = os.path.abspath(midi_path)
        session = StemSession.find(os.path.dirname(midi_path))
        cut_source = session.cut_source_path() if session else None
        if cut_source and midi_path in {
            os.path.abspath(path) for path in session.midi_files
        }:
            return cut_source
        base_name = os.path.basename(midi_path)
        for path in source_paths:
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem in base_name:
                return path
        return None
