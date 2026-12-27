import os
import sys
from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path

from korshmer.constants import BASE_DIR

READY_FILE = "ready.txt"
PYTHON_LIBRARY = BASE_DIR / "pylib"
BUILT = "built"
CHECK_FOLDER_VARIABLE = "KORSHMER_GPU_CHECK_FOLDER"
PARTS = {
    "torch": ("torch", "torchgen", "functorch"),
    "onnx": ("onnxruntime",),
}


_in_use: set[str] = set()


class GpuFinder:
    def __init__(self, packages, folder):
        self.packages = packages
        self.folder = str(folder)

    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] not in self.packages:
            return None
        return PathFinder.find_spec(name, path or [self.folder], target)


def gpu_folder():
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) / "korshmer" if base else Path.home() / ".korshmer"
    return root / "gpu"


def installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def part_folder(part):
    version = installed_version(PARTS[part][0]) or BUILT
    python = f"py{sys.version_info[0]}{sys.version_info[1]}"
    return gpu_folder() / f"{python}-{part}-{version.split('+')[0]}"


def is_ready(folder):
    return (folder / READY_FILE).is_file()


def _use(part, folder):
    packages = PARTS[part]
    if part in _in_use:
        return True
    if packages[0] in sys.modules:
        return False
    sys.meta_path.insert(0, GpuFinder(packages, folder))
    library = str(PYTHON_LIBRARY)
    if PYTHON_LIBRARY.is_dir() and library not in sys.path:
        sys.path.append(library)
    _in_use.add(part)
    return True


def waiting_parts():
    return [
        part
        for part in PARTS
        if part not in _in_use and is_ready(part_folder(part))
    ]


def activate():
    checked = os.environ.get(CHECK_FOLDER_VARIABLE)
    if checked:
        folder = Path(checked)
        return [p for p in PARTS if f"-{p}-" in folder.name and _use(p, folder)]
    return [
        part
        for part in PARTS
        if is_ready(part_folder(part)) and _use(part, part_folder(part))
    ]
