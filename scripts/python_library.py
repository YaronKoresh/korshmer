import shutil
import sys
import sysconfig
from importlib.util import find_spec
from pathlib import Path

LIBRARY_FOLDER = "pylib"
LEFT_OUT = (
    "__pycache__",
    "dist-packages",
    "ensurepip",
    "idlelib",
    "lib-dynload",
    "lib2to3",
    "site-packages",
    "test",
    "tests",
    "tkinter",
    "turtledemo",
    "venv",
)
SINGLE_FILES = ("typing_extensions",)


def extension_files():
    windows = Path(sys.base_prefix) / "DLLs"
    if windows.is_dir():
        return sorted(windows.glob("*.pyd"))
    built = sysconfig.get_config_var("DESTSHARED")
    return sorted(Path(built).glob("*.so")) if built else []


def add_python_library(folder):
    target = Path(folder) / LIBRARY_FOLDER
    if target.exists():
        shutil.rmtree(target)
    source = sysconfig.get_path("stdlib")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*LEFT_OUT))
    for file in extension_files():
        shutil.copy2(file, target)
    for name in SINGLE_FILES:
        shutil.copy2(find_spec(name).origin, target)
    return target


if __name__ == "__main__":
    print(f"Python library: {add_python_library(sys.argv[1])}")
