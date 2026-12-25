import ast
import re
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]


def _dependencies(text):
    if tomllib is not None:
        return tomllib.loads(text)["project"]["dependencies"]
    project = re.search(r"^\[project\]\s*$(.*?)(?=^\[)", text, re.M | re.S)
    found = re.search(
        r"^dependencies\s*=\s*(\[.*?\])", project.group(1), re.M | re.S
    )
    return ast.literal_eval(found.group(1))


def runtime_requirements(pyproject):
    text = Path(pyproject).read_text(encoding="utf-8")
    names = []
    for entry in _dependencies(text):
        requirement = entry.split(";")[0].strip()
        if "@" in requirement:
            continue
        names.append(entry.strip())
    return names


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else ROOT / "pyproject.toml"
    for line in runtime_requirements(target):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
