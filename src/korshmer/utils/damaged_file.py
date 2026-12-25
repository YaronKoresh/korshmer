from __future__ import annotations

import logging
import os
from pathlib import Path

DAMAGED_SUFFIX = ".damaged"


def keep_damaged_file(path: Path) -> Path | None:
    path = Path(path)
    kept = path.with_name(path.name + DAMAGED_SUFFIX)
    number = 2
    while kept.exists():
        kept = path.with_name(f"{path.name}{DAMAGED_SUFFIX}{number}")
        number += 1
    try:
        os.replace(path, kept)
    except OSError as e:
        logging.error(f"Could not keep the damaged file {path}: {e}")
        return None
    logging.warning(f"The damaged file {path} is kept as {kept}")
    return kept
