"""Small shared helpers used across pipeline scripts."""

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write *data* as indented JSON to *path*.

    Writes to a sibling .tmp file first, then renames over the target
    so readers never observe a partially written file.
    """
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)
