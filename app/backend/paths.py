"""Dataset path helpers shared by the Studio API routers."""

import re
from pathlib import Path

from fastapi import HTTPException

from app.backend import config

_DATASET_NAME_DRIVE = re.compile(r"^[A-Za-z]:")


def check_dataset_name(name: str) -> None:
    """Reject dataset names that could escape DATASETS_DIR (400).

    '.'/'..' climb out of the datasets root; separators and drive-letter
    prefixes point somewhere else entirely. Every API route accepting a
    dataset name - path, query, or JSON body - runs this before building a
    filesystem path (ds.safe_dataset_path roots at DATASETS_DIR / name
    unchecked). Existing folder names are accepted as-is; only the download
    flow restricts the charset for new folders.
    """
    if (
        name in (".", "..")
        or "/" in name
        or "\\" in name
        or _DATASET_NAME_DRIVE.match(name)
    ):
        raise HTTPException(400, "invalid dataset name")


def dataset_dir(name: str) -> Path:
    """Existing dataset folder, or 404 after the traversal guard."""
    check_dataset_name(name)
    path = config.DATASETS_DIR / name
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="dataset not found")
    return path
