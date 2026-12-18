"""Lightweight fingerprint for training inputs used by validation."""

import hashlib
from pathlib import Path


def dataset_fingerprint(img_dir: Path) -> str:
    """Fingerprint training files by relative path, size, and mtime.

    Metadata keeps polling cheap while still detecting image replacement,
    caption edits, additions, and removals during normal app workflows.
    """
    if not img_dir.is_dir():
        return ""
    digest = hashlib.sha256()
    files = sorted(
        (path for path in img_dir.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(img_dir).as_posix(),
    )
    for path in files:
        stat = path.stat()
        relative = path.relative_to(img_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()
