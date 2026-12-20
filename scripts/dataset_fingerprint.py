"""Lightweight fingerprint for training inputs used by validation."""

import hashlib
from pathlib import Path

# (relative POSIX path, size, mtime_ns) for one file under img/.
FileEntry = tuple[str, int, int]


def img_tree_entries(img_dir: Path) -> list[FileEntry]:
    """Stat every file under img_dir once, sorted by relative path."""
    entries: list[FileEntry] = []
    for path in img_dir.rglob("*"):
        if not path.is_file():
            continue
        stat = path.stat()
        entries.append(
            (path.relative_to(img_dir).as_posix(), stat.st_size, stat.st_mtime_ns)
        )
    entries.sort(key=lambda entry: entry[0])
    return entries


def fingerprint_entries(entries: list[FileEntry]) -> str:
    """Hash (relative path, size, mtime_ns) entries in tree order."""
    digest = hashlib.sha256()
    for relative, size, mtime_ns in entries:
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(mtime_ns).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def dataset_fingerprint(img_dir: Path) -> str:
    """Fingerprint training files by relative path, size, and mtime.

    Metadata keeps polling cheap while still detecting image replacement,
    caption edits, additions, and removals during normal app workflows.
    """
    if not img_dir.is_dir():
        return ""
    return fingerprint_entries(img_tree_entries(img_dir))
