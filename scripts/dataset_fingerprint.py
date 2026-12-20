"""Lightweight fingerprint for training inputs used by validation."""

import hashlib
import stat
from pathlib import Path

# (relative POSIX path, size, mtime_ns) for one file under img/.
FileEntry = tuple[str, int, int]


def img_tree_scan(img_dir: Path) -> tuple[list[FileEntry], float]:
    """One walk of img_dir: fingerprint entries plus the newest mtime.

    Tracks every visited file and directory so the dataset scanner can
    report last activity without walking the tree a second time.
    """
    entries: list[FileEntry] = []
    try:
        newest = img_dir.stat().st_mtime
    except OSError:
        return [], 0.0
    for path in img_dir.rglob("*"):
        try:
            info = path.stat()
        except OSError:
            continue
        if info.st_mtime > newest:
            newest = info.st_mtime
        if not stat.S_ISREG(info.st_mode):
            continue
        entries.append(
            (path.relative_to(img_dir).as_posix(), info.st_size, info.st_mtime_ns)
        )
    entries.sort(key=lambda entry: entry[0])
    return entries, newest


def img_tree_entries(img_dir: Path) -> list[FileEntry]:
    """Stat every file under img_dir once, sorted by relative path."""
    return img_tree_scan(img_dir)[0]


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
