"""Small shared helpers used across pipeline scripts."""

import errno
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, TextIO

_DISK_FULL_MESSAGE_SHAPES = (
    "no space left on device",
    "not enough space",
    "disk full",
    "disk quota exceeded",
    "there is not enough space on the disk",
    "error_disk_full",
)
_REPLACE_ATTEMPTS = 5
_REPLACE_RETRY_SECONDS = 0.01


def is_disk_full_error(exc: BaseException) -> bool:
    """True for ENOSPC, Windows ERROR_DISK_FULL (112), or disk-full text."""
    if isinstance(exc, OSError):
        if getattr(exc, "errno", None) == errno.ENOSPC:
            return True
        if getattr(exc, "winerror", None) == 112:
            return True
    text = str(exc).lower()
    return any(shape in text for shape in _DISK_FULL_MESSAGE_SHAPES)


def report_disk_full(exc: BaseException) -> bool:
    """Print a concise disk-full line for CLI mains; True when handled."""
    if not is_disk_full_error(exc):
        return False
    print(f"error: disk full - free space and retry ({exc})", file=sys.stderr)
    return True


def _replace_with_retry(tmp: Path, path: Path) -> None:
    """Replace *path* with *tmp*, retrying transient Windows sharing errors."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_RETRY_SECONDS)


@contextmanager
def atomic_temp(path: Path, suffix: str = ".tmp") -> Iterator[Path]:
    """Yield a unique hidden sibling temp path; remove it if the block fails.

    The caller writes the temp file and os.replace()s it onto *path*. A
    successful replace removes the temp name; any failure leaves the
    target untouched and this context manager unlinks the leftover.
    """
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}{suffix}")
    try:
        yield tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def atomic_open(
    path: Path, *, newline: str | None = None, encoding: str = "utf-8"
) -> Iterator[TextIO]:
    """Stream text into a temp sibling and replace *path* on success."""
    path = Path(path)
    with atomic_temp(path) as tmp:
        with tmp.open("w", newline=newline, encoding=encoding) as handle:
            yield handle
        _replace_with_retry(tmp, path)


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write *data* as indented JSON to *path*.

    Writes to a hidden sibling temp file first, then renames over the
    target so readers never observe a partially written file; a failed
    write removes the temp file and leaves any existing target intact.
    """
    with atomic_temp(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        _replace_with_retry(tmp, path)
