"""Per-job log files: every streamed line is tee'd to a size-capped
file under <jobs>/logs/ so the history stays readable after restarts
(0.13). The cap keeps the tail - what failures need: past the cap the
oldest half of the file is dropped at a line boundary and a truncation
marker takes its place.

An unopenable log path (locked file, full disk) degrades to a null
sink: a broken log must never take a training run down with it.
"""

from __future__ import annotations

from pathlib import Path

LOG_CAP_BYTES = 8 * 1024 * 1024  # per job log
TRUNCATION_MARKER = "[... earlier output truncated ...]"


class JobLogWriter:
    """Append-only, size-capped text writer for one job log."""

    def __init__(self, path: Path, cap: int = LOG_CAP_BYTES):
        self.path = Path(path)
        self.cap = cap
        self._size = 0
        self._handle = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self.path, "a", encoding="utf-8", errors="replace")
            self._size = self.path.stat().st_size
        except OSError:
            self._handle = None

    def write(self, line: str) -> None:
        if self._handle is None or not line:
            return
        try:
            self._handle.write(line + "\n")
            self._handle.flush()
            self._size += len(line.encode("utf-8", "replace")) + 1
            if self._size > self.cap:
                self._trim()
        except OSError:
            self._handle = None

    def _trim(self) -> None:
        """Drop the oldest half of the file (line-aligned), keep the tail."""
        try:
            data = self.path.read_bytes()
        except OSError:
            self._handle = None
            return
        half = len(data) // 2
        newline = data.find(b"\n", half)
        cut = half if newline == -1 else newline + 1
        trimmed = (TRUNCATION_MARKER + "\n").encode("utf-8") + data[cut:]
        try:
            self.path.write_bytes(trimmed)
            self._size = len(trimmed)
        except OSError:
            self._handle = None

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except OSError:
                pass
            self._handle = None