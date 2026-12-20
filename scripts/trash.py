"""Trash-backed deletes: restore-safe moves instead of unlinking.

The Studio backend and the prep CLIs route destructive deletes through
here (docs/adr/0004-data-safety.md): every batch lands under a `.trash/`
folder with a manifest, so nothing the app deletes is unrecoverable while
the trash still exists. The Windows Recycle Bin was rejected because it
needs a shell API per volume, cannot be tested headless, and silently
fails for paths outside the user profile.

Batch layout::

    <trash root>/batch-<YYYYmmdd-HHMMSS>-<hex6>/
        manifest.json   {"created": <epoch>, "base": <rel>, "entries": [...]}
        <original relative paths preserved>

Entries keep their path relative to the directory they came from (the
batch base), and `base` is stored relative to the trash root's parent -
so a batch restores to the right place even after the dataset (or the
whole tree) moved, as long as trash and data move together. Restore
never overwrites: entries whose target reappeared are reported as
conflicts and stay in the trash.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

TRASH_DIRNAME = ".trash"
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class TrashEntry:
    """One moved item: its original path (posix, relative to the base)."""

    rel: str
    bytes: int
    is_dir: bool


def _tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _discard_partial(path: Path) -> None:
    """Remove a partially moved destination without touching the source."""
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def read_manifest(batch_dir: Path) -> dict | None:
    """The batch manifest, or None when the directory is not a batch."""
    manifest_path = Path(batch_dir) / MANIFEST_NAME
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        return None
    return data


class TrashBatch:
    """Accumulates moves into one restorable batch.

    The batch directory is created lazily on the first add(), so a batch
    that never receives anything leaves nothing behind (finish() raises
    instead of writing an empty manifest).
    """

    def __init__(self, trash_root: Path):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = Path(trash_root) / f"batch-{stamp}-{uuid.uuid4().hex[:6]}"
        self.base: Path | None = None
        self._entries: list[TrashEntry] = []

    def add(self, src: Path, base: Path) -> TrashEntry:
        """Move `src` into the batch at its path relative to `base`."""
        src = Path(src)
        base = Path(base)
        try:
            rel = src.relative_to(base)
        except ValueError:
            raise ValueError(f"{src} is not inside {base}") from None
        if self.base is None:
            self.base = base
        elif self.base != base:
            raise ValueError("one trash batch takes one base directory")
        dst = self.dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        existed = dst.exists()
        try:
            shutil.move(str(src), str(dst))
        except BaseException:
            if not existed:
                _discard_partial(dst)
            raise
        entry = TrashEntry(rel.as_posix(), _tree_bytes(dst), dst.is_dir())
        self._entries.append(entry)
        return entry

    @property
    def count(self) -> int:
        return len(self._entries)

    @property
    def bytes(self) -> int:
        return sum(e.bytes for e in self._entries)

    def finish(self) -> Path:
        """Write manifest.json; returns the batch directory."""
        if not self._entries or self.base is None:
            raise ValueError("cannot finish an empty trash batch")
        trash_root = self.dir.parent
        payload = {
            "created": time.time(),
            "base": os.path.relpath(self.base, trash_root.parent).replace(os.sep, "/"),
            "entries": [
                {"rel": e.rel, "bytes": e.bytes, "is_dir": e.is_dir}
                for e in self._entries
            ],
        }
        manifest_path = self.dir / MANIFEST_NAME
        tmp = manifest_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, manifest_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return self.dir


def restore_batch(batch_dir: Path, base: Path | None = None) -> dict:
    """Move every entry of a batch back under `base`.

    `base` defaults to the manifest's base (resolved against the trash
    root's parent). Targets that already exist are conflicts and stay in
    the trash; entries whose source is gone but target present count as
    already restored. A fully restored batch removes itself; a partial
    one stays for the rest.
    """
    batch_dir = Path(batch_dir)
    manifest = read_manifest(batch_dir)
    if manifest is None:
        raise ValueError(f"not a trash batch: {batch_dir}")
    if base is None:
        base = batch_dir.parent.parent / manifest.get("base", ".")
    base = Path(base)
    restored: list[str] = []
    already: list[str] = []
    conflicts: list[str] = []
    missing: list[str] = []
    for entry in manifest["entries"]:
        rel = entry.get("rel")
        if not isinstance(rel, str):
            continue
        src = batch_dir / rel
        dst = base / rel
        if src.exists():
            if dst.exists():
                conflicts.append(rel)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            restored.append(rel)
        elif dst.exists():
            already.append(rel)
        else:
            missing.append(rel)
    removed = False
    if not conflicts and not missing:
        shutil.rmtree(batch_dir, ignore_errors=True)
        removed = not batch_dir.exists()
    return {
        "restored": restored,
        "already": already,
        "conflicts": conflicts,
        "missing": missing,
        "removed": removed,
    }
