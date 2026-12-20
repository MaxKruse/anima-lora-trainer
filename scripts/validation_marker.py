"""Single source of truth for validation marker staleness.

The marker lives at ``<dataset>/out/.validation.json`` and records the
absolute resolved img path and the dataset fingerprint. This module compares
it with the current dataset folder without importing PIL or torch, so the
backend scanner and the training gate agree on what is stale.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.constants import VALIDATION_MARKER
from scripts.dataset_fingerprint import dataset_fingerprint

MISSING = "missing"
MOVED = "moved"
CHANGED = "changed"
UNREADABLE = "unreadable"
INVALID = "invalid"

_REQUIRED_FIELDS = ("dataset", "fingerprint")


@dataclass(frozen=True)
class ValidationState:
    """Structured marker state; reason is None only when valid."""

    valid: bool
    stale: bool
    reason: str | None
    marker: dict[str, Any] | None


def _comparable(path: str | os.PathLike[str]) -> str:
    """Resolved POSIX form normalized for case-insensitive Windows paths."""
    resolved = Path(path).resolve()
    return os.path.normcase(str(resolved)).replace("\\", "/")


def _marker_path(dataset_dir: str | Path) -> Path:
    return Path(dataset_dir).resolve() / "out" / VALIDATION_MARKER


def _read_marker(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Return (marker, reason) with reason set when the marker is unusable.

    Unparsable JSON is "unreadable"; a non-object or a marker missing the
    dataset path or fingerprint (including legacy markers written before
    fingerprinting) is "invalid". The readable dict is kept when it is an
    object, so the UI can still explain a legacy marker.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, UNREADABLE
    if not isinstance(data, dict):
        return None, INVALID
    for key in _REQUIRED_FIELDS:
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            return data, INVALID
    return data, None


def validation_state(
    dataset_dir: str | Path,
    fingerprint: str | None = None,
) -> ValidationState:
    """Read ``<dataset>/out/.validation.json`` and compare it to the dataset.

    Order: missing marker (not validated), unreadable/invalid marker, path
    moved, fingerprint changed, otherwise valid. Callers that already
    walked img/ can pass the current ``fingerprint`` to skip a second walk.
    """
    marker_path = _marker_path(dataset_dir)
    if not marker_path.is_file():
        return ValidationState(False, False, MISSING, None)
    marker, reason = _read_marker(marker_path)
    if reason is not None:
        return ValidationState(False, True, reason, marker)
    current_img = Path(dataset_dir).resolve() / "img"
    if _comparable(marker["dataset"]) != _comparable(current_img):
        return ValidationState(False, True, MOVED, marker)
    current = dataset_fingerprint(current_img) if fingerprint is None else fingerprint
    if marker["fingerprint"] != current:
        return ValidationState(False, True, CHANGED, marker)
    return ValidationState(True, False, None, marker)
