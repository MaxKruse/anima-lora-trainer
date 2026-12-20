"""Backend-owned training presets (0.13).

Presets move from WebView localStorage to `<data base>/presets.json`:
GET returns the list, PUT replaces it (validated, atomic). The frontend
migrates whatever it finds in localStorage once, on first load. The
data base is the config file's directory (settings.config_base); a dev
run without any config location keeps its presets in the repo root
(gitignored).
"""

import json
from pathlib import Path

from app.backend import config, settings
from scripts.util import write_json

SCHEMA_VERSION = 1


class PresetsError(Exception):
    """Invalid preset content; the message is user-facing (mapped to 400)."""


def presets_path() -> Path:
    base = settings.config_base()
    if base is None:
        return config.PROJECT_ROOT / "presets.json"
    return base / "presets.json"


def load_presets() -> list[dict]:
    """The stored preset list; a missing or corrupt file reads as empty
    (the frontend migration then starts from scratch, never crashes).
    A file without ``schema_version`` is read as version 1; unknown extra
    fields are ignored."""
    try:
        raw = json.loads(presets_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    presets = raw.get("presets") if isinstance(raw, dict) else None
    if not isinstance(presets, list):
        return []
    return [p for p in presets if isinstance(p, dict)]


def save_presets(presets: list[dict]) -> list[dict]:
    """Validate names and replace the stored list atomically; returns
    what was saved."""
    names: set[str] = set()
    for preset in presets:
        name = preset.get("name")
        if not isinstance(name, str) or not name.strip():
            raise PresetsError("preset name must be a non-empty string")
        if name in names:
            raise PresetsError(f"duplicate preset name: {name}")
        names.add(name)
    path = presets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"schema_version": SCHEMA_VERSION, "presets": presets})
    return presets
