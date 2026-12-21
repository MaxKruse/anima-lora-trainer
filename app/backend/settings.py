"""Versioned app settings: the config.json file.

The backend is the single writer of this file at runtime (see
docs/adr/0001-config-ownership.md); the desktop shell reads it read-only
at startup to wire the backend environment. A hand-written config
without `schema_version` is accepted as version 1, keys the app does not
own are preserved verbatim on every write, and every write is atomic.

File location, in order:

1. `ANIMA_CONFIG` - explicit full path (tests, special setups)
2. `ANIMA_DATA_DIR/config.json` - the app data root (the shell sets it)
3. `%LOCALAPPDATA%\\Anima Studio\\config.json` - the shell's data root
4. None - the store falls back to read-only defaults (no writable
   location; e.g. a non-Windows dev box without the variables).
"""

import json
import os
import threading
from pathlib import Path

from scripts.constants import CHARACTER_DEFAULTS, CONCEPT_DEFAULTS, STYLE_DEFAULTS
from scripts.util import write_json

SCHEMA_VERSION = 1

QUERY_MODES = ("auto", "user", "query", "file")
TRAINING_TYPES = ("character", "style", "concept")

# The keys this module owns; anything else in the file is preserved on
# write and never surfaced through the API.
_OWNED = ("dataset_dir", "models_dir", "download", "training", "ui")
_SECTIONS = ("download", "training", "ui")

DEFAULTS = {
    "dataset_dir": None,
    "models_dir": None,
    "download": {
        "rate_limit": 60,
        "max_files": 1000,
        "default_query_mode": "auto",
        "rule34_api_key": None,
        "rule34_user_id": None,
    },
    "training": {
        "default_type": "character",
        "default_batch_size": 4,
        "default_preset": None,
        "default_steps_character": CHARACTER_DEFAULTS["max_steps"],
        "default_steps_style": STYLE_DEFAULTS["max_steps"],
        "default_steps_concept": CONCEPT_DEFAULTS["max_steps"],
    },
    "ui": {"last_dataset": None, "last_page": None},
}

_STEP_KEYS = {
    "character": "default_steps_character",
    "style": "default_steps_style",
    "concept": "default_steps_concept",
}

# Serializes load-modify-write so concurrent PUTs cannot lose updates.
_LOCK = threading.Lock()


class SettingsError(Exception):
    """Invalid settings input; the message is user-facing (mapped to 400)."""


# ── File location ────────────────────────────────────────────────────────


def config_path() -> Path | None:
    explicit = os.environ.get("ANIMA_CONFIG")
    if explicit:
        return Path(explicit)
    data = os.environ.get("ANIMA_DATA_DIR")
    if data:
        return Path(data) / "config.json"
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / "Anima Studio" / "config.json"
    return None


def config_base() -> Path | None:
    """The directory relative stored paths resolve against: the config
    file's dir, or the data dir when the file does not exist yet."""
    path = config_path()
    if path is not None:
        return path.parent
    data = os.environ.get("ANIMA_DATA_DIR")
    return Path(data) if data else None


def resolve_path(value: str | None) -> Path | None:
    """Absolute values pass through; relative ones resolve against the
    config base (same rule the desktop shell applies)."""
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    base = config_base()
    if base is None:
        raise SettingsError("cannot resolve a relative path without a config location")
    return base / path


# ── Validation ───────────────────────────────────────────────────────────


def _check_value(section: str, key: str, value):
    """Type/range-check one setting. Returns (ok, coerced value) or
    (False, error message)."""
    if section == "download":
        if key in ("rate_limit", "max_files"):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                return False, "expected an integer >= 1"
            return True, value
        if key == "default_query_mode":
            if not isinstance(value, str) or value not in QUERY_MODES:
                return False, "expected one of: " + ", ".join(QUERY_MODES)
            return True, value
        if key == "rule34_api_key":
            if value is None:
                return True, None
            if not isinstance(value, str):
                return False, "expected a string or null"
            text = value.strip()
            if not text:
                return True, None
            if (
                len(text) < 16
                or len(text) > 256
                or not text.isascii()
                or not text.isalnum()
            ):
                return False, (
                    "expected the rule34.xxx API key from Account > Options > "
                    "API Access Credentials (letters and digits, 16-256 characters)"
                )
            return True, text
        if key == "rule34_user_id":
            if value is None:
                return True, None
            if not isinstance(value, str):
                return False, "expected a string or null"
            text = value.strip()
            if not text:
                return True, None
            if len(text) > 20 or not text.isascii() or not text.isdigit():
                return False, "expected the numeric rule34.xxx user ID shown next to the API key"
            return True, text
    elif section == "training":
        if key == "default_type":
            if not isinstance(value, str) or value not in TRAINING_TYPES:
                return False, "expected one of: " + ", ".join(TRAINING_TYPES)
            return True, value
        if key == "default_batch_size":
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                return False, "expected an integer >= 1"
            return True, value
        if key in _STEP_KEYS.values():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                return False, "expected an integer >= 1"
            return True, value
        if key == "default_preset":
            if value is None:
                return True, None
            if not isinstance(value, str) or not value.strip():
                return False, "expected a non-empty string or null"
            return True, value.strip()
    elif section == "ui":
        if value is None:
            return True, None
        if not isinstance(value, str):
            return False, "expected a string or null"
        return True, value
    raise SettingsError(f"internal: unknown setting {section}.{key}")


def _clean_section(section: str, stored, problems: list[str]) -> dict:
    """Known-key view of a stored section; malformed values fall back to
    their defaults and are recorded in `problems`."""
    result = dict(DEFAULTS[section])
    if stored is None:
        return result
    if not isinstance(stored, dict):
        problems.append(f"{section}: expected an object")
        return result
    for key in result:
        if key not in stored:
            continue
        ok, out = _check_value(section, key, stored[key])
        if ok:
            result[key] = out
        else:
            problems.append(f"{section}.{key}: {out}")
    return result


def _validate_payload(payload) -> dict:
    """Strict validation for a PUT body: raises SettingsError with a clear
    user-facing message. Returns a normalized copy with known keys only."""
    if not isinstance(payload, dict):
        raise SettingsError("settings update must be a JSON object")
    unknown = sorted(key for key in payload if key not in _OWNED)
    if unknown:
        raise SettingsError("unknown setting(s): " + ", ".join(unknown))
    out: dict = {}
    for key in ("dataset_dir", "models_dir"):
        if key not in payload:
            continue
        value = payload[key]
        if not isinstance(value, str) or not value.strip():
            raise SettingsError(f"{key}: expected a non-empty path")
        out[key] = value.strip()
    for section in _SECTIONS:
        if section not in payload:
            continue
        stored = payload[section]
        if not isinstance(stored, dict):
            raise SettingsError(f"{section}: expected an object")
        unknown = sorted(key for key in stored if key not in DEFAULTS[section])
        if unknown:
            names = ", ".join(f"{section}.{key}" for key in unknown)
            raise SettingsError(f"unknown setting(s): {names}")
        section_out = {}
        for key, value in stored.items():
            ok, coerced = _check_value(section, key, value)
            if not ok:
                raise SettingsError(f"{section}.{key}: {coerced}")
            section_out[key] = coerced
        out[section] = section_out
    return out


# ── Read ─────────────────────────────────────────────────────────────────


def default_base_steps(training_type: str) -> int:
    """Effective bs=4 base step budget for a training type."""
    key = _STEP_KEYS.get(training_type, _STEP_KEYS["character"])
    return int(effective()["training"][key])


def load_raw() -> dict:
    """The file's JSON object; {} when absent, unreadable or not an object."""
    path = config_path()
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _schema_version(raw: dict) -> int:
    value = raw.get("schema_version")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return SCHEMA_VERSION


def effective() -> dict:
    """Defaults filled in with the stored values; malformed stored values
    fall back to their defaults (see problems())."""
    raw = load_raw()
    result: dict = {"schema_version": _schema_version(raw)}
    ignored: list[str] = []
    for key in ("dataset_dir", "models_dir"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            result[key] = value
        else:
            if value is not None:
                ignored.append(f"{key}: expected a non-empty path")
            result[key] = None
    for section in _SECTIONS:
        result[section] = _clean_section(section, raw.get(section), ignored)
    return result


def problems() -> list[str]:
    """Readable issues with the stored file (corrupt JSON, wrongly-typed
    values). Empty when the file is absent or clean."""
    path = config_path()
    if path is None or not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"config.json could not be read ({exc}); treating it as empty"]
    try:
        raw = json.loads(text)
    except ValueError:
        return ["config.json is not valid JSON; treating it as empty"]
    if not isinstance(raw, dict):
        return ["config.json must contain a JSON object; treating it as empty"]
    out: list[str] = []
    for key in ("dataset_dir", "models_dir"):
        value = raw.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            out.append(f"{key}: expected a non-empty path")
    for section in _SECTIONS:
        _clean_section(section, raw.get(section), out)
    return out


# ── Write ────────────────────────────────────────────────────────────────


def save(partial: dict) -> dict:
    """Validate `partial`, merge it over the stored file (keeping unknown
    keys), write atomically, and return the new effective settings."""
    normalized = _validate_payload(partial)
    with _LOCK:
        path = config_path()
        if path is None:
            raise SettingsError(
                "no config file location - set ANIMA_CONFIG or ANIMA_DATA_DIR"
            )
        raw = load_raw()
        for key, value in normalized.items():
            if isinstance(value, dict):
                stored = raw.get(key)
                merged = dict(stored) if isinstance(stored, dict) else {}
                merged.update(value)
                raw[key] = merged
            else:
                raw[key] = value
        stored_version = raw.get("schema_version")
        if isinstance(stored_version, bool) or not isinstance(stored_version, int) or stored_version < 1:
            # Missing, malformed or legacy: migrate to the current version.
            # A newer version than this build understands is kept as-is.
            raw["schema_version"] = SCHEMA_VERSION
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, raw)
    return effective()
