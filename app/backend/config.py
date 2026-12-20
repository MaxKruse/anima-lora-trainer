"""Studio backend configuration: paths and port.

The backend lives at <root>/app/backend/, so the project root is two
levels up. The dataset folder defaults to the repo's own datasets/; the
desktop shell overrides it with ANIMA_DATASETS_DIR (resolved from its
config file / the AppData default - see app/desktop/src-tauri).
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIST = PROJECT_ROOT / "app" / "web" / "dist"
BIN_DIR = PROJECT_ROOT / "app" / "bin"

HOST = "127.0.0.1"
PORT = 10200


def _initial_datasets_dir() -> Path:
    """Datasets root at startup: ANIMA_DATASETS_DIR (handed over by the
    desktop shell, resolved from config.json) wins; a manual run without
    the variable falls back to the settings file's dataset_dir, then to
    the repo's own datasets/. Changing the setting later needs a restart
    - this binding is fixed for the process lifetime (docs/adr/0001)."""
    env = os.environ.get("ANIMA_DATASETS_DIR")
    if env:
        return Path(env)
    from app.backend import settings

    configured = settings.effective()["dataset_dir"]
    if configured:
        try:
            return settings.resolve_path(configured)
        except settings.SettingsError:
            pass
    return PROJECT_ROOT / "datasets"


DATASETS_DIR = _initial_datasets_dir()


def _initial_jobs_dir() -> Path:
    """Jobs dir at startup: ANIMA_DATA_DIR/jobs when the desktop shell
    hands over the data root - installed builds must never write cancel
    files or job artifacts into their install dir - else the repo's own
    jobs/ for dev. Fixed for the process lifetime, like DATASETS_DIR;
    scripts/train.py resolves the same rule for its cancel files."""
    data = os.environ.get("ANIMA_DATA_DIR")
    if data:
        return Path(data) / "jobs"
    return PROJECT_ROOT / "jobs"


JOBS_DIR = _initial_jobs_dir()


def models_dir() -> Path:
    """Base-model directory, re-resolved per call so a settings change
    applies without a restart. Precedence (docs/adr/0003-model-storage):
    ANIMA_MODELS_DIR env > settings.models_dir > ANIMA_DATA_DIR/models >
    the repo's models/."""
    override = os.environ.get("ANIMA_MODELS_DIR")
    if override:
        return Path(override)
    from app.backend import settings

    configured = settings.effective()["models_dir"]
    if configured:
        try:
            return settings.resolve_path(configured)
        except settings.SettingsError:
            pass
    data = os.environ.get("ANIMA_DATA_DIR")
    if data:
        return Path(data) / "models"
    return PROJECT_ROOT / "models"
