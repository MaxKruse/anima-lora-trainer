"""Studio backend configuration: paths and port.

The backend lives at <root>/app/backend/, so the project root is two
levels up. The dataset folder defaults to the repo's own datasets/; the
desktop shell overrides it with ANIMA_DATASETS_DIR (resolved from its
config file / the AppData default - see app/desktop/src-tauri).
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = Path(os.environ.get("ANIMA_DATASETS_DIR") or PROJECT_ROOT / "datasets")
JOBS_DIR = PROJECT_ROOT / "jobs"
FRONTEND_DIST = PROJECT_ROOT / "app" / "web" / "dist"
BIN_DIR = PROJECT_ROOT / "app" / "bin"

HOST = "127.0.0.1"
PORT = 10200
