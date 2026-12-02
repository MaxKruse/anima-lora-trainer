"""Studio backend configuration: paths and port.

The backend lives at <root>/app/backend/, so the project root is two
levels up. The app manages the repo's own datasets/ folder by default.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
JOBS_DIR = PROJECT_ROOT / "jobs"
FRONTEND_DIST = PROJECT_ROOT / "app" / "web" / "dist"
BIN_DIR = PROJECT_ROOT / "app" / "bin"

HOST = "127.0.0.1"
PORT = 10200
