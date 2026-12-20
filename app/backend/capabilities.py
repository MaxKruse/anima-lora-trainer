"""Optional sidecar capabilities (0.14).

The Rust sidecars ship only when their private submodule sources are
available at build time. The backend is the source of truth for whether a
component is usable in this build; GET /api/capabilities exposes it and the
download/prep routes answer 503 with the same story when a sidecar is absent.
"""

import os
from pathlib import Path

from app.backend import config

# Component id (used by the API and the frontend) -> sidecar binary name.
SIDECARS = {
    "download": "rust34-downloader",
    "enhance": "rust-image-resizer",
}


def sidecar_path(component: str) -> Path:
    """Path the component's binary would have in app/bin/ (platform-aware)."""
    name = SIDECARS[component]
    exe = f"{name}.exe" if os.name == "nt" else name
    return config.BIN_DIR / exe


def sidecar_available(component: str) -> bool:
    return sidecar_path(component).is_file()


def capabilities() -> dict:
    """Availability snapshot: which components exist and which are missing."""
    sidecars = {component: sidecar_available(component) for component in SIDECARS}
    missing = [component for component, ok in sidecars.items() if not ok]
    return {
        "sidecars": sidecars,
        "missing": missing,
        "sidecars_dir": str(config.BIN_DIR),
    }
