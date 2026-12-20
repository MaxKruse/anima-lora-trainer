"""About facts for the Settings page.

App version (the shell injects ANIMA_APP_VERSION), the engine commit
(sd-scripts revision first), the Python version, torch/CUDA info and
the uv lock hash. The torch import is the slow part, so the whole
payload is computed once and cached; the 0.13 diagnostics bundle will
reuse these probes.
"""

import hashlib
import os
import subprocess
import sys

from app.backend import config

_cache: dict | None = None


def _git_commit(directory) -> str | None:
    """Short HEAD commit of *directory*, or None (no git, bundled build)."""
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _torch_info() -> dict | None:
    """torch/CUDA facts, or None when torch is not installed in this
    environment (a bare backend run without the training stack)."""
    try:
        import torch
    except Exception:
        return None
    info = {
        "version": torch.__version__,
        "cuda": torch.version.cuda,
        "available": bool(torch.cuda.is_available()),
    }
    if info["available"]:
        try:
            info["device"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    return info


def uv_lock_hash() -> str | None:
    """sha256 of the runtime's uv.lock (environment identity for support)."""
    lock = config.PROJECT_ROOT / "uv.lock"
    try:
        return hashlib.sha256(lock.read_bytes()).hexdigest()
    except OSError:
        return None


def reset_cache() -> None:
    global _cache
    _cache = None


def about() -> dict:
    global _cache
    if _cache is None:
        _cache = {
            "app_version": os.environ.get("ANIMA_APP_VERSION") or "dev",
            "engine_commit": _git_commit(config.PROJECT_ROOT / "sd-scripts")
            or _git_commit(config.PROJECT_ROOT),
            "python": sys.version.split()[0],
            "torch": _torch_info(),
            "uv_lock": uv_lock_hash(),
        }
    return _cache