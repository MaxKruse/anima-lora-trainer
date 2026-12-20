"""Base model registry and Hugging Face metadata.

The three Anima base files (where training expects them is defined by
scripts/constants.MODEL_PATHS) come from the circlestone-labs/Anima repo
under split_files/. This module maps registry keys onto the local and
repo paths, and fetches expected sizes/hashes from the hub API (cached
briefly so UI polls do not hammer it). Sizes and hashes are never
hardcoded: the repo can update them.
"""

import json
import posixpath
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from app.backend import config
from scripts.constants import MODEL_PATHS
from scripts.util import is_disk_full_error

HF_REPO = "circlestone-labs/Anima"
HF_TREE_API = "https://huggingface.co/api/models/{repo}/tree/main/{path}"
HF_RESOLVE = "https://huggingface.co/{repo}/resolve/main/{path}"

# Cached hub metadata TTL (seconds).
HUB_CACHE_TTL = 600.0

http_get_json_timeout = 10.0


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    hf_path: str  # repo-relative path under split_files/

    @property
    def local_rel(self) -> str:
        """Local layout mirrors scripts/constants.MODEL_PATHS, so manual
        placement and the in-app manager agree."""
        return Path(MODEL_PATHS[self.key]).relative_to("models").as_posix()

    def local_path(self, root: Path) -> Path:
        return root / self.local_rel


MODELS = (
    ModelSpec(
        "diffusion_model",
        "Diffusion model",
        "split_files/diffusion_models/anima-base-v1.0.safetensors",
    ),
    ModelSpec(
        "text_encoder",
        "Text encoder",
        "split_files/text_encoders/qwen_3_06b_base.safetensors",
    ),
    ModelSpec("vae", "VAE", "split_files/vae/qwen_image_vae.safetensors"),
)


def by_key(key: str) -> ModelSpec:
    for spec in MODELS:
        if spec.key == key:
            return spec
    raise KeyError(key)


def resolve_url(spec: ModelSpec) -> str:
    return HF_RESOLVE.format(repo=HF_REPO, path=spec.hf_path)


# ── Registry (local state only, fast) ────────────────────────────────────


def registry(root: Path | None = None) -> list[dict]:
    root = root if root is not None else config.models_dir()
    files = []
    for spec in MODELS:
        path = spec.local_path(root)
        exists = path.is_file()
        try:
            size = path.stat().st_size if exists else 0
        except OSError:
            size = 0
        state = "present" if size > 0 else ("incomplete" if path.exists() else "missing")
        files.append(
            {
                "key": spec.key,
                "label": spec.label,
                "path": str(path),
                "exists": exists,
                "size_bytes": size,
                "state": state,
            }
        )
    return files


# ── Hub metadata (expected size / sha256) ────────────────────────────────


def http_get_json(url: str, timeout: float):
    request = urllib.request.Request(url, headers={"User-Agent": "Anima-Studio"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _fetch_hub_listing() -> dict[str, dict | None]:
    """Per-key {size, sha256} from the repo tree API. A file missing from
    the repo yields None metadata (the download itself then reports the
    precise error); only transport/parse failures are fatal here."""
    listing: dict[str, dict | None] = {}
    for spec in MODELS:
        directory = posixpath.dirname(spec.hf_path)
        url = HF_TREE_API.format(repo=HF_REPO, path=directory)
        entries = http_get_json(url, http_get_json_timeout)
        if not isinstance(entries, list):
            raise ValueError(f"unexpected hub response for {directory}")
        entry = next(
            (
                item
                for item in entries
                if isinstance(item, dict) and item.get("path") == spec.hf_path
            ),
            None,
        )
        if entry is None:
            listing[spec.key] = None
            continue
        lfs = entry.get("lfs") or {}
        listing[spec.key] = {"size": entry.get("size"), "sha256": lfs.get("oid")}
    return listing


_hub_cache: dict | None = None


def reset_hub_cache() -> None:
    global _hub_cache
    _hub_cache = None


def hub_listing(force: bool = False) -> tuple[dict[str, dict | None], str | None]:
    """(metadata per key, error message). The error is set only when the
    hub could not be reached at all; individual missing files degrade to
    None metadata instead."""
    global _hub_cache
    cached = _hub_cache
    if not force and cached is not None and time.time() - cached["at"] < HUB_CACHE_TTL:
        return cached["listing"], cached["error"]
    try:
        listing = _fetch_hub_listing()
        error = None
    except Exception as exc:  # any transport/parse failure degrades metadata
        listing, error = {}, classify_error(exc)
    _hub_cache = {"at": time.time(), "listing": listing, "error": error}
    return listing, error


# ── Helpers ──────────────────────────────────────────────────────────────


def free_bytes(path: Path) -> int:
    """Free bytes on the drive holding *path* (the nearest existing
    ancestor - the models folder may not exist yet)."""
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return shutil.disk_usage(candidate).free


def human_bytes(value: float) -> str:
    if value >= 1024**3:
        return f"{value / 1024**3:.1f} GB"
    if value >= 1024**2:
        return f"{value / 1024**2:.1f} MB"
    return f"{max(value / 1024, 1):.0f} KB"


def classify_error(exc: BaseException) -> str:
    """User-facing copy for download failures: the roadmap wants precise,
    actionable messages for the common cases (network, moved repo, disk)."""
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (401, 403):
            return (
                f"access denied (HTTP {exc.code}) - the repo may require "
                "accepting terms or may have moved"
            )
        if exc.code == 404:
            return f"file not found in {HF_REPO} - the repo layout may have changed"
        return f"HTTP error {exc.code} from the hub"
    if isinstance(exc, urllib.error.URLError):
        return (
            f"network error ({exc.reason}) - check your internet connection "
            "and proxy settings"
        )
    if is_disk_full_error(exc):
        return (
            "disk full - free space on the models drive and retry; "
            "partial downloads are kept for resume"
        )
    return str(exc) or exc.__class__.__name__
