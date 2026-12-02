"""Dataset discovery and status for the studio backend.

Self-contained (pathlib + json only) so the backend never pulls in the
training stack just to list datasets.
"""

import json
from pathlib import Path

from app.backend.config import DATASETS_DIR

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".gif", ".jfif", ".tiff"}


def _count_files(directory: Path, exts: set[str]) -> int:
    if not directory.is_dir():
        return 0
    return sum(
        1
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    )


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def scan_dataset(name: str) -> dict:
    """Build the status record for one dataset folder."""
    d = DATASETS_DIR / name
    img = d / "img"
    out = d / "out"

    validation = _read_json(out / ".validation.json")
    config = _read_json(out / "training_config.json")

    loras = []
    if out.is_dir():
        for f in sorted(out.glob("*.safetensors")):
            loras.append(
                {
                    "name": f.stem,
                    "file": f.name,
                    "is_checkpoint": "-step" in f.name,
                    "size_mb": round(f.stat().st_size / 1e6, 1),
                    "modified": f.stat().st_mtime,
                }
            )

    chart = None
    if out.is_dir():
        charts = sorted(out.glob("*_training_chart.png"))
        if charts:
            chart = charts[0].name

    return {
        "name": name,
        "path": str(d),
        "images": _count_files(img, IMAGE_EXTS),
        "captions": _count_files(img, {".txt"}),
        "tags": _count_files(img, {".tags"}),
        "validated": bool(validation),
        "validation": validation,
        "training_type": (config or {}).get("training_type"),
        "loras": loras,
        "chart": chart,
        "has_downloads": (d / "downloads").is_dir(),
    }


def list_datasets() -> list[dict]:
    """Scan the datasets root; only folders with an img/ count as datasets."""
    if not DATASETS_DIR.is_dir():
        return []
    return [
        scan_dataset(d.name)
        for d in sorted(DATASETS_DIR.iterdir())
        if d.is_dir() and not d.name.startswith(".") and (d / "img").is_dir()
    ]
