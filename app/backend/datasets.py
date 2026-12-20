"""Dataset discovery and status for the studio backend.

Self-contained (pathlib + json only) so the backend never pulls in the
training stack just to list datasets.
"""

import json
import os
import re
from pathlib import Path

import imagesize

from app.backend.config import DATASETS_DIR
from scripts.dataset_fingerprint import fingerprint_entries, img_tree_scan
from scripts.validation_marker import validation_state

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".gif", ".jfif", ".tiff"}
# Kept training checkpoints carry a -step<N> suffix; the final model and
# every cleanup rule key on this pattern (storage.py reuses it).
CHECKPOINT_SUFFIX = re.compile(r"-step\d+$")
# path -> (mtime_ns, size, width, height); the grid polls every 3s and
# unchanged images must not be re-opened just to read their dimensions.
_IMAGE_DIM_CACHE: dict[str, tuple[int, int, int | None, int | None]] = {}


def _image_dimensions(path: Path, stat: os.stat_result) -> tuple[int | None, int | None]:
    key = str(path)
    cached = _IMAGE_DIM_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2], cached[3]
    try:
        width, height = imagesize.get(key)
    except Exception:
        width = height = None
    _IMAGE_DIM_CACHE[key] = (stat.st_mtime_ns, stat.st_size, width, height)
    return width, height


def _img_summary(img: Path) -> tuple[str, int, int, int, float]:
    """Fingerprint, counts and newest mtime from one walk of img/."""
    if not img.is_dir():
        return "", 0, 0, 0, 0.0
    entries, newest_mtime = img_tree_scan(img)
    images = captions = tags = 0
    for relative, _size, _mtime_ns in entries:
        suffix = Path(relative).suffix.lower()
        if suffix in IMAGE_EXTS:
            images += 1
        elif suffix == ".txt":
            captions += 1
        elif suffix == ".tags":
            tags += 1
    return fingerprint_entries(entries), images, captions, tags, newest_mtime


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _dataset_last_activity(d: Path, img_mtime: float, loras: list[dict]) -> float:
    """Newest mtime across the dataset's meaningful areas (epoch seconds).

    img/ is covered by its single walk (files and directories). downloads/
    contributes its directory mtime plus download_job.json instead of a
    recursive walk of potentially huge download trees. out/ contributes its
    directory, validation marker, training config and every LoRA (model,
    chart, config). .scratch contributes its directory and key artifacts.
    The dataset root dir is always a candidate, so an existing dataset
    never reports None.
    """
    scratch = d / ".scratch"
    out = d / "out"
    downloads = d / "downloads"
    candidates = [
        d,
        downloads,
        downloads / "download_job.json",
        out,
        out / ".validation.json",
        out / "training_config.json",
        scratch,
        scratch / "index.csv",
        scratch / "survivors.csv",
        scratch / "manifest.csv",
        scratch / "crops.csv",
        scratch / "fullres",
        scratch / "frames",
    ]
    for lora in loras:
        candidates.append(d / lora["path"])
        if lora["chart"]:
            candidates.append(d / lora["chart"])
        if lora["config"]:
            candidates.append(d / lora["config"])
    newest = img_mtime
    for path in candidates:
        stamp = _mtime(path)
        if stamp is not None and stamp > newest:
            newest = stamp
    return newest


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _has_files(path: Path) -> bool:
    try:
        return any(path.iterdir())
    except OSError:
        return False


def _scan_loras(out: Path, dataset: Path) -> list[dict]:
    loras = []
    legacy_config = out / "training_config.json"
    for model in sorted(out.rglob("*.safetensors")):
        is_checkpoint = CHECKPOINT_SUFFIX.search(model.stem) is not None
        # Kept checkpoints live under .work; the final model is copied out,
        # so a final-shaped file there is only an intermediate.
        if ".work" in model.relative_to(out).parts and not is_checkpoint:
            continue
        chart = model.parent / f"{model.stem}_training_chart.png"
        run_config = model.parent / f"{model.stem}_training_config.json"
        config = run_config if run_config.is_file() else legacy_config
        config_data = _read_json(config) if config.is_file() else None
        loras.append(
            {
                "name": model.stem,
                "file": model.name,
                "path": model.relative_to(dataset).as_posix(),
                "is_checkpoint": is_checkpoint,
                "size_mb": round(model.stat().st_size / 1e6, 1),
                "modified": model.stat().st_mtime,
                "chart": chart.relative_to(dataset).as_posix() if chart.is_file() else None,
                "config": config.relative_to(dataset).as_posix() if config.is_file() else None,
                "training_type": (config_data or {}).get("training_type"),
            }
        )
    return loras


def scan_dataset(name: str) -> dict:
    """Build the status record for one dataset folder."""
    d = DATASETS_DIR / name
    img = d / "img"
    out = d / "out"
    fingerprint, image_count, caption_count, tag_count, img_mtime = _img_summary(
        img
    )
    state = validation_state(d, fingerprint=fingerprint)
    loras = _scan_loras(out, d) if out.is_dir() else []
    latest_result = max(
        (lora for lora in loras if lora["training_type"]),
        key=lambda lora: lora["modified"],
        default=None,
    )
    config = _read_json(out / "training_config.json")
    training_type = (
        latest_result["training_type"]
        if latest_result
        else (config or {}).get("training_type")
    )
    scratch = d / ".scratch"
    return {
        "name": name,
        "path": str(d),
        "images": image_count,
        "captions": caption_count,
        "tags": tag_count,
        "validated": state.valid,
        "validation_stale": state.stale,
        "validation_stale_reason": state.reason if state.stale else None,
        "validation": state.marker,
        "training_type": training_type,
        "loras": loras,
        "has_downloads": (d / "downloads").is_dir(),
        "scratch": {
            "frames": (scratch / "frames").is_dir(),
            "clustered": (scratch / "survivors.csv").is_file(),
        },
        "scratch_index": (scratch / "index.csv").is_file(),
        # Crop-sweep originals: the dataset page offers Restore-originals
        # only while .scratch/fullres still holds files.
        "originals_available": _has_files(scratch / "fullres"),
        "last_activity": _dataset_last_activity(d, img_mtime, loras),
    }


def list_datasets() -> list[dict]:
    """Scan the datasets root; a folder counts as a dataset once it has an
    img/ (training-ready) or downloads/ (fresh from the download flow) - so a
    dataset appears in the tab as soon as its download starts and stays
    visible through prep until it is captioned and trained."""
    if not DATASETS_DIR.is_dir():
        return []
    return [
        scan_dataset(d.name)
        for d in sorted(DATASETS_DIR.iterdir())
        if d.is_dir()
        and not d.name.startswith(".")
        and ((d / "img").is_dir() or (d / "downloads").is_dir())
    ]


def safe_dataset_path(name: str, rel: str) -> Path | None:
    """Resolve `rel` inside the dataset root; None if it escapes or is absent.

    Rejects absolute paths and any path that resolves outside the dataset
    directory (traversal protection for the file-serving endpoint).
    """
    root = DATASETS_DIR / name
    if not root.is_dir() or not rel or rel.startswith(("/", "\\")):
        return None
    candidate = (root / rel).resolve()
    resolved_root = root.resolve()
    if candidate != resolved_root and resolved_root not in candidate.parents:
        return None
    return candidate if candidate.is_file() else None


def list_images(name: str) -> list[dict]:
    """All training images in img/ (recursive), with dims + caption flags.

    Paths are relative to the dataset root in POSIX form (img/0001.jpg),
    matching what safe_dataset_path / the file endpoint expect.
    """
    img = DATASETS_DIR / name / "img"
    if not img.is_dir():
        return []
    entries = []
    for p in sorted(img.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            stat = p.stat()
            width, height = _image_dimensions(p, stat)
        except OSError:
            continue
        rel_to_img = p.parent.relative_to(img)
        subfolder = "" if str(rel_to_img) == "." else rel_to_img.as_posix()
        entries.append(
            {
                "path": p.relative_to(DATASETS_DIR / name).as_posix(),
                "name": p.name,
                "subfolder": subfolder,
                "width": width,
                "height": height,
                "size_bytes": stat.st_size,
                "has_caption": p.with_suffix(".txt").is_file(),
                "has_tags": p.with_suffix(".tags").is_file(),
            }
        )
    return entries


def read_caption(name: str, rel_image: str) -> str | None:
    """The .txt caption next to the image, or None if missing."""
    p = safe_dataset_path(name, rel_image)
    if p is None:
        return None
    cap = p.with_suffix(".txt")
    if not cap.is_file():
        return None
    return cap.read_text(encoding="utf-8", errors="replace")


def write_caption(name: str, rel_image: str, caption: str) -> str | None:
    """Write or delete the caption beside an existing training image."""
    image = safe_dataset_path(name, rel_image)
    if image is None:
        return None
    cap = image.with_suffix(".txt")
    if not caption:
        cap.unlink(missing_ok=True)
        return None
    tmp = cap.with_name(cap.name + ".tmp")
    tmp.write_text(caption, encoding="utf-8")
    tmp.replace(cap)
    return caption
