"""Dataset validation for LoRA training.

Checks folder structure, image counts, caption coverage, and writes validation markers.
Converts non-JPG images to JPG during validation.
"""

import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from scripts.constants import (
    AUTO_STEPS_MAX,
    AUTO_STEPS_MIN,
    BUCKET_RESO_STEPS,
    CHARACTER_DEFAULTS,
    CONCEPT_DEFAULTS,
    IMAGE_EXTENSIONS,
    MAX_IMAGES_BASE,
    MAX_IMAGES_PER_OUTFIT,
    MAX_BUCKET_SIDE,
    MIN_IMAGES_PER_FOLDER,
    SHARED_DEFAULTS,
    STYLE_DEFAULTS,
    VALIDATION_MARKER,
)
from scripts.bucket_guard import bucket_resolution
from scripts.coverage_model import plan_for_repeats
from scripts.dataset_fingerprint import dataset_fingerprint
from scripts.dataset_toml import discover_subsets
from scripts.swap_metadata import check_tags_coverage
from scripts.util import atomic_temp, write_json
from scripts.validation_marker import validation_state

# Extensions that should be converted to .jpg during validation
_CONVERTIBLE_EXTENSIONS = {".png", ".webp", ".bmp", ".tiff", ".tif", ".jfif", ".jif"}

# Extensions that are already jpg and don't need conversion
_JPG_EXTENSIONS = {".jpg", ".jpeg"}


def _convert_to_jpg(img_path: Path) -> bool:
    """Convert a single image file to JPG in place.

    Writes the JPEG to a hidden temp sibling and replaces the .jpg only
    after the save succeeds (compositing alpha onto white if needed), so
    a failed write leaves the original untouched and never exposes a
    partial .jpg. Returns True if conversion succeeded, False otherwise.
    """
    jpg_path = img_path.with_suffix(".jpg")
    try:
        with atomic_temp(jpg_path) as tmp:
            with Image.open(img_path) as img:
                if img.mode in ("RGBA", "LA", "P"):
                    # Composite onto white background for formats with alpha
                    background = Image.new("RGB", img.size, (255, 255, 255))
                    if img.mode == "P":
                        img = img.convert("RGBA")
                    if "A" in img.mode:
                        background.paste(img, mask=img.split()[-1])
                        img = background
                    else:
                        img = img.convert("RGB")
                elif img.mode != "RGB":
                    img = img.convert("RGB")
                img.save(tmp, "JPEG", quality=95)
            os.replace(tmp, jpg_path)
        img_path.unlink()
        return True
    except Exception as e:
        print(f"  WARNING: Failed to convert {img_path.name}: {e}", file=sys.stderr)
        return False


def convert_images_to_jpg(img_dir: Path) -> int:
    """Convert all non-JPG images in img_dir to JPG.

    Scans the directory and any immediate subdirectories.
    Also renames matching .txt caption files if the image filename changes.
    Returns the number of files successfully converted.
    """
    converted = 0
    dirs_to_scan = [img_dir]

    # Also scan immediate subdirectories
    if img_dir.is_dir():
        for entry in sorted(img_dir.iterdir()):
            if entry.is_dir():
                dirs_to_scan.append(entry)

    for directory in dirs_to_scan:
        for entry in sorted(directory.iterdir()):
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in _CONVERTIBLE_EXTENSIONS:
                continue

            # If a caption file exists for the old name, rename it for the new name
            old_caption = entry.with_suffix(".txt")
            new_caption = entry.with_suffix(".jpg").with_suffix(".txt")

            success = _convert_to_jpg(entry)
            if success:
                if old_caption.exists() and not new_caption.exists():
                    old_caption.rename(new_caption)
                converted += 1
                print(f"  Converted {entry.name} -> {entry.with_suffix('.jpg').name}")

    return converted


def get_dataset_img_dir(dataset_dir: str) -> Path:
    """Get the dataset's image directory (<dataset>/img/)."""
    return Path(dataset_dir).resolve() / "img"


def get_dataset_out_dir(dataset_dir: str) -> Path:
    """Get the dataset's output directory (<dataset>/out/)."""
    return Path(dataset_dir).resolve() / "out"


def get_validation_marker_path(dataset_dir: str) -> Path:
    """Get the path to the validation marker file."""
    return get_dataset_out_dir(dataset_dir) / VALIDATION_MARKER


def check_validation(dataset_dir: str) -> bool:
    """Check if the dataset has been validated. Returns True if valid."""
    return validation_state(dataset_dir).valid


def _subset_folder(dataset_dir: str, image_dir: str) -> str:
    root = get_dataset_img_dir(dataset_dir).resolve()
    return Path(image_dir).resolve().relative_to(root).as_posix()


def write_validation_marker(
    dataset_dir: str,
    subsets: list[dict[str, Any]],
    params: dict[str, Any],
    warnings: list[str],
    *,
    tags: tuple[bool, int, int] | None = None,
) -> Path:
    """Write the validation marker file after successful validation.

    ``tags`` is a precomputed check_tags_coverage result (None checks it).
    """
    out_dir = get_dataset_out_dir(dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker_path = out_dir / VALIDATION_MARKER

    total_images = sum(s["num_images"] for s in subsets)
    total_captions = sum(s.get("num_captions", 0) for s in subsets)

    if tags is None:
        tags = check_tags_coverage(str(get_dataset_img_dir(dataset_dir)))
    tags_covered, tags_count, _img_count = tags

    marker_data: dict[str, Any] = {
        "dataset": get_dataset_img_dir(dataset_dir).resolve().as_posix(),
        "fingerprint": dataset_fingerprint(get_dataset_img_dir(dataset_dir)),
        "validated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_images": total_images,
        "total_captions": total_captions,
        "tags_count": tags_count,
        "tags_covered": tags_covered,
        "num_subsets": len(subsets),
        "subsets": [
            {
                "folder": _subset_folder(dataset_dir, s["image_dir"]),
                "images": s["num_images"],
                "captions": s.get("num_captions", 0),
            }
            for s in subsets
        ],
        "params": {
            "max_steps": params.get("max_steps", 600),
            "batch_size": params.get("batch_size", 4),
        },
        "warnings": warnings,
    }

    write_json(marker_path, marker_data)
    return marker_path


# ── Auto step budgets ────────────────────────────────────────────────────
# The bs=4 defaults are the source of truth. Other batch sizes use the
# established exposure-scaling factors; unknown sizes use the bs=4 budget.
# The scaled budget clamps to [AUTO_STEPS_MIN, AUTO_STEPS_MAX].
_BATCH_SIZE_FACTORS = {4: 1.0, 3: 1.35, 2: 2.0, 1: 4.0}


def scale_steps(base_steps: int, batch_size: int) -> int:
    """Scale a bs=4 step budget to another batch size and clamp it."""
    scaled = int(round(base_steps * _BATCH_SIZE_FACTORS.get(batch_size, 1.0)))
    return max(AUTO_STEPS_MIN, min(AUTO_STEPS_MAX, scaled))


def calculate_concept_steps(batch_size: int = 4) -> int:
    """Auto step budget for concept training."""
    return scale_steps(CONCEPT_DEFAULTS["max_steps"], batch_size)


def calculate_max_steps(
    batch_size: int = 4,
    training_type: str = "character",
) -> int:
    """Calculate the single-run step budget from batch size and type."""
    defaults = {
        "character": CHARACTER_DEFAULTS,
        "style": STYLE_DEFAULTS,
        "concept": CONCEPT_DEFAULTS,
    }.get(training_type, CHARACTER_DEFAULTS)
    return scale_steps(defaults["max_steps"], batch_size)


def build_training_phases(
    training_type: str,
    batch_size: int,
    max_steps: int | None,
    learning_rate: float,
) -> list[dict[str, Any]]:
    """Build the one training phase for a run."""
    total = max_steps if max_steps is not None else calculate_max_steps(
        batch_size, training_type
    )
    return [
        {
            "steps": max(1, total),
            "learning_rate": learning_rate,
            "init_from_previous": False,
            "scheduler": SHARED_DEFAULTS["scheduler"],
        }
    ]


def _total_checkpoint_positions(total_steps: int) -> list[int]:
    """Checkpoint positions across the full budget: 50%, 75%, 100%."""
    positions = [
        max(1, int(round(total_steps * p)))
        for p in (0.50, 0.75, 1.00)
    ]
    return list(dict.fromkeys(positions))  # dedupe, keep order


def relative_keep_points(total_steps: int, offset: int, phase_steps: int) -> list[int]:
    """Map the global checkpoint positions into one phase's step range.

    Returns the kept positions (in phase-local steps) that fall in
    (offset, offset + phase_steps], shifted by the phase offset.
    """
    keep = [
        sp - offset
        for sp in _total_checkpoint_positions(total_steps)
        if offset < sp <= offset + phase_steps
    ]
    return keep


def calculate_repeats(
    num_images: int,
    batch_size: int = 4,
    max_steps: int = 600,
) -> int:
    """Calculate num_repeats for a single-epoch plan covering the full budget.

    repeats = ceil(max_steps * batch_size / num_images)

    A single epoch minimizes per-epoch reshuffle overhead, and total
    exposure (max_steps * batch_size / num_images) - not the epoch
    split - is what drives pair coverage (see coverage_model.py).
    """
    if num_images <= 0 or batch_size <= 0 or max_steps <= 0:
        return 1
    return max(1, math.ceil(max_steps * batch_size / num_images))


def _print_coverage_plan(total_images: int, batch_size: int, max_steps: int) -> None:
    """Print the single-epoch coverage plan for a dataset size."""
    repeats = calculate_repeats(total_images, batch_size, max_steps)
    plan = plan_for_repeats(total_images, batch_size, repeats, max_steps)
    print(f"\n  Coverage plan (single epoch, batch size {batch_size}):")
    print(f"    repeats={plan.repeats}, steps/epoch={plan.steps_per_epoch} (budget {max_steps}), epochs={plan.epochs}")
    if plan.pair_meet_probability is None:
        print("    pair coverage: n/a (needs batch size >= 2 and at least 2 images)")
        return
    s = plan.pair_meet_probability
    if s >= 1.0 - 1e-12:
        print("    per-pair meet probability: 100.0% (complete)")
        expected = float(total_images - 1)
    else:
        print(f"    per-pair meet probability: {s * 100:.1f}%")
        expected = (total_images - 1) * s
    print(f"    expected partners seen: {expected:.1f} / {total_images - 1}")
    if plan.min_steps_for_target is not None:
        print(f"    min steps for 95% partners at 95% confidence: {plan.min_steps_for_target}")


_BUCKET_MESSAGE_LIMIT = 5


def _image_size(path: Path) -> tuple[int, int] | None:
    """Read an image's pixel size without decoding its pixels."""
    try:
        with Image.open(path) as image:
            return image.size
    except Exception:
        return None


def _bucket_violations(
    subsets: list[dict[str, Any]],
) -> list[tuple[Path, int, int, tuple[int, int] | None]]:
    """Find images whose kohya bucket Anima cannot train."""
    violations: list[tuple[Path, int, int, tuple[int, int] | None]] = []
    for subset in subsets:
        folder = Path(subset["image_dir"])
        for entry in sorted(folder.iterdir()):
            if not entry.is_file() or entry.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            size = _image_size(entry)
            if size is None:
                continue
            width, height = size
            bucket = bucket_resolution(width, height)
            if bucket is None:
                violations.append((entry, width, height, None))
            elif min(bucket) < BUCKET_RESO_STEPS or max(bucket) > MAX_BUCKET_SIDE:
                violations.append((entry, width, height, bucket))
    return violations


def _bucket_error_message(
    img_dir: Path,
    violations: list[tuple[Path, int, int, tuple[int, int] | None]],
) -> str:
    """One actionable error naming the first few offending images."""
    examples: list[str] = []
    for path, width, height, bucket in violations[:_BUCKET_MESSAGE_LIMIT]:
        label = f"img/{path.resolve().relative_to(img_dir.resolve()).as_posix()}"
        if bucket is None:
            detail = f"{width}x{height}, no valid bucket"
        else:
            detail = f"{width}x{height} -> {bucket[0]}x{bucket[1]} bucket"
        examples.append(f"{label} ({detail})")
    extra = len(violations) - len(examples)
    more = f" and {extra} more" if extra > 0 else ""
    return (
        f"{len(violations)} image(s) have extreme aspect ratios that Anima's "
        f"sd-scripts bucket manager cannot train (bucket sides must be "
        f"{BUCKET_RESO_STEPS}-{MAX_BUCKET_SIDE}px): {', '.join(examples)}{more}. "
        "Crop or remove these images (the crop prep stage fixes them)."
    )


def validate_dataset(
    dataset_dir: str,
    batch_size: int = 4,
    training_type: str = "character",
    max_steps: int | None = None,
) -> tuple[bool, list[str]]:
    """Validate a training dataset.

    Expects the dataset directory to contain:
      <dataset>/img/   - training images and .txt captions
      <dataset>/out/   - output directory (created if missing)

    Returns (is_valid, warnings) tuple. is_valid is False for hard errors.
    Warnings are collected for non-fatal issues.
    """
    path = Path(dataset_dir).resolve()
    warnings: list[str] = []
    get_validation_marker_path(dataset_dir).unlink(missing_ok=True)

    if not path.exists():
        return False, [f"Directory does not exist: {path}"]
    if not path.is_dir():
        return False, [f"Not a directory: {path}"]

    # ── Check folder structure ─────────────────────────────────────────
    img_dir = path / "img"
    out_dir = path / "out"

    if not img_dir.exists():
        print("\n  ERROR: Missing 'img/' subdirectory in dataset folder.", file=sys.stderr)
        print("\n  Expected structure:", file=sys.stderr)
        print(f"    {path}/", file=sys.stderr)
        print("      img/     <- training images + .txt captions", file=sys.stderr)
        print("      out/     <- training output (created automatically)", file=sys.stderr)
        return False, ["Missing img/ subdirectory"]

    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Created output directory: {out_dir}")

    # ── Convert non-JPG images to JPG ──────────────────────────────────
    converted_count = convert_images_to_jpg(img_dir)
    if converted_count > 0:
        print(f"  Converted {converted_count} image(s) to JPG\n")

    # ── Validate images in img/ ────────────────────────────────────────
    subsets = discover_subsets(str(img_dir))

    if not subsets:
        return False, ["No image files found in img/"]

    total_images = sum(s["num_images"] for s in subsets)
    total_captions = sum(s.get("num_captions", 0) for s in subsets)

    # ── Per-folder checks ──────────────────────────────────────────────
    num_subsets = len(subsets)

    for s in subsets:
        folder = Path(s["image_dir"])
        rel = (
            folder.relative_to(img_dir)
            if str(folder).startswith(str(img_dir))
            else folder.name
        )
        rel_str = str(rel) if str(rel) != "." else ""
        img_count = s["num_images"]
        cap_count = s.get("num_captions", 0)
        cap_status = (
            "\u2713" if cap_count >= img_count
            else f"\u26a0 {cap_count}/{img_count} captions"
        )
        folder_label = f"img/{rel_str}/" if rel_str else "img/"
        print(f"  {folder_label}  \u2014  {img_count} images, {cap_status}")

        # Only the img/ root folder is the "base" set (max 25); every
        # subdirectory is an outfit (max 15), determined by path rather
        # than by which subset was seen first.
        is_base = folder.resolve() == img_dir
        max_allowed = MAX_IMAGES_BASE if is_base else MAX_IMAGES_PER_OUTFIT

        if img_count < MIN_IMAGES_PER_FOLDER:
            msg = (
                f"{folder_label} has only {img_count} images "
                f"(recommended min: {MIN_IMAGES_PER_FOLDER})"
            )
            warnings.append(msg)
        elif img_count > max_allowed:
            msg = (
                f"{folder_label} has {img_count} images "
                f"(recommended max: {max_allowed})"
            )
            warnings.append(msg)

    print(f"  Total: {total_images} images, {total_captions} captions")
    effective_steps = (
        max_steps
        if max_steps is not None
        else calculate_max_steps(batch_size, training_type)
    )
    _print_coverage_plan(total_images, batch_size, effective_steps)

    # ── Check for .tags files (clean metadata swap) ─────────────────────
    tags_covered, tags_count, img_count = check_tags_coverage(str(img_dir))
    if tags_covered:
        print(f"  .tags files: {tags_count}/{img_count} ({tags_count/img_count*100:.0f}%) — clean metadata swap enabled")
    elif tags_count > 0:
        print(f"  .tags files: {tags_count}/{img_count} ({tags_count/img_count*100:.0f}%) — below threshold, swap skipped")

    # ── Total image count check ────────────────────────────────────────
    num_outfits = max(0, num_subsets - 1)
    max_recommended = MAX_IMAGES_BASE + (MAX_IMAGES_PER_OUTFIT * num_outfits)

    if total_images > max_recommended:
        msg = (
            f"Total images ({total_images}) exceeds recommended max "
            f"({max_recommended} = {MAX_IMAGES_BASE} base + "
            f"{MAX_IMAGES_PER_OUTFIT} x {num_outfits} outfits)"
        )
        print(f"  WARNING: {msg}", file=sys.stderr)
        warnings.append(msg)

    # ── Caption checks ─────────────────────────────────────────────────
    if total_captions == 0:
        return False, [
            "No caption files found in img/ \u2014 every image needs a .txt caption"
        ]
    elif total_captions < total_images:
        missing = total_images - total_captions
        msg = (
            f"{missing} image(s) may be missing captions "
            f"({total_captions}/{total_images} have .txt files)"
        )
        warnings.append(msg)

    # ── Bucket limits (extreme aspect ratios break Anima's DiT) ────────
    violations = _bucket_violations(subsets)
    if violations:
        msg = _bucket_error_message(img_dir, violations)
        print(f"  ERROR: {msg}", file=sys.stderr)
        return False, [msg]

    # Write validation marker
    params: dict[str, Any] = {"max_steps": effective_steps, "batch_size": batch_size}
    marker_path = write_validation_marker(
        dataset_dir,
        subsets,
        params,
        warnings,
        tags=(tags_covered, tags_count, img_count),
    )
    print(f"\n  \u2713 Validated -> {marker_path}")

    return True, warnings
