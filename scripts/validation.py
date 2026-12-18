"""Dataset validation for LoRA training.

Checks folder structure, image counts, caption coverage, and writes validation markers.
Converts non-JPG images to JPG during validation.
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from scripts.constants import (
    CONCEPT_STRATEGIES,
    IMAGE_EXTENSIONS,
    MAX_IMAGES_BASE,
    MAX_IMAGES_PER_FOLDER,
    MAX_IMAGES_PER_OUTFIT,
    MIN_IMAGES_PER_FOLDER,
    VALIDATION_MARKER,
)
from scripts.coverage_model import plan_for_repeats
from scripts.dataset_fingerprint import dataset_fingerprint
from scripts.dataset_toml import discover_subsets
from scripts.swap_metadata import check_tags_coverage
from scripts.util import write_json

# Extensions that should be converted to .jpg during validation
_CONVERTIBLE_EXTENSIONS = {".png", ".webp", ".bmp", ".tiff", ".tif", ".jfif", ".jif"}

# Extensions that are already jpg and don't need conversion
_JPG_EXTENSIONS = {".jpg", ".jpeg"}


def _convert_to_jpg(img_path: Path) -> bool:
    """Convert a single image file to JPG in place.

    Renames the file to .jpg (compositing alpha onto white if needed).
    Returns True if conversion succeeded, False otherwise.
    """
    try:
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

            jpg_path = img_path.with_suffix(".jpg")
            img.save(jpg_path, "JPEG", quality=95)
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
    marker = get_validation_marker_path(dataset_dir)
    if not marker.exists():
        return False
    try:
        data = json.loads(marker.read_text())
        # Use POSIX paths for OS-agnostic comparison
        expected_img = get_dataset_img_dir(dataset_dir).resolve().as_posix()
        stored = Path(data.get("dataset", "")).resolve().as_posix()
        # Compare case-insensitively (Windows) and normalize separators
        if stored.lower() != expected_img.lower():
            return False
        current = dataset_fingerprint(get_dataset_img_dir(dataset_dir))
        if data.get("fingerprint") != current:
            return False
        return True
    except (json.JSONDecodeError, KeyError, OSError):
        return False


def _subset_folder(dataset_dir: str, image_dir: str) -> str:
    root = get_dataset_img_dir(dataset_dir).resolve()
    return Path(image_dir).resolve().relative_to(root).as_posix()


def write_validation_marker(
    dataset_dir: str,
    subsets: list[dict[str, Any]],
    params: dict[str, Any],
    warnings: list[str],
) -> Path:
    """Write the validation marker file after successful validation."""
    out_dir = get_dataset_out_dir(dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker_path = out_dir / VALIDATION_MARKER

    total_images = sum(s["num_images"] for s in subsets)
    total_captions = sum(s.get("num_captions", 0) for s in subsets)

    tags_covered, tags_count, img_count = check_tags_coverage(
        str(get_dataset_img_dir(dataset_dir))
    )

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


# ── Auto step budgets (total training steps, all phases) ────────────────
# Character budgets keep total sample exposure constant (~4000 images seen):
# steps = 4000 / batch_size (bs=3 rounds up to 1350).
_CHARACTER_TOTAL_STEPS = {
    4: 1000,   # 750 + 250
    3: 1350,   # 1012 + 338
    2: 2000,   # 1500 + 500
    1: 4000,   # 3000 + 1000
}
_STYLE_TOTAL_STEPS = {
    4: 1200,   # 600 + 600
    3: 1600,   # 800 + 800
    2: 2000,   # 1000 + 1000
    1: 3200,   # 1600 + 1600
}

# Fraction of the character budget spent in phase 1 (identity lock-in at full
# LR); the remainder is the detail pass at reduced LR.
_CHARACTER_PHASE1_FRACTION = 0.75
# Phase 2 learning rate divisor: phase 2 runs at (phase 1 LR) / 5.
_CHARACTER_PHASE2_LR_DIVISOR = 5
# Style strategy: phase 1 (50% of the budget) anneals cosine from the
# starting LR down to a floor of _STYLE_PHASE1_MIN_LR_RATIO of it;
# phase 2 (the other 50%) holds that floor as a constant LR
# (starting LR / _STYLE_PHASE2_LR_DIVISOR).
_STYLE_PHASE1_FRACTION = 0.5
_STYLE_PHASE2_LR_DIVISOR = 10
_STYLE_PHASE1_MIN_LR_RATIO = 0.1


def calculate_concept_steps(strategy_id: str, batch_size: int = 4) -> int:
    """Auto step budget for one concept strategy.

    Strategies define their budget at batch size 4; other batch sizes scale
    with the character budget factors (1000/1350/2000/4000 -> 1.0/1.35/2.0/4.0),
    so each strategy keeps its total sample exposure constant across batch
    sizes, like character training does.
    """
    steps_bs4 = CONCEPT_STRATEGIES[strategy_id]["steps_bs4"]
    ref = _CHARACTER_TOTAL_STEPS
    factor = ref.get(batch_size, ref[4]) / ref[4]
    return int(round(steps_bs4 * factor))


def calculate_max_steps(
    batch_size: int = 4,
    training_type: str = "character",
    strategy: str | None = None,
) -> int:
    """Calculate auto max_steps (total budget, all phases) from batch size.

    Character (two-phase): bs4=1000, bs3=1350, bs2=2000, bs1=4000
    Style (two-phase):     bs4=1200, bs3=1600, bs2=2000, bs1=3200
    Concept (single-phase): per-strategy budget, requires ``strategy``.
    """
    if training_type == "concept":
        if strategy is None:
            raise ValueError(
                "concept training requires a strategy (one of: "
                + ", ".join(CONCEPT_STRATEGIES)
                + ")"
            )
        return calculate_concept_steps(strategy, batch_size)
    table = _STYLE_TOTAL_STEPS if training_type == "style" else _CHARACTER_TOTAL_STEPS
    default_bs = 4
    return table.get(batch_size, table[default_bs])


def is_automagic3_optimizer(optimizer: str | None) -> bool:
    """True for the self-adapting Automagic3 optimizer (case-insensitive)."""
    return (optimizer or "").lower() == "automagic3"


def build_training_phases(
    training_type: str,
    batch_size: int,
    max_steps: int | None,
    learning_rate: float,
    scheduler: str = "cosine",
    strategy: str | None = None,
    optimizer: str | None = None,
) -> list[dict[str, Any]]:
    """Build the per-phase training plan.

    Concept (single-phase strategy run, strategy owns the LR schedule):
      constant:        400 steps at the given LR (bs=4)
      cosine-floor:    600 steps, cosine from the given LR down to a floor
                       of half of it (cosine_with_min_lr, min_lr_ratio 0.5)
      cosine-restarts: 800 steps, cosine with 4 restarts
                       (cosine_with_restarts, num_cycles 4)
    Budgets scale with batch size like character training; an explicit
    ``max_steps`` overrides the strategy's budget.

    Both other training types run as two sequential kohya jobs:

    Character:
      phase 1: 75% of the budget at the given LR, cosine (lock in character
               identity)
      phase 2: 25% of the budget at a constant 1/5 of the starting LR
               (refine shading and detail slowly), initialized from phase
               1's LoRA weights.

    Style:
      phase 1: 50% of the budget, cosine annealing from the given LR down to
               a floor of 1/10 of it (cosine_with_min_lr)
      phase 2: 50% of the budget at a constant 1/10 of the starting LR,
               initialized from phase 1's LoRA weights.

    With the default scheduler (cosine), each phase uses its strategy
    scheduler as described above. An explicit non-default ``scheduler``
    is applied to every phase verbatim. (Concept runs ignore ``scheduler``:
    the strategy defines the schedule.)

    ``optimizer="Automagic3"`` does not change the character/style plan
    above: the two-phase split stays, the optimizer adapts the LR within
    each phase and kohya's LR scheduler is disabled for it. It is rejected
    for concept training (the strategies own the schedule).

    ``max_steps=None`` resolves to the auto budget for (batch_size, type).
    Each phase dict: {"steps": int, "learning_rate": float,
    "init_from_previous": bool, "scheduler": str} plus "min_lr_ratio" /
    "num_cycles" where applicable.
    """
    total = max_steps if max_steps is not None else calculate_max_steps(
        batch_size, training_type, strategy
    )

    if training_type == "concept":
        if is_automagic3_optimizer(optimizer):
            raise ValueError(
                "Automagic3 owns the LR schedule and is not supported for "
                "concept training (concept strategies define their own "
                "schedules); use it with character or style training."
            )
        if strategy is None:
            raise ValueError(
                "concept training requires a strategy (one of: "
                + ", ".join(CONCEPT_STRATEGIES)
                + ")"
            )
        spec = CONCEPT_STRATEGIES[strategy]
        phase = {
            "steps": max(1, total),
            "learning_rate": learning_rate,
            "init_from_previous": False,
            "scheduler": spec["scheduler"],
        }
        for key in ("min_lr_ratio", "num_cycles"):
            if key in spec:
                phase[key] = spec[key]
        return [phase]

    if total < 2:
        return [
            {
                "steps": max(1, total),
                "learning_rate": learning_rate,
                "init_from_previous": False,
                "scheduler": scheduler,
            }
        ]

    if training_type == "style":
        fraction = _STYLE_PHASE1_FRACTION
        phase2_divisor = _STYLE_PHASE2_LR_DIVISOR
    else:
        fraction = _CHARACTER_PHASE1_FRACTION
        phase2_divisor = _CHARACTER_PHASE2_LR_DIVISOR

    phase1 = max(1, min(int(round(total * fraction)), total - 1))
    phase1_sched = scheduler
    phase2_sched = scheduler
    phase1_min_lr: float | None = None
    if scheduler == "cosine":
        if training_type == "character":
            # Character strategy default: lock in identity with cosine,
            # then hold the reduced LR constant for the detail pass.
            phase2_sched = "constant"
        else:
            # Style strategy default: anneal phase 1 down to the phase 2
            # floor (instead of to zero), then hold at the floor.
            phase1_sched = "cosine_with_min_lr"
            phase1_min_lr = _STYLE_PHASE1_MIN_LR_RATIO
            phase2_sched = "constant"

    phases = [
        {
            "steps": phase1,
            "learning_rate": learning_rate,
            "init_from_previous": False,
            "scheduler": phase1_sched,
        },
        {
            "steps": total - phase1,
            "learning_rate": learning_rate / phase2_divisor,
            "init_from_previous": True,
            "scheduler": phase2_sched,
        },
    ]
    if phase1_min_lr is not None:
        phases[0]["min_lr_ratio"] = phase1_min_lr
    return phases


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


def compute_save_interval(phase_steps: int, keep_points: list[int]) -> int | None:
    """Stepwise save stride for one phase.

    kohya saves at every ``stride``-th step; the stride is the GCD of the
    phase length and every kept position in it, so saves land exactly on
    the kept points. Returns None when the phase has no kept positions
    (no stepwise saves for this phase).
    """
    if not keep_points:
        return None
    interval = phase_steps
    for sp in keep_points:
        interval = math.gcd(interval, sp)
    return max(1, interval)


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


def validate_dataset(
    dataset_dir: str,
    batch_size: int = 4,
    training_type: str = "character",
    strategy: str | None = None,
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
        print(f"\n  ERROR: Missing 'img/' subdirectory in dataset folder.", file=sys.stderr)
        print(f"\n  Expected structure:", file=sys.stderr)
        print(f"    {path}/", file=sys.stderr)
        print(f"      img/     <- training images + .txt captions", file=sys.stderr)
        print(f"      out/     <- training output (created automatically)", file=sys.stderr)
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
    if training_type == "concept":
        # A sweep validates against every strategy's budget.
        strategies = [strategy] if strategy else list(CONCEPT_STRATEGIES)
        for s in strategies:
            steps = calculate_concept_steps(s, batch_size)
            print(f"\n  Strategy: {s} ({steps} steps @ bs{batch_size}):")
            _print_coverage_plan(total_images, batch_size, steps)
    else:
        _print_coverage_plan(
            total_images, batch_size, calculate_max_steps(batch_size, training_type)
        )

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

    # Write validation marker
    if training_type == "concept":
        strategies = [strategy] if strategy else list(CONCEPT_STRATEGIES)
        auto_max_steps = {s: calculate_concept_steps(s, batch_size) for s in strategies}
    else:
        auto_max_steps = calculate_max_steps(batch_size, training_type)
    params: dict[str, Any] = {"max_steps": auto_max_steps, "batch_size": batch_size}
    marker_path = write_validation_marker(
        dataset_dir, subsets, params, warnings
    )
    print(f"\n  \u2713 Validated -> {marker_path}")

    return True, warnings
