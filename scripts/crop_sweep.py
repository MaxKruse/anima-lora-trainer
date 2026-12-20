"""Random-crop aspect sweep for a prepared dataset img/ folder.

Replaces each full-res frame in ``img/`` with a random crop resized to one
cell of a dimension grid - default 3x3 over {768, 1024, 1280} (all
64-aligned), so the training set spans portrait/square/landscape buckets
with 1024x1024 as the median cell. Cell assignment is a full sweep: cells
are dealt round-robin over a seeded shuffle of the files, so every cell
gets an equal share; crop windows are random. A source too small for its
assigned cell falls back to the largest-area cell that fits, or (last
resort) the smallest cell with a mild upscale (reported). Originals are
moved to ``<dataset>/.scratch/fullres/``.

``restore_originals(img)`` reverses a sweep: the originals go back into
``img/`` and the crops they replace are parked in ``<dataset>/.trash/``
instead of being overwritten.

Usage:
  uv run python scripts/crop_sweep.py datasets/<name>/img [--seed 42] [--dims 768,1024,1280]
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

sys.path.insert(0, str(Path(__file__).parent))
from unique_frames import _contact_sheet  # noqa: E402
from scripts.trash import TRASH_DIRNAME, TrashBatch  # noqa: E402
from scripts.util import atomic_open, atomic_temp, report_disk_full  # noqa: E402

JPEG_QUALITY = 90
UPSAMPLE_TOL = 1.10  # allow up to 10% per-axis upscale when a cell "fits"


def max_window(sw: int, sh: int, tw: int, th: int) -> tuple[int, int]:
    """Largest even window in an sw x sh source with aspect tw/th."""
    a = tw / th
    if sw / sh > a:
        return round(sh * a / 2) * 2, sh
    return sw, round(sw / a / 2) * 2


def fits(sw: int, sh: int, tw: int, th: int) -> bool:
    """Cell fits if the source window is at least the cell size up to
    UPSAMPLE_TOL per axis (720p sources otherwise could never reach their
    orientation's median cell)."""
    ww, wh = max_window(sw, sh, tw, th)
    return tw <= ww * UPSAMPLE_TOL and th <= wh * UPSAMPLE_TOL


def _orientation(c: tuple[int, int]) -> str:
    w, h = c
    return "portrait" if w < h else "square" if w == h else "landscape"


def _scale_factor(sw: int, sh: int, c: tuple[int, int]) -> float:
    ww, wh = max_window(sw, sh, *c)
    return max(c[0] / ww, c[1] / wh)


def pick_cell(sw: int, sh: int, assigned: tuple[int, int],
              cells: list[tuple[int, int]]) -> tuple[tuple[int, int], bool] | None:
    """(cell, upscaled), or None when no cell is reachable (source too small).
    The assigned cell if it fits. Otherwise stay in the
    same orientation class (so the portrait/square/landscape balance holds)
    and prefer the largest no-upscale cell; if none fits, the smallest
    per-axis upscale (tie: larger area). Orientation is crossed only when
    the class has no reachable cell at all."""
    if fits(sw, sh, *assigned):
        return assigned, False
    same = [c for c in cells if fits(sw, sh, *c)
            and _orientation(c) == _orientation(assigned)]
    pool = same or [c for c in cells if fits(sw, sh, *c)]
    if not pool:
        return None
    no_up = [c for c in pool if _scale_factor(sw, sh, c) <= 1.0]
    if no_up:
        cell = max(no_up, key=lambda c: c[0] * c[1])
    else:
        cell = min(pool, key=lambda c: (_scale_factor(sw, sh, c),
                                        -(c[0] * c[1])))
    return cell, _scale_factor(sw, sh, cell) > 1.0


def _replace_with_crop(src: Path, backup: Path, out_im: Image.Image) -> None:
    """Swap *out_im* in for *src*; on failure restore *src* from backup."""
    backup_path = backup / src.name
    with atomic_temp(src) as tmp:
        out_im.save(tmp, format="JPEG", quality=JPEG_QUALITY)
        os.replace(src, backup_path)
        try:
            os.replace(tmp, src)
        except BaseException:
            os.replace(backup_path, src)
            raise


def _process_image(
    p: Path,
    backup: Path,
    dropped_dir: Path,
    assigned: tuple[int, int],
    cells: list[tuple[int, int]],
    rng: random.Random,
) -> tuple[list | None, str | None]:
    """Crop one image; returns (crops.csv row, dropped label)."""
    with ImageOps.exif_transpose(Image.open(p)) as im:
        sw, sh = im.size
        res = pick_cell(sw, sh, assigned, cells)
        if res is None:
            dropped_dir.mkdir(exist_ok=True)
            os.replace(p, dropped_dir / p.name)
            return None, f"{p.name} ({sw}x{sh})"
        cell, up = res
        ww, wh = max_window(sw, sh, *cell)
        x = 0 if sw == ww else rng.randrange(0, sw - ww + 1, 2)
        y = 0 if sh == wh else rng.randrange(0, sh - wh + 1, 2)
        out_im = (
            im.crop((x, y, x + ww, y + wh))
            .convert("RGB")
            .resize(cell, Image.LANCZOS)
        )
    _replace_with_crop(p, backup, out_im)
    return [p.name, *cell, x, y, ww, wh, sw, sh, up], None


def _sweep_plan(
    files: list[Path], cells: list[tuple[int, int]], rng: random.Random
) -> dict[Path, tuple[int, int]]:
    order = files[:]
    rng.shuffle(order)
    return {p: cells[i % len(cells)] for i, p in enumerate(order)}


def _cell_counts(crops_path: Path) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    with crops_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c = (int(r["tw"]), int(r["th"]))
            counts[c] = counts.get(c, 0) + 1
    return counts


def sweep(img: Path, seed: int, dims: list[int]) -> None:
    scratch = img.parent / ".scratch"
    backup = scratch / "fullres"
    if backup.exists() and any(backup.iterdir()):
        raise SystemExit(f"{backup} is not empty - originals were already "
                         f"moved there. Delete it or pass a fresh img/ first.")
    backup.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in img.glob("*.jpg"))
    if not files:
        raise SystemExit(f"no images in {img}")
    cells = [(w, h) for w in dims for h in dims]
    rng = random.Random(seed)
    plan = _sweep_plan(files, cells, rng)

    scratch.mkdir(exist_ok=True)
    dropped_dir = scratch / "dropped"
    cropped_names: list[str] = []
    upscaled: list[str] = []
    dropped: list[str] = []
    crops_path = scratch / "crops.csv"
    with atomic_open(crops_path, newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "tw", "th", "x", "y", "ww", "wh", "src_w", "src_h", "upscaled"])
        for p in files:
            row, drop = _process_image(p, backup, dropped_dir, plan[p], cells, rng)
            if drop is not None:
                dropped.append(drop)
                continue
            w.writerow(row)
            cropped_names.append(p.name)
            if row[-1]:
                upscaled.append(p.name)

    _contact_sheet(scratch, img, list(range(len(cropped_names))), 20,
                   names=cropped_names)
    counts = _cell_counts(crops_path)
    print(f" Cropped {len(cropped_names)} images in place; originals in {backup}")
    for c in cells:
        print(f"   {c[0]}x{c[1]}: {counts.get(c, 0)}")
    if dropped:
        print(f" Dropped (too small for any cell, in {dropped_dir}): "
              + ", ".join(dropped))
    print(f" Upscaled (mild, source smaller than cell): {len(upscaled)}"
          + (f" - {', '.join(upscaled[:10])}" if upscaled else ""))
    print(f" Sheet: {scratch / 'contact_sheet.png'}")
    print(f" Final img/ size: {sum(p.stat().st_size for p in img.glob('*.jpg')) / 1e6:.0f} MB")


def restore_originals(img: Path) -> dict:
    """Move the crop-sweep originals from .scratch/fullres/ back into img/.

    Crops that would be replaced are moved to the dataset's .trash batch
    (restorable, docs/adr/0004) instead of being overwritten. Files in
    fullres/ without a counterpart in img/ are simply moved back; the
    emptied fullres dir is removed. Raises ValueError when there is
    nothing to restore.
    """
    img = Path(img)
    fullres = img.parent / ".scratch" / "fullres"
    files = (
        sorted(p for p in fullres.iterdir() if p.is_file())
        if fullres.is_dir()
        else []
    )
    if not files:
        raise ValueError(f"no originals to restore ({fullres} is empty or missing)")
    batch = TrashBatch(img.parent / TRASH_DIRNAME)
    trashed = 0
    for src in files:
        dst = img / src.name
        if dst.exists():
            batch.add(dst, img.parent)
            trashed += 1
        shutil.move(str(src), str(dst))
    if trashed:
        batch.finish()
    if not any(fullres.iterdir()):
        fullres.rmdir()
    return {"restored": len(files), "trashed": trashed}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("img", type=Path, help="dataset img/ dir to crop in place")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dims", default="768,1024,1280",
                    help="comma list of cell dimensions (64-aligned); grid is the cartesian product")
    args = ap.parse_args(argv)
    dims = sorted(int(d) for d in args.dims.split(","))
    try:
        sweep(args.img, args.seed, dims)
    except OSError as exc:
        if report_disk_full(exc):
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
