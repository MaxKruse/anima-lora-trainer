"""Dense frame extraction + visual-uniqueness clustering for dataset prep.

Turns a media download (videos/gifs/stills) into a set of visually unique
full-resolution JPEGs in the dataset ``img/`` folder, for manual captioning
and cropping afterwards. Three stages, all state kept in a scratch dir:

  extract      1fps thumbnails (384px short side) from every video/gif, plus
               the stills themselves. Sources with a long edge below
               --min-long-edge (768) are scrapped. Writes scratch/frames/
               and scratch/index.csv.
  cluster      256-bit dHash union-find over all candidates at several
               hamming thresholds; picks the threshold whose survivor count
               is closest to --target. Dark, flat and dim (low-contrast)
               frames are dropped by luminance/percentile rules.
               Writes scratch/survivors.csv.
  materialize  Full-res re-extract of the survivors into the img/ dir as
               0001.jpg, 0002.jpg, ... (sorted by source post, then time),
               via the same fps=1 timeline the thumbnails were hashed from
               (-ss input seeking lands on black frames on some VFR
               social-media mp4s). Writes a labeled contact sheet and
               manifest.csv in the scratch dir so the sheet maps 1:1 to
               filenames.

Usage:
  uv run python scripts/unique_frames.py extract     --src <download dir> --scratch <dir>
  uv run python scripts/unique_frames.py cluster     --scratch <dir> --target 500
  uv run python scripts/unique_frames.py materialize --scratch <dir> --out <img dir>
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
from dedupe_images import IMAGE_SUFFIXES, perceptual_hash  # noqa: E402
from scripts.cancel import Cancelled, raise_if_cancelled  # noqa: E402
from scripts.frame_quality import drop_reason, luma_stats  # noqa: E402
from scripts.util import atomic_open, atomic_temp, report_disk_full  # noqa: E402

VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv"}
MOTION_SUFFIXES = VIDEO_SUFFIXES | {".gif"}
# Luminance filter defaults (0-255 scale, computed on a 256px gray downsample):
DARK_MEAN = 30.0      # mean below this => dark frame
MIN_CONTRAST = 20.0   # p90-p10 below this => flat frame (any brightness)
DIM_P50 = 60.0        # p50 below this AND contrast below DIM_CONTRAST => dim/faded
DIM_CONTRAST = 50.0
TILE_W = 256          # contact-sheet tile width in px


# ── extract ────────────────────────────────────────────────────────────────

def probe(path: Path) -> tuple[int, int, float]:
    """(width, height, duration seconds) of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-show_entries", "format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    import json
    data = json.loads(out)
    stream = data["streams"][0]
    dur = float(data.get("format", {}).get("duration", 0.0))
    return int(stream["width"]), int(stream["height"]), dur


def _extract_source(
    path: Path, src: Path, frames_dir: Path, min_long_edge: int, thumb: int,
    created: list[Path],
) -> tuple[list[dict], str]:
    """Rows for one source plus its outcome ("ok" / "not_media" / "small")."""
    suffix = path.suffix.lower()
    if suffix in MOTION_SUFFIXES:
        kind = "gif" if suffix == ".gif" else "video"
    elif suffix in IMAGE_SUFFIXES:
        kind = "still"
    else:
        return [], "not_media"
    if kind == "still":
        with Image.open(path) as im:
            w, h = im.size
        dur = 0.0
    else:
        w, h, dur = probe(path)
    if max(w, h) < min_long_edge:
        print(f"  scrapped ({w}x{h}): {path.name}", file=sys.stderr)
        return [], "small"
    # Folder-qualified id: two subfolders can hold the same file name,
    # and the id doubles as the thumbnail file name.
    parents = path.relative_to(src).parts[:-1]
    base_id = "_".join(parents + (path.stem,)) if parents else path.stem
    if kind == "still":
        return [{"id": f"{base_id}_f0", "kind": kind, "src": path,
                 "w": w, "h": h, "dur": dur, "t": 0.0}], "ok"
    n = extract_thumbs(path, frames_dir, thumb, base_id, dur)
    created.extend(frames_dir.glob(f"{base_id}_f*.jpg"))
    if n == 0:
        print(f"  warning: no frames from {path.name}", file=sys.stderr)
    return [
        {"id": f"{base_id}_f{k + 1:03d}", "kind": kind, "src": path,
         "w": w, "h": h, "dur": dur, "t": float(k)}
        for k in range(n)
    ], "ok"


def extract(src: Path, scratch: Path, min_long_edge: int, thumb: int, workers: int) -> None:
    raise_if_cancelled()
    frames_dir = scratch / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Recursive: query-mode downloads land in <src>/<query>/<date-query-n>/,
    # file-mode ones flat in <src>.
    files = sorted(p for p in src.rglob("*") if p.is_file())

    rows: list[dict] = []
    created: list[Path] = []
    skipped_not_media = skipped_small = 0
    try:
        for path in files:
            raise_if_cancelled()
            source_rows, outcome = _extract_source(
                path, src, frames_dir, min_long_edge, thumb, created
            )
            if outcome == "not_media":
                skipped_not_media += 1
            elif outcome == "small":
                skipped_small += 1
            else:
                rows.extend(source_rows)
        raise_if_cancelled()
    except Cancelled:
        for frame in created:
            frame.unlink(missing_ok=True)
        raise
    rows.sort(key=lambda r: r["id"])
    _write_index(scratch / "index.csv", rows, scratch.parent)
    print(f"Extracted {len(rows)} candidate frames from {len({r['src'] for r in rows})} "
          f"source(s); scrapped {skipped_small} under {min_long_edge}px, "
          f"{skipped_not_media} non-media files.", file=sys.stderr)


def extract_thumbs(path: Path, frames_dir: Path, thumb: int, base_id: str, dur: float) -> int:
    """fps=1 thumbnails of one clip; frame k (1-based) is at t=k-1 seconds.

    Sub-1s clips get no 1fps slot (fps yields round(dur) frames), so they
    take frame 0 directly - the t=0 slot is all they contribute anyway.
    """
    out = f"{base_id}_f%03d.jpg"
    # Drop stale frames from an earlier run of this source so the count below
    # reflects this extraction, not the longest one ever made.
    for stale in frames_dir.glob(f"{base_id}_f*.jpg"):
        stale.unlink()
    # format=yuvj444p pins full-range 4:4:4: a zero-frame graph (empty or
    # undecodable clip) then initialises the mjpeg encoder with explicit
    # params instead of the limited-range defaults it rejects under default
    # strict compliance, and the JPEG stays range-standard.
    grid = "fps=1" if dur >= 1.0 else "select=eq(n\\,0)"
    try:
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
             "-vf", f"{grid},scale='if(gt(a,1),-2,{thumb})':'if(gt(a,1),{thumb},-2)',format=yuvj444p",
             "-q:v", "8",
             str(frames_dir / out)],
            check=True,
        )
    except BaseException:
        for partial in frames_dir.glob(f"{base_id}_f*.jpg"):
            partial.unlink(missing_ok=True)
        raise
    return len(list(frames_dir.glob(f"{base_id}_f*.jpg")))


def _write_index(path: Path, rows: list[dict], root: Path | None = None) -> None:
    with atomic_open(path, newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "src", "w", "h", "dur_s", "t_s"])
        for r in rows:
            src = r["src"]
            if root is not None:
                # Relative to the dataset root: the scratch dir then survives
                # dataset moves (the configurable dataset_dir makes moves
                # a normal operation). Falls back to absolute when the source
                # is not under the root.
                try:
                    src = src.relative_to(root)
                except ValueError:
                    pass
            w.writerow([r["id"], r["kind"], src, r["w"], r["h"], r["dur"], r["t"]])


def _read_index(path: Path, root: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        src = Path(r["src"])
        if not src.is_absolute():
            src = root / src
        if not src.exists():
            raise SystemExit(
                f"index.csv points at a missing file: {src}\n"
                "The dataset moved or the scratch dir is stale - re-run the "
                "extract stage to regenerate it."
            )
        r["src"] = src
        r["w"], r["h"] = int(r["w"]), int(r["h"])
        r["dur"], r["t"] = float(r["dur_s"]), float(r["t_s"])
    return rows


# ── cluster ────────────────────────────────────────────────────────────────

def _candidate_image(scratch: Path, row: dict) -> Path:
    return row["src"] if row["kind"] == "still" else scratch / "frames" / f"{row['id']}.jpg"


def _save_jpeg_atomic(im: Image.Image, dest: Path, quality: int = 90) -> None:
    with atomic_temp(dest) as tmp:
        im.save(tmp, format="JPEG", quality=quality)
        os.replace(tmp, dest)


def _materialize_one(job: tuple[int, Path, dict]) -> None:
    _, dest, row = job
    raise_if_cancelled()
    if row["kind"] == "still":
        with ImageOps.exif_transpose(Image.open(row["src"])).convert("RGB") as im:
            _save_jpeg_atomic(im, dest)
        return
    # fps=1 resample (not -ss seek): yields the exact frame the thumbnail
    # pass hashed. Input seeking lands on black frames on some VFR
    # social-media mp4s. Sub-1s clips have no 1fps slot and were hashed from
    # frame 0, so re-extract frame 0 to match. format=yuvj444p: see
    # extract_thumbs.
    t = int(row["t"])
    if row["dur"] < 1.0:
        chain = "select=eq(n\\,0),format=yuvj444p"
    else:
        chain = f"fps=1,select=gte(n\\,{t}),format=yuvj444p"
    with atomic_temp(dest, suffix=".jpg") as tmp:
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(row["src"]),
             "-vf", chain, "-frames:v", "1", "-q:v", "2", str(tmp)],
            check=True,
        )
        os.replace(tmp, dest)


def hash_all(scratch: Path, rows: list[dict], dark_mean: float,
             min_contrast: float, dim_p50: float, dim_contrast: float
             ) -> tuple[np.ndarray, list[int], dict[str, int]]:
    """256-bit dHash per candidate; drops dark/flat/dim frames.

    Returns (bits, kept row indices, per-rule drop counts).
    """
    bits, kept, drops = [], [], {}
    for i, row in enumerate(rows):
        raise_if_cancelled()
        p = _candidate_image(scratch, row)
        m, p10, p50, p90 = luma_stats(p)
        reason = drop_reason(m, p10, p50, p90, dark_mean, min_contrast, dim_p50, dim_contrast)
        if reason:
            drops[reason] = drops.get(reason, 0) + 1
            continue
        kept.append(i)
        bits.append(np.unpackbits(np.frombuffer(perceptual_hash(p).to_bytes(32, "big"), dtype=np.uint8)))
    if not bits:
        raise SystemExit("no usable candidates - every frame was dark/flat/dim")
    return np.vstack(bits), kept, drops


def _union_find_clusters(bits: np.ndarray, threshold: int) -> list[list[int]]:
    """Cluster candidate indices by dHash hamming distance <= threshold."""
    n = len(bits)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(n):
        dist = (bits[i][None, :] ^ bits[i + 1:]).sum(axis=1)
        for j, d in enumerate(dist, start=i + 1):
            if d <= threshold:
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def pick_keeper(rows: list[dict], members: list[int]) -> int:
    """Largest long edge, then earliest time, then lowest index."""
    return sorted(members, key=lambda i: (-max(rows[i]["w"], rows[i]["h"]), rows[i]["t"], i))[0]


def cluster(scratch: Path, target: int, thresholds: list[int], dark_mean: float,
            min_contrast: float, dim_p50: float, dim_contrast: float) -> None:
    raise_if_cancelled()
    rows = _read_index(scratch / "index.csv", scratch.parent)
    bits, kept, drops = hash_all(scratch, rows, dark_mean, min_contrast, dim_p50, dim_contrast)
    drop_str = ", ".join(f"{k}={v}" for k, v in sorted(drops.items())) or "none"
    print(f"Hashed {len(bits)} candidates ({sum(drops.values())} dropped: {drop_str}).",
          file=sys.stderr)

    results = []
    for t in sorted(thresholds):
        raise_if_cancelled()
        groups = _union_find_clusters(bits, t)
        keepers = [pick_keeper(rows, [kept[i] for i in g]) for g in groups]
        results.append((t, len(keepers), keepers))
        print(f"  threshold {t:>3}: {len(keepers)} unique", file=sys.stderr)

    best_t, best_n, best_keepers = min(results, key=lambda r: (abs(r[1] - target), r[0]))
    raise_if_cancelled()
    with atomic_open(scratch / "survivors.csv", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        for i in best_keepers:
            w.writerow([rows[i]["id"]])
    print(f"Chosen threshold {best_t} -> {best_n} unique (target {target}).", file=sys.stderr)


# ── materialize ────────────────────────────────────────────────────────────

def _remove_new_outputs(out: Path, pre_existing: set[str]) -> None:
    """Remove outputs this run created plus leftover hidden temp files."""
    for path in out.iterdir():
        if not path.is_file():
            continue
        if path.name.startswith(".") or path.name not in pre_existing:
            path.unlink(missing_ok=True)


def materialize(scratch: Path, out: Path, workers: int, sheet_cols: int, dark_mean: float,
                min_contrast: float, dim_p50: float, dim_contrast: float) -> None:
    raise_if_cancelled()
    rows = {r["id"]: r for r in _read_index(scratch / "index.csv", scratch.parent)}
    with (scratch / "survivors.csv").open(encoding="utf-8") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    # Guard: re-check luminance rules on the exact hashed candidate image so a
    # stale survivors.csv can never put a dark/flat/dim frame into img/.
    kept: list[str] = []
    for sid in ids:
        row = rows[sid]
        m, p10, p50, p90 = luma_stats(_candidate_image(scratch, row))
        reason = drop_reason(m, p10, p50, p90, dark_mean, min_contrast, dim_p50, dim_contrast)
        if reason:
            print(f"  warning: survivor {sid} dropped ({reason})", file=sys.stderr)
            continue
        kept.append(sid)
    ids = kept
    ids.sort(key=lambda i: (rows[i]["src"].name, rows[i]["t"]))

    out.mkdir(parents=True, exist_ok=True)
    pre_existing = {p.name for p in out.iterdir() if p.is_file()}
    names = _free_output_names(out, len(ids))
    jobs: list[tuple[int, Path, dict]] = []
    for n, (name, sid) in enumerate(zip(names, ids), start=1):
        jobs.append((n, out / name, rows[sid]))

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_materialize_one, jobs))
        raise_if_cancelled()
        _write_manifest(scratch, ids, rows, names)
        _contact_sheet(scratch, out, ids, sheet_cols, names)
    except Cancelled:
        _remove_new_outputs(out, pre_existing)
        raise
    total = sum((out / name).stat().st_size for name in names)
    print(f"Wrote {len(ids)} images to {out} ({total / 1e6:.0f} MB); "
          f"sheet: {scratch / 'contact_sheet.png'}", file=sys.stderr)


def _free_output_names(out: Path, count: int) -> list[str]:
    """Next unused NNNN.jpg names so adding frames never overwrites img/."""
    taken = {p.name for p in out.iterdir() if p.is_file()}
    names: list[str] = []
    n = 1
    while len(names) < count:
        name = f"{n:04d}.jpg"
        n += 1
        if name not in taken:
            names.append(name)
    return names


def _write_manifest(
    scratch: Path, ids: list[str], rows: dict, names: list[str]
) -> None:
    with atomic_open(scratch / "manifest.csv", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "candidate_id", "source", "w", "h", "t_s"])
        for name, sid in zip(names, ids):
            r = rows[sid]
            w.writerow([name, sid, str(r["src"]), r["w"], r["h"], r["t"]])


def _contact_sheet(scratch: Path, out: Path, ids: list[str], cols: int,
                   names: list[str] | None = None) -> None:
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()

    tiles = []
    for n, sid in enumerate(ids, start=1):
        fname = names[n - 1] if names is not None else f"{n:04d}.jpg"
        label = fname[:-4] if names is not None else f"{n:04d}"
        with Image.open(out / fname) as im:
            h = max(1, round(im.height * TILE_W / im.width))
            im = im.resize((TILE_W, h))
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, 48, 18], fill=(0, 0, 0, 255))
            draw.text((2, 2), label, font=font, fill=(255, 255, 255))
            tiles.append(im)

    rows_n = (len(tiles) + cols - 1) // cols
    row_h = [max(t.height for t in tiles[r * cols:(r + 1) * cols]) for r in range(rows_n)]
    sheet = Image.new("RGB", (cols * TILE_W, sum(row_h)), (20, 20, 20))
    y = 0
    for r in range(rows_n):
        x = 0
        for t in tiles[r * cols:(r + 1) * cols]:
            sheet.paste(t, (x, y))
            x += TILE_W
        y += row_h[r]
    sheet_path = scratch / "contact_sheet.png"
    with atomic_temp(sheet_path) as tmp:
        sheet.save(tmp, format="PNG")
        os.replace(tmp, sheet_path)


# ── cli ────────────────────────────────────────────────────────────────────

def _add_luma_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dark-mean", type=float, default=DARK_MEAN,
                   help="drop frames with mean luminance below this")
    p.add_argument("--min-contrast", type=float, default=MIN_CONTRAST,
                   help="drop frames with p90-p10 below this (flat, any brightness)")
    p.add_argument("--dim-p50", type=float, default=DIM_P50,
                   help="dim rule: p50 below this, combined with --dim-contrast")
    p.add_argument("--dim-contrast", type=float, default=DIM_CONTRAST,
                   help="dim rule: p90-p10 below this (faded, dim scenes)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="dense 1fps thumbnails + index.csv")
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--scratch", required=True, type=Path)
    p.add_argument("--min-long-edge", type=int, default=768)
    p.add_argument("--thumb", type=int, default=384, help="thumbnail short side")

    p = sub.add_parser("cluster", help="dHash sweep, write survivors.csv")
    p.add_argument("--scratch", required=True, type=Path)
    p.add_argument("--target", type=int, default=500)
    p.add_argument("--thresholds", default="8,12,16,20,24,32,48",
                   help="comma list of dHash hamming thresholds to sweep")
    _add_luma_flags(p)

    p = sub.add_parser("materialize", help="full-res img/ + contact sheet")
    p.add_argument("--scratch", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sheet-cols", type=int, default=20)
    _add_luma_flags(p)

    args = ap.parse_args(argv)
    workers = max(2, (os.cpu_count() or 4) // 2)
    try:
        if args.cmd == "extract":
            extract(args.src, args.scratch, args.min_long_edge, args.thumb, workers)
        else:
            # The luma flags only exist on the cluster/materialize subcommands.
            luma = (args.dark_mean, args.min_contrast, args.dim_p50, args.dim_contrast)
            if args.cmd == "cluster":
                cluster(args.scratch, args.target, [int(t) for t in args.thresholds.split(",")], *luma)
            else:
                materialize(args.scratch, args.out, workers, args.sheet_cols, *luma)
    except Cancelled:
        print("cancel requested - cleaning up", file=sys.stderr)
        return 0
    except OSError as exc:
        if report_disk_full(exc):
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
