"""Find near-duplicate images and keep only the highest-quality version of each.

Two-pass detection, tuned for "same content, different resolution" duplicates
(e.g. a full-size PNG plus a downscaled JPEG preview of the same picture):

1. Pre-filter: 256-bit difference hash (dHash), a resolution-robust
   fingerprint. Pairs with hamming distance <= --hash-threshold are
   candidates. Slight composition changes still pass this stage.
2. Verification: both images are resized to a common normalized size and
   compared pixel-wise. ALL of the following must hold:
   a. global mean absolute difference (MAD) within tolerance;
   b. worst 4x4 grid block MAD within tolerance - a shifted or changed
      object in one visual block fails this;
   c. worst-block unmatched-edge fraction within tolerance: strong
      gradient edges must pair with an edge within a few pixels in the
      other image, so line art added to one copy (a caption) fails this
      even when the pixel difference stays small.
   A changed crop (different aspect ratio) is rejected outright.

Files that are byte-identical are always duplicates.

Keeper selection (quality): most pixels (w*h), then largest file size
(a lossless file of the same content beats a lossy one), then name for
determinism.

Usage:
    uv run python scripts/dedupe_images.py <directory>            # dry run
    uv run python scripts/dedupe_images.py <directory> --apply    # delete drops
    uv run python scripts/dedupe_images.py <directory> --apply --trash  # trash drops
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageOps

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from scripts.trash import TRASH_DIRNAME, TrashBatch  # noqa: E402
from scripts.cancel import Cancelled, raise_if_cancelled  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DHASH_W, DHASH_H = 17, 16  # 17x16 gray grid -> 256-bit difference hash


@dataclass
class Options:
    hash_threshold: int = 32    # max dHash hamming distance (of 256 bits)
    aspect_tol: float = 0.01    # max relative aspect-ratio difference
    max_mad: float = 6.0        # max global grayscale mean absolute difference
    max_block_mad: float = 10.0  # max per-block MAD over grid x grid blocks
    max_block_edge: float = 0.05  # max unmatched-edge fraction in the worst block
    grid: int = 4               # blocks per side for the worst-block check
    max_side: int = 768         # normalized comparison size (longest side)


@dataclass
class CompareResult:
    duplicate: bool
    hamming: int = 0
    mad: float | None = None
    block_mad: float | None = None
    edge_mismatch: float | None = None
    reason: str = ""  # "ok" | "aspect" | "mad" | "block" | "edges" | "identical-bytes"


@dataclass
class DuplicateGroup:
    paths: list[Path] = field(default_factory=list)
    pairs: list[tuple[Path, Path, CompareResult]] = field(default_factory=list)


class _UnionFind:
    def __init__(self, items):
        self.parent = {p: p for p in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _open(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path))


def perceptual_hash(path: Path) -> int:
    """256-bit difference hash; stable across rescales of the same content."""
    with _open(path) as im:
        small = im.convert("L").resize((DHASH_W, DHASH_H), Image.LANCZOS)
    px = np.asarray(small, dtype=np.int16)
    diff = (px[:, 1:] > px[:, :-1]).T.ravel()
    out = 0
    for bit in diff:
        out = (out << 1) | int(bit)
    return out


def aspect_ratio(path: Path) -> float:
    with _open(path) as im:
        w, h = im.size
    return w / h


def load_normalized(path: Path, opts: Options) -> np.ndarray:
    """Grayscale float array, longest side scaled to opts.max_side."""
    with _open(path) as im:
        gray = im.convert("L")
        w, h = gray.size
        scale = opts.max_side / max(w, h)
        small = gray.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return np.asarray(small, dtype=np.float32)


def _block_stats(a: np.ndarray, b: np.ndarray, grid: int):
    """Global MAD and worst grid-block MAD between two same-shape arrays."""
    diff = np.abs(a - b)
    h, w = a.shape
    rows = np.linspace(0, h, grid + 1).astype(int)
    cols = np.linspace(0, w, grid + 1).astype(int)
    worst = 0.0
    for i in range(grid):
        for j in range(grid):
            block = diff[rows[i] : rows[i + 1], cols[j] : cols[j + 1]]
            worst = max(worst, float(block.mean()))
    return float(diff.mean()), worst


def _edge_mismatch(a: np.ndarray, b: np.ndarray, grid: int) -> float:
    """Fraction of unmatched edge pixels in the worst grid block.

    Pixels whose local gradient exceeds the threshold mark edges; each
    edge must have a counterpart within a few pixels of the other image
    (dilation tolerance). Added or removed line art (captions, overlays)
    leaves unmatched edges that pure pixel-diff metrics miss."""
    t, r = 40.0, 3

    def mask(x):
        gx = np.abs(np.diff(x, axis=1))
        gy = np.abs(np.diff(x, axis=0))
        m = np.zeros(x.shape, dtype=bool)
        m[:, :-1] |= gx > t
        m[:-1, :] |= gy > t
        return m

    def dilate(m):
        p = np.pad(m, r)
        return sliding_window_view(p, (2 * r + 1, 2 * r + 1)).any(axis=(-2, -1))

    ma, mb = mask(a), mask(b)
    mis = (ma & ~dilate(mb)) | (mb & ~dilate(ma))
    h, w = mis.shape
    rows = np.linspace(0, h, grid + 1).astype(int)
    cols = np.linspace(0, w, grid + 1).astype(int)
    worst = 0.0
    for i in range(grid):
        for j in range(grid):
            block = mis[rows[i] : rows[i + 1], cols[j] : cols[j + 1]]
            if block.size:
                worst = max(worst, float(block.mean()))
    return worst


def _compare_arrays(a: np.ndarray, b: np.ndarray, opts: Options) -> CompareResult:
    if b.shape != a.shape:  # 1px rounding edge case after the aspect check
        b = np.asarray(
            Image.fromarray(b.astype(np.uint8)).resize((a.shape[1], a.shape[0]), Image.LANCZOS),
            dtype=np.float32,
        )
    mad, worst = _block_stats(a, b, opts.grid)
    edge = _edge_mismatch(a, b, opts.grid)
    if mad > opts.max_mad:
        return CompareResult(False, mad=mad, block_mad=worst, edge_mismatch=edge, reason="mad")
    if worst > opts.max_block_mad:
        return CompareResult(False, mad=mad, block_mad=worst, edge_mismatch=edge, reason="block")
    if edge > opts.max_block_edge:
        return CompareResult(False, mad=mad, block_mad=worst, edge_mismatch=edge, reason="edges")
    return CompareResult(True, mad=mad, block_mad=worst, edge_mismatch=edge, reason="ok")


def compare_images(path_a: Path, path_b: Path, opts: Options | None = None) -> CompareResult:
    """Decide whether two image files hold the same content at different resolutions."""
    opts = opts or Options()
    ra, rb = aspect_ratio(path_a), aspect_ratio(path_b)
    if abs(ra - rb) / max(ra, rb) > opts.aspect_tol:
        return CompareResult(False, reason="aspect")
    return _compare_arrays(load_normalized(path_a, opts), load_normalized(path_b, opts), opts)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _identical_pairs(
    paths: list[Path], uf: _UnionFind, pairs: list[tuple[Path, Path, CompareResult]]
) -> set[Path]:
    """Pass 0: byte-identical files are always duplicates."""
    by_md5: dict[str, list[Path]] = {}
    for p in paths:
        raise_if_cancelled()
        by_md5.setdefault(_md5(p), []).append(p)
    for group in by_md5.values():
        for other in group[1:]:
            pairs.append((group[0], other, CompareResult(True, reason="identical-bytes")))
            uf.union(group[0], other)
    return {p for group in by_md5.values() if len(group) > 1 for p in group}


def _hash_paths(paths: list[Path]) -> dict[Path, int]:
    """Pass 1: dHash pre-filter."""
    hashes: dict[Path, int] = {}
    for i, p in enumerate(paths, 1):
        raise_if_cancelled()
        try:
            hashes[p] = perceptual_hash(p)
        except Exception as e:
            print(f"  ! skipping unreadable image {p.name}: {e}", file=sys.stderr)
        if i % 25 == 0:
            print(f"  hashed {i}/{len(paths)}", file=sys.stderr)
    return hashes


def _candidate_pairs(
    hashes: dict[Path, int], threshold: int
) -> list[tuple[Path, Path, int]]:
    items = list(hashes.items())
    candidates = []
    for i, (pi, hi) in enumerate(items):
        for pj, hj in items[i + 1 :]:
            ham = (hi ^ hj).bit_count()
            if ham <= threshold:
                candidates.append((pi, pj, ham))
    return candidates


def _verify_candidates(
    candidates: list[tuple[Path, Path, int]],
    opts: Options,
    verbose: bool,
    uf: _UnionFind,
    pairs: list[tuple[Path, Path, CompareResult]],
) -> None:
    """Pass 2: pixel verification (normalized size, worst-block check)."""
    norm: dict[Path, np.ndarray] = {}
    ar: dict[Path, float] = {}
    for n, (pi, pj, ham) in enumerate(candidates, 1):
        raise_if_cancelled()
        if n % 25 == 0:
            print(f"  verifying {n}/{len(candidates)} candidate pair(s)", file=sys.stderr)
        ra = ar.setdefault(pi, aspect_ratio(pi))
        rb = ar.setdefault(pj, aspect_ratio(pj))
        if abs(ra - rb) / max(ra, rb) > opts.aspect_tol:
            continue
        if pi not in norm:
            norm[pi] = load_normalized(pi, opts)
        if pj not in norm:
            norm[pj] = load_normalized(pj, opts)
        res = _compare_arrays(norm[pi], norm[pj], opts)
        if res.duplicate:
            res.hamming = ham
            pairs.append((pi, pj, res))
            uf.union(pi, pj)
        elif verbose:
            print(f"  ~ {pi.name} vs {pj.name}: ham={ham} mad={res.mad:.1f} "
                  f"bmax={res.block_mad:.1f} edge={res.edge_mismatch * 100:.1f}% -> {res.reason}")


def find_duplicate_groups(paths: list[Path], opts: Options | None = None, verbose: bool = False) -> list[DuplicateGroup]:
    """Cluster near-duplicate images; returns groups of 2+ members only."""
    raise_if_cancelled()
    opts = opts or Options()
    paths = list(dict.fromkeys(paths))
    uf = _UnionFind(paths)
    pairs: list[tuple[Path, Path, CompareResult]] = []
    in_group = _identical_pairs(paths, uf, pairs)
    hashes = _hash_paths(paths)
    candidates = _candidate_pairs(hashes, opts.hash_threshold)
    _verify_candidates(candidates, opts, verbose, uf, pairs)
    members: dict[Path, list[Path]] = {}
    for p in paths:
        if p in hashes or p in in_group:
            members.setdefault(uf.find(p), []).append(p)
    groups = []
    for group in members.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda p: p.name)
        group_pairs = [pr for pr in pairs if pr[0] in group and pr[1] in group]
        groups.append(DuplicateGroup(paths=group, pairs=group_pairs))
    groups.sort(key=lambda g: g.paths[0].name)
    raise_if_cancelled()
    return groups


def pick_keeper(paths: list[Path]) -> Path:
    """Highest quality in the group: most pixels, then largest file, then name."""
    scored = []
    for p in paths:
        with _open(p) as im:
            w, h = im.size
        scored.append((-(w * h), -p.stat().st_size, p.name, p))
    return sorted(scored)[0][3]


def discover_images(root: Path) -> list[Path]:
    """All image files under root (recursive), sorted by name.

    Trash batches (.trash/) are never part of a scan: a previous
    --trash run must not feed its own drops back into detection."""
    files = [
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_SUFFIXES
        and TRASH_DIRNAME not in p.parts
    ]
    files.sort(key=lambda p: p.name)
    return files


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    raise AssertionError("unreachable")


def _fmt_img(p: Path) -> str:
    with _open(p) as im:
        w, h = im.size
    return f"{p.name}  {w}x{h}  {_human(p.stat().st_size)}"


def _evidence_for(p: Path, g: DuplicateGroup, keeper: Path) -> str:
    for a, b, r in g.pairs:
        if {a, b} == {p, keeper}:
            break
    else:
        match = next((pr for pr in g.pairs if p in (pr[0], pr[1])), None)
        if match is None:
            return "in group"
        a, b, r = match
    if r.reason == "identical-bytes":
        return "identical bytes"
    return (f"ham={r.hamming} mad={r.mad:.1f} bmax={r.block_mad:.1f} "
            f"edge={r.edge_mismatch * 100:.1f}%")


def build_report(groups: list[DuplicateGroup], scanned: int, skipped: int) -> str:
    lines = [f"Scanned {scanned} image(s), {skipped} non-image file(s) ignored."]
    if not groups:
        lines.append("No near-duplicates found.")
        return "\n".join(lines)
    lines.append(f"{len(groups)} duplicate group(s):")
    for gi, g in enumerate(groups, 1):
        keeper = pick_keeper(g.paths)
        lines.append(f"\nGroup {gi}:")
        lines.append(f"  KEEP  {_fmt_img(keeper)}")
        for p in g.paths:
            if p != keeper:
                lines.append(f"  DROP  {_fmt_img(p)}   [{_evidence_for(p, g, keeper)}]")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Find near-duplicate images (same content, different resolution) "
        "and keep only the highest-quality version of each. Dry run by default."
    )
    ap.add_argument("directory", help="folder to scan (recursive)")
    ap.add_argument("--apply", action="store_true",
                    help="delete the lower-quality duplicates (default: dry run)")
    ap.add_argument("--trash", action="store_true",
                    help="with --apply, move the duplicates to a .trash folder "
                         "instead of deleting (restorable; default location: "
                         "the folder next to the scanned one)")
    ap.add_argument("--trash-dir", default=None,
                    help="trash folder used by --trash "
                         "(default: <directory>/../.trash)")
    ap.add_argument("--hash-threshold", type=int, default=Options().hash_threshold,
                    help="max dHash hamming distance for a candidate pair (default %(default)s)")
    ap.add_argument("--mad", type=float, default=Options().max_mad,
                    help="max global mean absolute difference at normalized size (default %(default)s)")
    ap.add_argument("--block-mad", type=float, default=Options().max_block_mad,
                    help="max per-block MAD; a different composition in one block fails this (default %(default)s)")
    ap.add_argument("--block-edge", type=float, default=Options().max_block_edge,
                    help="max unmatched-edge fraction in the worst block; "
                    "added captions or overlays fail this (default %(default)s)")
    ap.add_argument("--aspect-tol", type=float, default=Options().aspect_tol,
                    help="max relative aspect-ratio difference (default %(default)s)")
    ap.add_argument("--verbose", action="store_true",
                    help="print rejected candidate pairs with scores")
    return ap


def _dry_run_report(drops, trash: bool) -> None:
    freed = sum(p.stat().st_size for p, _ in drops)
    if trash:
        print(f"\n{len(drops)} file(s) would be moved to trash, "
              f"freeing {_human(freed)}.")
        print("Dry run - re-run with --apply --trash to move them.")
    else:
        print(f"\n{len(drops)} file(s) to delete, frees {_human(freed)}.")
        print("Dry run - re-run with --apply to delete.")


def _apply_trash(drops, root: Path, trash_root: Path) -> int:
    batch = TrashBatch(trash_root)
    try:
        for p, _ in drops:
            raise_if_cancelled()
            batch.add(p, root)
            print(f"trashed {p.name}")
    except Cancelled:
        if batch.count:
            batch.finish()
            print(f"Moved {batch.count} file(s) to {batch.dir} before cancel")
        raise
    if drops:
        batch.finish()
        print(f"Moved {len(drops)} file(s) to {batch.dir}")
    else:
        print("Nothing to trash.")
    return 0


def _delete_drops(drops) -> int:
    for p, _ in drops:
        raise_if_cancelled()
        p.unlink()
        print(f"deleted {p.name}")
    print(f"Deleted {len(drops)} file(s).")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    root = Path(args.directory)
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2

    images = discover_images(root)
    skipped = sum(1 for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() not in IMAGE_SUFFIXES
                  and TRASH_DIRNAME not in p.parts)
    opts = Options(
        hash_threshold=args.hash_threshold,
        aspect_tol=args.aspect_tol,
        max_mad=args.mad,
        max_block_mad=args.block_mad,
        max_block_edge=args.block_edge,
    )
    try:
        raise_if_cancelled()
        groups = find_duplicate_groups(images, opts, verbose=args.verbose)
        print(build_report(groups, len(images), skipped))
        drops = [(p, g) for g in groups for p in g.paths if p != pick_keeper(g.paths)]
        if not args.apply:
            _dry_run_report(drops, args.trash)
            return 0
        if args.trash:
            trash_root = (
                Path(args.trash_dir) if args.trash_dir else root.parent / TRASH_DIRNAME
            )
            return _apply_trash(drops, root, trash_root)
        return _delete_drops(drops)
    except Cancelled:
        print("cancel requested - cleaning up", file=sys.stderr)
        return 0


if __name__ == "__main__":
    sys.exit(main())
