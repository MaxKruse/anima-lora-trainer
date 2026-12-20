"""Storage inventory and cleanup for the dataset lifecycle (0.12).

The dataset detail page shows per-area disk usage (`img/`, `downloads/`,
the `out/` results, `out/.work/`, `.scratch/`, `.trash/`) plus the free
space on the data drive. Cleanup actions run with explicit confirmation
data - counts and bytes computed here, shown before anything is removed.

Protected files are never part of a cleanup: the final `.safetensors`,
`training_config.json` and `.validation.json` live at `out/` root,
outside every target; the checkpoint target only matches the
`-step<N>` pattern. Trash-backed deletes live in `scripts/trash.py`
(docs/adr/0004); cleanup is deliberate deletion with confirmation.
"""

import json
import shutil
from pathlib import Path

from fastapi import HTTPException

from app.backend import config
from app.backend.datasets import CHECKPOINT_SUFFIX
from app.backend.paths import dataset_dir
from scripts.trash import TRASH_DIRNAME

CLEANUP_TARGETS = ("downloads", "scratch", "checkpoints", "work", "all-work")


def _area_stats(path: Path) -> dict | None:
    """File count + byte total of a directory tree; None if absent."""
    if not path.is_dir():
        return None
    files = total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                size = p.stat().st_size
            except OSError:
                continue
            files += 1
            total += size
    return {"bytes": total, "files": files}


def _subtract(a: dict | None, b: dict | None) -> dict | None:
    if a is None:
        return None
    if b is None:
        return dict(a)
    return {"bytes": a["bytes"] - b["bytes"], "files": a["files"] - b["files"]}


def dataset_storage(name: str) -> dict:
    """Per-area disk usage for one dataset + drive free space."""
    ds_dir = dataset_dir(name)
    out = ds_dir / "out"
    out_total = _area_stats(out)
    out_work = _area_stats(out / ".work")
    areas = {
        "img": _area_stats(ds_dir / "img"),
        "downloads": _area_stats(ds_dir / "downloads"),
        "out_results": _subtract(out_total, out_work),
        "out_work": out_work,
        "scratch": _area_stats(ds_dir / ".scratch"),
        "trash": _area_stats(ds_dir / TRASH_DIRNAME),
    }
    return {
        "areas": areas,
        # The crop-sweep originals in .scratch/fullres (the restore path).
        "originals": _area_stats(ds_dir / ".scratch" / "fullres"),
        "total_bytes": sum(a["bytes"] for a in areas.values() if a),
        "disk_free_bytes": shutil.disk_usage(config.DATASETS_DIR).free,
    }


def _work_dirs(ds_dir: Path) -> list[Path]:
    """Run work dirs under out/.work: the dir itself for single runs,
    out/.work/<label> for run plans - whichever holds a job_manifest.json."""
    work = ds_dir / "out" / ".work"
    if not work.is_dir():
        return []
    dirs = []
    if (work / "job_manifest.json").is_file():
        dirs.append(work)
    for sub in sorted(work.iterdir()):
        if sub.is_dir() and (sub / "job_manifest.json").is_file():
            dirs.append(sub)
    return dirs


def _read_manifest(wd: Path) -> dict | None:
    try:
        return json.loads((wd / "job_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _active_jobs(name: str) -> list:
    """Live jobs referencing the dataset (one job at a time, but the gate
    must hold for every kind: prep stages write into the same folders)."""
    from app.backend import jobs as jm

    return [
        j
        for j in jm.list_jobs()
        if j.dataset == name and j.status in ("starting", "running")
    ]


def _checkpoint_files(out: Path) -> list[Path]:
    if not out.is_dir():
        return []
    return sorted(
        p for p in out.rglob("*.safetensors") if CHECKPOINT_SUFFIX.search(p.stem)
    )


def _run_states(ds_dir: Path) -> list[dict]:
    out = ds_dir / "out"
    runs = []
    for wd in _work_dirs(ds_dir):
        status = (_read_manifest(wd) or {}).get("status")
        stats = _area_stats(wd) or {"bytes": 0, "files": 0}
        runs.append(
            {
                "dir": wd.relative_to(out).as_posix(),
                "status": status,
                "finished": status == "completed",
                "bytes": stats["bytes"],
                "files": stats["files"],
            }
        )
    return runs


def cleanup_plan(name: str, target: str) -> dict:
    """What a cleanup action would remove: counts, bytes, warnings and
    blockers - the confirmation data, computed before anything runs."""
    ds_dir = dataset_dir(name)
    if target not in CLEANUP_TARGETS:
        raise HTTPException(400, f"unknown cleanup target: {target}")
    active = _active_jobs(name)
    blocked: str | None = (
        "a job is running for this dataset" if active else None
    )
    warnings: list[str] = []
    files = size = 0
    exists = False
    runs: list[dict] | None = None
    out = ds_dir / "out"

    if target == "downloads":
        stats = _area_stats(ds_dir / "downloads")
        exists = stats is not None
        if stats:
            files, size = stats["files"], stats["bytes"]
        if not (ds_dir / "img").is_dir():
            warnings.append(
                "img/ does not exist yet - downloads/ is the source media "
                "for prep; deleting it loses the originals unless you have "
                "a backup"
            )
    elif target == "scratch":
        stats = _area_stats(ds_dir / ".scratch")
        exists = stats is not None
        if stats:
            files, size = stats["files"], stats["bytes"]
        fullres = ds_dir / ".scratch" / "fullres"
        if fullres.is_dir() and any(fullres.iterdir()):
            warnings.append(
                ".scratch/fullres holds the crop-sweep originals - "
                "deleting .scratch/ removes the restore path"
            )
    elif target == "checkpoints":
        cps = _checkpoint_files(out)
        exists = bool(cps)
        files = len(cps)
        size = sum(p.stat().st_size for p in cps)
    elif target in ("work", "all-work"):
        runs = _run_states(ds_dir)
        if target == "work":
            stats = _area_stats(out / ".work")
            exists = stats is not None
            if stats:
                files, size = stats["files"], stats["bytes"]
            unfinished = [r["dir"] for r in runs if not r["finished"]]
            if unfinished:
                reason = "runs not finished: " + ", ".join(unfinished)
                blocked = f"{blocked}; {reason}" if blocked else reason
        else:
            eligible = [r for r in runs if r["finished"]]
            exists = bool(eligible)
            files = sum(r["files"] for r in eligible)
            size = sum(r["bytes"] for r in eligible)
            if not eligible:
                warnings.append("no finished runs to clean")

    return {
        "target": target,
        "exists": exists,
        "files": files,
        "bytes": size,
        "warnings": warnings,
        "blocked": blocked,
        "runs": runs,
    }


def _rmtree_report(path: Path) -> tuple[int, int]:
    stats = _area_stats(path)
    if stats is None:
        return 0, 0
    shutil.rmtree(path)
    return stats["bytes"], stats["files"]


def run_cleanup(name: str, target: str) -> dict:
    """Execute a cleanup action; the plan carries the confirmation data
    and the blockers (409) and absence (404) guards."""
    plan = cleanup_plan(name, target)
    if plan["blocked"]:
        raise HTTPException(409, plan["blocked"])
    if not plan["exists"]:
        raise HTTPException(404, f"nothing to clean: {target} is not present")
    ds_dir = dataset_dir(name)
    freed = removed = 0
    if target == "downloads":
        freed, removed = _rmtree_report(ds_dir / "downloads")
    elif target == "scratch":
        freed, removed = _rmtree_report(ds_dir / ".scratch")
    elif target == "checkpoints":
        for p in _checkpoint_files(ds_dir / "out"):
            freed += p.stat().st_size
            p.unlink()
            removed += 1
    elif target == "work":
        freed, removed = _rmtree_report(ds_dir / "out" / ".work")
    elif target == "all-work":
        for run in plan["runs"] or []:
            if run["finished"]:
                f, n = _rmtree_report(ds_dir / "out" / run["dir"])
                freed += f
                removed += n
    return {"target": target, "freed_bytes": freed, "files_removed": removed}