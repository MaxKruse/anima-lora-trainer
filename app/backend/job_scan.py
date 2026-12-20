"""Startup reconciliation: dead job artifacts and interrupted runs on disk."""

import sys
import time
from pathlib import Path

from app.backend.job_runtime import Job, read_json


def sweep_stale_artifacts(jobs_dir: Path) -> None:
    """Delete dead job-*.json files from the jobs dir.

    An old per-job manifest scheme wrote state there; nothing writes that
    format anymore. The 0.13 persisted job records are `<job-id>.json`
    (train-/prep-/download-/models- prefixes, never `job-`), so this sweep
    cannot touch them; .cancel files, records and logs/ all survive a
    backend restart.
    """
    for stale in jobs_dir.glob("job-*.json"):
        try:
            stale.unlink()
        except OSError as e:
            print(f"[studio] could not remove stale artifact {stale}: {e}", file=sys.stderr)


def scan_disk_jobs(
    datasets_dir: Path,
    registry: dict[str, Job],
    lock,
    coverage=None,
) -> None:
    """Register read-only jobs for incomplete/recent manifests.

    Called once at backend startup so the Jobs page shows runs that were
    interrupted by a restart (and their resume point). `coverage` (a
    job_records.Coverage) suppresses manifests a persisted job record
    already describes - the records are the primary history since 0.13;
    this scan keeps covering CLI runs and legacy installs.
    """
    if not datasets_dir.is_dir():
        return
    # Downloads that died with their backend: the manifest the downloader
    # writes says "running" forever if the process was killed mid-run.
    for manifest in sorted(datasets_dir.glob("*/downloads/download_job.json")):
        data = read_json(manifest)
        if data is None or data.get("status") != "running":
            continue
        dataset = manifest.relative_to(datasets_dir).parts[0]
        if coverage is not None and dataset in coverage.downloads:
            continue  # a persisted record already describes this download
        job = Job(
            id=f"disk-download-{dataset}-{manifest.stat().st_mtime:.0f}",
            kind="download",
            label=f"download {dataset} (interrupted)",
            dataset=dataset,
            training_type="",
            lora_names=[],
            command=[],
            status="failed",
            error="download interrupted - the app or backend was closed mid-run",
            disk_job=True,
        )
        # Terminal snapshot: nothing will ever finalize a disk job, and SSE
        # streams end as soon as finished_at is set.
        job.finished_at = time.time()
        with lock:
            registry[job.id] = job
        job.emit("status", view=job.view())
    for manifest in sorted(datasets_dir.rglob("job_manifest.json")):
        if ".work" not in manifest.parts:
            continue
        data = read_json(manifest)
        if data is None or data.get("status") not in ("running", "failed", "cancelled"):
            continue
        dataset = manifest.relative_to(datasets_dir).parts[0]
        name = data.get("jobId", "?")
        if coverage is not None and (
            data.get("studio_job_id") in coverage.ids
            or (dataset, name) in coverage.pairs
        ):
            continue  # a persisted record already describes this run
        # A manifest left at "running" means the process that wrote it died
        # (app/backend killed mid-run, machine reboot) - nothing is running
        # any more. Surface it as interrupted/failed, like the download scan
        # above. Claiming "running" here blocks window close forever: the
        # desktop shell minimizes instead of closing while any job reports
        # starting/running.
        interrupted = data.get("status") == "running"
        job = Job(
            id=f"disk-{dataset}-{name}-{manifest.stat().st_mtime:.0f}",
            kind="train",
            label=f"{name} (interrupted)",
            dataset=dataset,
            training_type=(data.get("params") or {}).get("training_type", "?"),
            lora_names=[name],
            command=[],
            status="failed" if interrupted else data.get("status"),
            error=(
                "training interrupted - the app or backend was closed mid-run"
                if interrupted
                else None
            ),
            disk_job=True,
        )
        job.finished_at = time.time()  # terminal snapshot, ends SSE streams
        job.runs = [
            {
                "name": name,
                "status": "failed" if interrupted else data.get("status"),
                "phase": data.get("phase", 0),
                "phase_count": data.get("phase_count", 0),
                "step": data.get("current_step", 0),
                "total": data.get("total_steps", 0),
                "avg_loss": data.get("avg_loss"),
                "updated": manifest.stat().st_mtime,
                "work_dir": str(manifest.parent),
            }
        ]
        with lock:
            registry[job.id] = job
        job.emit("status", view=job.view())
