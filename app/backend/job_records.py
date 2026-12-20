"""Persisted job records: the job history survives backend restarts.

Every job the backend starts writes a record under the jobs dir
(``<jobs>/<job-id>.json``): metadata, status transitions, the final
runs/curves snapshot, the error tail, and its log file path. At startup
the records seed the Jobs list; a record left non-terminal means the
process died with the backend - it surfaces as interrupted, labelled
like the manifest-scan entries they complement (the manifest scan keeps
covering runs started outside the backend, e.g. the CLI).

Retention caps the record count and the total jobs-dir size, evicting
oldest first; live jobs are never evicted (they pass their ids as
``keep_ids``). Cancel files are never touched.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from app.backend.job_runtime import Job, read_json
from scripts.util import write_json

TERMINAL = ("completed", "failed", "cancelled")

SCHEMA_VERSION = 1

MAX_JOB_RECORDS = 200
MAX_JOBS_BYTES = 500 * 1024 * 1024  # records + per-job logs together


@dataclass
class Coverage:
    """What the manifest scan must not re-surface: every run a record
    already describes (by studio job id, by dataset + LoRA name, or -
    for downloads - by dataset)."""

    ids: set[str] = field(default_factory=set)
    pairs: set[tuple[str, str]] = field(default_factory=set)
    downloads: set[str] = field(default_factory=set)


def log_path(jobs_dir: Path, job_id: str) -> Path:
    """The per-job log file for a job id (under <jobs>/logs/)."""
    return Path(jobs_dir) / "logs" / f"{job_id}.log"


def record_path(jobs_dir: Path, job_id: str) -> Path:
    return Path(jobs_dir) / f"{job_id}.json"


def write_record(job: Job, jobs_dir: Path, log_file: str | None = None) -> Path:
    """Persist one job record (atomic write); returns the record path."""
    jobs_dir = Path(jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    transitions = [list(t) for t in job._transitions]
    if not transitions or transitions[0][0] != "starting":
        transitions.insert(0, ["starting", job.started_at])
    payload = {
        "schema_version": SCHEMA_VERSION,
        "id": job.id,
        "kind": job.kind,
        "label": job.label,
        "dataset": job.dataset,
        "training_type": job.training_type,
        "lora_names": list(job.lora_names),
        "command": list(job.command),
        "request": (
            dict(job.request) if isinstance(job.request, dict) else None
        ),
        "progress": (
            dict(job.progress) if isinstance(job.progress, dict) else None
        ),
        "status": job.status,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "transitions": transitions,
        "runs": list(job.runs),
        "loss": [list(p) for p in job.loss],
        "lr": [list(p) for p in job.lr],
        "exit_code": job.exit_code,
        "error": job.error,
        "chain": (
            {
                "id": job.chain_id,
                "stages": list(job.chain_stages),
                "index": job.chain_index,
                "error": job.chain_error,
            }
            if job.chain_id
            else None
        ),
        "log_file": log_file,
    }
    path = record_path(jobs_dir, job.id)
    write_json(path, payload)
    return path


def _to_job(data: dict) -> Job | None:
    """One record file -> a read-only Job, or None when unusable."""
    job_id = data.get("id")
    kind = data.get("kind")
    status = data.get("status")
    if not isinstance(job_id, str) or not isinstance(kind, str) \
            or not isinstance(status, str):
        return None
    chain = data.get("chain") if isinstance(data.get("chain"), dict) else {}
    job = Job(
        id=job_id,
        kind=kind,
        label=str(data.get("label") or job_id),
        dataset=str(data.get("dataset") or ""),
        training_type=str(data.get("training_type") or ""),
        lora_names=[str(n) for n in data.get("lora_names") or []],
        command=[str(c) for c in data.get("command") or []],
        status=status,
        started_at=float(data.get("started_at") or 0.0),
        finished_at=(
            float(data["finished_at"])
            if isinstance(data.get("finished_at"), (int, float))
            else None
        ),
        runs=list(data.get("runs") or []),
        loss=[(int(p[0]), float(p[1])) for p in data.get("loss") or []],
        lr=[(int(p[0]), float(p[1])) for p in data.get("lr") or []],
        exit_code=(
            int(data["exit_code"])
            if isinstance(data.get("exit_code"), int)
            else None
        ),
        error=data.get("error") if isinstance(data.get("error"), str) else None,
        request=(
            dict(data["request"])
            if isinstance(data.get("request"), dict)
            else None
        ),
        progress=(
            dict(data["progress"])
            if isinstance(data.get("progress"), dict)
            else None
        ),
        disk_job=True,
        chain_id=chain.get("id") if isinstance(chain.get("id"), str) else None,
        chain_stages=[str(s) for s in chain.get("stages") or []],
        chain_index=int(chain.get("index") or 0) if chain else 0,
        chain_error=(
            chain.get("error") if isinstance(chain.get("error"), str) else None
        ),
    )
    job._transitions = [list(t) for t in data.get("transitions") or []]
    if status not in TERMINAL:
        # The record was left non-terminal: the process that wrote it died
        # (backend killed, machine reboot). Same treatment as the manifest
        # scan: interrupted/failed, never running.
        job.status = "failed"
        job.finished_at = job.finished_at or time.time()
        job.error = (
            f"{kind} interrupted - the app or backend was closed mid-run"
        )
        job.label = f"{job.label} (interrupted)"
        job._transitions.append(["interrupted", job.finished_at])
    return job


def _persist_interrupted(path: Path, data: dict, job: Job) -> None:
    """Write the interrupted terminal state back over a non-terminal
    record. Every other field (request, log_file, runs, ...) stays as
    stored, and a legacy record without schema_version is stamped with the
    current version; a failed write must not block startup - the in-memory
    entry still surfaces the interruption."""
    updated = {
        **data,
        "schema_version": data.get("schema_version", SCHEMA_VERSION),
        "status": job.status,
        "finished_at": job.finished_at,
        "error": job.error,
        "label": job.label,
        "transitions": [list(t) for t in job._transitions],
    }
    try:
        write_json(path, updated)
    except OSError:
        pass


def load_records(jobs_dir: Path) -> tuple[list[Job], Coverage]:
    """All readable records as read-only Jobs + the coverage the manifest
    scan needs to avoid duplicating them."""
    jobs_dir = Path(jobs_dir)
    jobs: list[Job] = []
    coverage = Coverage()
    if not jobs_dir.is_dir():
        return jobs, coverage
    for path in sorted(jobs_dir.glob("*.json")):
        data = read_json(path)
        if not isinstance(data, dict):
            continue
        job = _to_job(data)
        if job is None:
            continue
        if data.get("status") not in TERMINAL:
            _persist_interrupted(path, data, job)
        jobs.append(job)
        coverage.ids.add(job.id)
        for name in job.lora_names:
            coverage.pairs.add((job.dataset, name))
        if job.kind == "download":
            coverage.downloads.add(job.dataset)
    return jobs, coverage


def enforce_retention(jobs_dir: Path, keep_ids: frozenset[str] = frozenset()) -> int:
    """Evict oldest records (+ their logs) until the jobs dir is within
    the caps. Live jobs are never evicted: they have no record yet, and
    ``keep_ids`` protects anything the caller still considers live.
    Cancel files and non-record files are never touched."""
    jobs_dir = Path(jobs_dir)
    if not jobs_dir.is_dir():
        return 0
    entries: list[tuple[float, Path, bool]] = []  # (stamp, path, evictable)
    for path in sorted(jobs_dir.glob("*.json")):
        data = read_json(path)
        if not isinstance(data, dict) or not isinstance(data.get("id"), str):
            continue
        try:
            started = data.get("started_at")
            stamp = (
                float(started)
                if isinstance(started, (int, float))
                else path.stat().st_mtime
            )
        except OSError:
            stamp = path.stat().st_mtime
        entries.append((stamp, path, data["id"] not in keep_ids))
    entries.sort(key=lambda e: e[0])
    removed = 0

    def dir_bytes() -> int:
        return sum(p.stat().st_size for p in jobs_dir.rglob("*") if p.is_file())

    def evict(path: Path) -> None:
        nonlocal removed
        data = read_json(path) or {}
        log = data.get("log_file")
        try:
            path.unlink()
        except OSError:
            return
        removed += 1
        if isinstance(log, str):
            try:
                (jobs_dir / log).unlink(missing_ok=True)
            except OSError:
                pass

    # Kept (live) records count against the caps but are never evicted.
    evictable = [e for e in entries if e[2]]
    count = len(entries)
    while count > MAX_JOB_RECORDS and evictable:
        evict(evictable.pop(0)[1])
        count -= 1
    while evictable and dir_bytes() > MAX_JOBS_BYTES:
        evict(evictable.pop(0)[1])
        count -= 1
    # Orphan logs (their records are already gone) as a last resort.
    logs_dir = jobs_dir / "logs"
    if dir_bytes() > MAX_JOBS_BYTES and logs_dir.is_dir():
        for log in sorted(logs_dir.glob("*.log"), key=lambda p: p.stat().st_mtime):
            if dir_bytes() <= MAX_JOBS_BYTES:
                break
            try:
                log.unlink()
                removed += 1
            except OSError:
                break
    return removed
