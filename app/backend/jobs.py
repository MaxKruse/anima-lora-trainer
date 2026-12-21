"""Job manager: supervised training subprocesses with live progress.

Training runs as a `scripts/train.py` subprocess (crash-isolated from the
web server, cleanly tree-killable). Progress is read from the job manifest
the training run writes (authoritative step/phase/loss, updated every 20
steps) plus tensorboard events (live loss curve, read every 2s).

All job state is in-memory. Across backend restarts, incomplete runs are
re-surfaced from their manifests on disk (read-only); restarting one is just
starting a new train job for the same dataset + name (an incomplete run
restarts its single Automagic3 run from the beginning).
"""

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from app.backend import config
from app.backend import job_logs
from app.backend import job_records
from app.backend import job_scan
from app.backend.config import DATASETS_DIR, JOBS_DIR, PROJECT_ROOT
from app.backend.job_errors import JobSpawnError
from app.backend.job_progress import parse_model_progress
from app.backend.job_runtime import (
    Job,
    kill_tree,
    read_json,
    stream_lines,
)

_GRACE_AFTER_CANCEL = 20  # seconds before the process tree is killed
_NON_COOPERATIVE_GRACE = 2.0  # Rust sidecars cannot poll the cancel file


_JOBS: dict[str, Job] = {}
_JOBS_LOCK = threading.RLock()


def get_job(job_id: str) -> Job | None:
    with _JOBS_LOCK:
        return _JOBS.get(job_id)


def list_jobs() -> list[Job]:
    """Live jobs first (newest first), then disk-rebuilt ones."""
    with _JOBS_LOCK:
        return sorted(_JOBS.values(), key=lambda j: j.started_at, reverse=True)


def running_train_job() -> Job | None:
    with _JOBS_LOCK:
        for j in _JOBS.values():
            if j.kind == "train" and j.status in ("starting", "running") and not j.disk_job:
                return j
    return None


def active_kind_job(kind: str) -> Job | None:
    """A live job of the given kind - the one-at-a-time gate for the
    non-GPU serialised work (base model downloads)."""
    with _JOBS_LOCK:
        for j in _JOBS.values():
            if j.kind == kind and j.status in ("starting", "running") and not j.disk_job:
                return j
    return None


def active_jobs_for_dataset(dataset: str) -> list[Job]:
    """Live jobs referencing a dataset - the guard for dataset-level
    destructive actions (delete, cleanup, restore originals)."""
    with _JOBS_LOCK:
        return [
            j
            for j in _JOBS.values()
            if j.dataset == dataset and j.status in ("starting", "running")
        ]


# One-GPU gate. train_start reserves the slot atomically (check+set under
# _JOBS_LOCK) before spawning, so two concurrent POSTs cannot both pass the
# old check-then-spawn. Released once the job is on its way; from then on the
# live job itself answers 409 (running_train_job).
_TRAIN_RESERVED = False


def reserve_train_slot() -> bool:
    """Claim the single training slot; False if it is already taken."""
    global _TRAIN_RESERVED
    with _JOBS_LOCK:
        if _TRAIN_RESERVED or running_train_job() is not None:
            return False
        _TRAIN_RESERVED = True
        return True


def release_train_slot() -> None:
    global _TRAIN_RESERVED
    with _JOBS_LOCK:
        _TRAIN_RESERVED = False


# ── Manifest polling ─────────────────────────────────────────────────────

def _discover_manifests(job: Job) -> list[Path]:
    out_root = DATASETS_DIR / job.dataset / "out"
    if not out_root.is_dir():
        return []
    return [
        manifest
        for manifest in sorted(out_root.rglob("job_manifest.json"))
        if ".work" in manifest.parts
    ]


def _runs_from_manifests(job: Job, manifests: list[Path]) -> list[dict]:
    runs = []
    for manifest in manifests:
        if ".work" not in manifest.parts:
            continue
        data = read_json(manifest)
        if data is None or data.get("studio_job_id") != job.id:
            continue
        try:
            mtime = manifest.stat().st_mtime
        except OSError:
            continue  # manifest vanished between rglob and stat (re-run cleanup)
        runs.append(
            {
                "name": data.get("jobId"),
                "status": data.get("status"),
                "phase": data.get("phase", 0),
                "phase_count": data.get("phase_count", 0),
                "step": data.get("current_step", 0),
                "total": data.get("total_steps", 0),
                "avg_loss": data.get("avg_loss"),
                "updated": mtime,
                "work_dir": str(manifest.parent),
            }
        )
    runs.sort(key=lambda r: r["updated"], reverse=True)
    return runs


def _collect_runs(job: Job, rescan: bool = False) -> None:
    """Refresh only manifests written for this Studio job.

    Known manifest paths are reused every tick; a full rglob only happens
    on the first poll, after a run finishes (the next plan run may start),
    or when the caller asks for a final refresh.
    """
    if rescan or job._manifest_paths is None:
        job._manifest_paths = _discover_manifests(job)
    runs = _runs_from_manifests(job, job._manifest_paths)
    if not rescan and (not runs or all(run["status"] != "running" for run in runs)):
        job._manifest_paths = _discover_manifests(job)
        runs = _runs_from_manifests(job, job._manifest_paths)
    job.runs = runs


def _refresh_loss(job: Job) -> None:
    """Live loss + lr curves from the current run's TB events (current phase).

    The work dir's .tb_logs tree also holds timestamp dirs from earlier
    runs in the same dataset (resumes, re-runs); only the dir created for
    this job counts. TB buffers writes, so a freshly started phase may
    have no events file yet - that is a legitimate empty curve.
    """
    if not job.runs:
        return
    active = job.runs[0]
    if active["status"] != "running":
        return
    phase_dir = Path(active["work_dir"]) / ".tb_logs" / f"phase{active['phase'] + 1}"
    if not phase_dir.is_dir():
        return
    try:
        fresh = [
            d
            for d in phase_dir.iterdir()
            if d.is_dir() and d.stat().st_mtime >= job.started_at - 120
        ]
    except OSError:
        return  # phase dir vanished mid-poll (run directory cleaned up)
    if not fresh:
        return
    newest = max(fresh, key=lambda d: d.stat().st_mtime)
    try:
        from scripts.training_chart import _find_events_file, parse_tensorboard_events

        events_path = _find_events_file(newest)
        if events_path is None:
            return
        stat = events_path.stat()
        stamp = (str(events_path), stat.st_mtime_ns, stat.st_size)
        if stamp == job._tb_stamp:
            return
        steps, losses, lrs = parse_tensorboard_events(newest)
    except Exception:
        return
    job._tb_stamp = stamp
    job.loss = list(zip(steps, losses))
    job.lr = list(zip(steps, lrs))


def _poll_manifests(job: Job, stop: threading.Event) -> None:
    tick = 0
    while not stop.is_set() and job._process is not None:
        tick += 1
        _collect_runs(job)
        if tick % 2 == 0:
            _refresh_loss(job)
        # Progress bar at 1 Hz; the loss curve piggybacks every 4th tick.
        # The starting→running transition lives in _watch_process (all jobs).
        job.emit("status", view=job.view(include_loss=tick % 4 == 0))
        if stop.wait(1.0):
            return
    _collect_runs(job)


# ── Finalization ─────────────────────────────────────────────────────────

def _publish_terminal(job: Job, status: str, error: str | None) -> None:
    """Publish order: terminal status first, then the terminal snapshot, and
    only then finished_at. Readers key on finished_at != None to decide the
    job is over (the SSE loop yields done). With finished_at set last they
    can never observe a finished job that still reports "running"."""
    with job._cond:
        job.status = status
        job.error = error
        job.note_transition(status)
        terminal_view = job.view(include_loss=True)
    job.emit("status", view=terminal_view)
    with job._cond:
        job.finished_at = time.time()
        job._cond.notify_all()


def _finish_terminal(job: Job) -> None:
    """Stop the poller, run on_finish once, persist the record and apply
    retention."""
    # Terminal: stop the manifest poller (train jobs). It emits a status
    # snapshot every second and would otherwise run for the rest of the
    # backend's life, churning events and waking SSE clients forever.
    if job._stop_evt is not None:
        job._stop_evt.set()
    on_finish = job.on_finish
    if on_finish is not None:
        job.on_finish = None  # fire exactly once
        try:
            on_finish(job)
        except Exception as e:
            print(f"[studio] on_finish for job {job.id} failed: {e}", file=sys.stderr)
    # Persist the terminal record (the history survives restarts) and keep
    # the jobs dir within its caps; live jobs keep their records.
    if job._log_writer is not None:
        job._log_writer.close()
        job._log_writer = None
    job_records.write_record(job, JOBS_DIR, log_file=f"logs/{job.id}.log")
    with _JOBS_LOCK:
        live = frozenset(
            j.id for j in _JOBS.values() if j.status in ("starting", "running")
        )
    job_records.enforce_retention(JOBS_DIR, keep_ids=live)


def _fail_job(job: Job, error: str) -> None:
    """Finalize a job as failed without waiting on a process (spawn or
    watcher failure), keeping the terminal publish order intact."""
    if job.finished_at is not None:
        return
    _publish_terminal(job, "failed", error)
    _finish_terminal(job)


def _failure_error(job: Job) -> str:
    tail = job.tail_lines(5)
    return "\n".join(tail) if tail else f"exit code {job.exit_code}"


def _terminal_outcome(job: Job, cancelled: bool) -> tuple[str, str | None]:
    statuses = [r["status"] for r in job.runs]
    if cancelled:
        # A cancel was requested; the manifest may still say "running" if
        # the tree had to be force-killed before kohya noticed the signal.
        return "cancelled", None
    if job.runs:
        # Training job: the manifests are authoritative.
        if all(s == "completed" for s in statuses):
            return "completed", None
        return "failed", _failure_error(job)
    if job.exit_code == 0:
        # Sidecar job (no manifests): exit code is authoritative.
        return "completed", None
    return "failed", _failure_error(job)


def _finalize(job: Job, cancelled: bool) -> None:
    if job.finished_at is not None:
        return
    if job._process is not None:
        try:
            job.exit_code = job._process.wait(timeout=5)
        except Exception:
            pass
    # The stdout reader may still hold the last lines in the pipe; join it
    # before deriving the error tail so failures report the real message.
    reader = job._reader_thread
    if reader is not None and reader is not threading.current_thread():
        reader.join(timeout=2.0)
    if job.kind == "train":
        # Final manifest refresh: a fast run (the run already complete,
        # an instant skip) can exit inside the poller's 1s tick window,
        # before the poller collected the final statuses. The manifests are
        # authoritative for training.
        _collect_runs(job, rescan=True)
    status, error = _terminal_outcome(job, cancelled)
    _publish_terminal(job, status, error)
    _finish_terminal(job)


def is_cooperative_job(job: Job) -> bool:
    """True when the child is a Python script that can poll its cancel file.

    Rust sidecars (download, enhance) cannot observe it, so waiting the full
    cooperative grace for them is pointless."""
    if not job.command:
        return job.kind in ("train", "models")
    return os.path.normcase(str(job.command[0])) == os.path.normcase(sys.executable)


def cancel_grace_for(job: Job) -> float:
    """How long the watcher waits after a cancel before killing the tree."""
    if is_cooperative_job(job):
        return _GRACE_AFTER_CANCEL
    return min(_GRACE_AFTER_CANCEL, _NON_COOPERATIVE_GRACE)


def _wait_for_exit(job: Job, grace: float) -> None:
    """Wait up to *grace* seconds, returning early once the process exits."""
    deadline = time.monotonic() + grace
    while job._process is not None and job._process.poll() is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.25, remaining))


def _watch_loop(job: Job, stop: threading.Event, cancelled: threading.Event) -> None:
    while not stop.is_set():
        if job._process is None or job._process.poll() is not None:
            _finalize(job, cancelled.is_set())
            return
        if job.status == "starting":
            # Process confirmed alive; move out of the transient "starting"
            # state. This watcher runs for every job (train + sidecar), so
            # download/prep jobs no longer display "starting" for their whole
            # life - the old transition only ran inside _poll_manifests, which
            # start_sidecar never spawns.
            with job._cond:
                job.status = "running"
                job.note_transition("running")
                running_view = job.view(include_loss=True)
            job.emit("status", view=running_view)
        if cancelled.is_set():
            # Give the cooperative cancel (jobs/<job-id>.cancel) its grace
            # window to land, then kill the tree. Non-cooperative sidecars
            # get only the short grace (cancel_grace_for).
            _wait_for_exit(job, cancel_grace_for(job))
            if job._process.poll() is None:
                kill_tree(job._process)
            continue
        stop.wait(0.5)


def _watch_process(job: Job, stop: threading.Event, cancelled: threading.Event) -> None:
    try:
        _watch_loop(job, stop, cancelled)
    except Exception as exc:
        # Never let a watcher crash leave the job starting/running forever.
        if job._process is not None and job._process.poll() is None:
            try:
                kill_tree(job._process)
            except Exception:
                pass
        _fail_job(job, f"job watcher failed: {exc}")


# ── Starting jobs ────────────────────────────────────────────────────────

def _spawn_error(job: Job, exc: Exception) -> JobSpawnError:
    """Terminal-fail a job whose process could not spawn; returns the error
    to raise."""
    message = f"failed to start job: {exc}"
    try:
        _fail_job(job, message)
    except Exception as finalize_exc:
        print(
            f"[studio] spawn-failure finalize for job {job.id} failed: "
            f"{finalize_exc}",
            file=sys.stderr,
        )
    return JobSpawnError(message)


def _spawn(
    job: Job, cmd: list[str], cwd: Path, extra_env: dict[str, str] | None = None
) -> None:
    """Start the job's process and the reader/watcher threads."""
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    # scripts/train.py resolves its base models through ANIMA_MODELS_DIR
    # (docs/adr/0003); hand training children the directory the backend just
    # checked in preflight (settings resolve per call, so this also applies
    # a models-folder change without a restart).
    env = {**os.environ, "ANIMA_STUDIO_JOB_ID": job.id}
    if extra_env:
        env.update(extra_env)
    if job.kind == "train":
        env["ANIMA_MODELS_DIR"] = str(config.models_dir())
    try:
        job._process = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=creationflags,
            start_new_session=os.name != "nt",
            env=env,
        )
    except Exception as exc:
        raise _spawn_error(job, exc) from exc
    stop = threading.Event()
    cancelled = threading.Event()
    job._cancelled_evt = cancelled
    job._stop_evt = stop
    job.emit("status", view=job.view())
    job.emit("log", line="$ " + " ".join(cmd))

    # Tee every streamed line to the job's log file (0.13 history).
    writer = job_logs.JobLogWriter(job_records.log_path(JOBS_DIR, job.id))
    job._log_writer = writer

    def sink(line: str) -> None:
        job.add_line(line)
        writer.write(line)
        if job.kind == "models":
            progress = parse_model_progress(line)
            if progress is not None:
                with job._cond:
                    job.progress = progress
                job.emit("status", view=job.view(include_loss=False))

    reader = threading.Thread(
        target=stream_lines,
        args=(job._process.stdout, sink, stop),
        daemon=True,
        name=f"job-{job.id}-stream",
    )
    job._reader_thread = reader
    reader.start()
    threading.Thread(
        target=_watch_process,
        args=(job, stop, cancelled),
        daemon=True,
        name=f"job-{job.id}-watch",
    ).start()


def start_sidecar(
    kind: str,
    label: str,
    cmd: list[str],
    dataset: str = "",
    chain_id: str | None = None,
    chain_stages: list[str] | None = None,
    chain_index: int = 0,
    extra_env: dict[str, str] | None = None,
) -> Job:
    """Track an external process (Rust tools, python prep scripts) by its
    stdout only - no manifest, no GPU. One stage of a chained pipeline
    can set job.on_finish to continue with the next stage."""
    job = Job(
        id=f"{kind}-{uuid.uuid4().hex[:8]}",
        kind=kind,
        label=label,
        dataset=dataset,
        training_type="",
        lora_names=[],
        command=cmd,
        chain_id=chain_id,
        chain_stages=chain_stages or [],
        chain_index=chain_index,
    )
    with _JOBS_LOCK:
        _JOBS[job.id] = job
    job.note_transition(job.status)
    job_records.write_record(job, JOBS_DIR, log_file=f"logs/{job.id}.log")
    _spawn(job, cmd, PROJECT_ROOT, extra_env=extra_env)
    return job


def start_failed_sidecar(
    kind: str,
    label: str,
    dataset: str,
    error: str,
    chain_id: str,
    chain_stages: list[str],
    chain_index: int = 0,
) -> Job:
    """Create a terminal job for a chain failure before a process starts."""
    job = Job(
        id=f"{kind}-{uuid.uuid4().hex[:8]}",
        kind=kind,
        label=label,
        dataset=dataset,
        training_type="",
        lora_names=[],
        command=[],
        status="failed",
        finished_at=time.time(),
        error=error,
        chain_id=chain_id,
        chain_stages=chain_stages,
        chain_index=chain_index,
        chain_error=error,
    )
    with _JOBS_LOCK:
        _JOBS[job.id] = job
    job.note_transition("failed")
    job_records.write_record(job, JOBS_DIR)
    job.emit("status", view=job.view())
    return job


def chain_jobs(chain_id: str) -> list[Job]:
    with _JOBS_LOCK:
        return [job for job in _JOBS.values() if job.chain_id == chain_id]


def remove_jobs_for_dataset(dataset: str) -> int:
    """Drop the records of a deleted dataset. Only terminal records are
    removable: delete_dataset refuses while any job references the
    dataset as starting/running, so nothing live is lost here."""
    with _JOBS_LOCK:
        stale = [
            job_id
            for job_id, job in _JOBS.items()
            if job.dataset == dataset and job.status not in ("starting", "running")
        ]
        for job_id in stale:
            del _JOBS[job_id]
    return len(stale)


def _plan_lora_labels(args: list[str]) -> list[str]:
    """Run-plan labels resolved from the --run-plan arg, using the trainer's
    rule: the explicit label, else A..Z then numbers (PLAN_RUN_LABELS)."""
    from scripts.naming import PLAN_RUN_LABELS

    if "--run-plan" not in args:
        return []
    try:
        runs = json.loads(args[args.index("--run-plan") + 1])["runs"]
    except (ValueError, TypeError, KeyError, IndexError):
        return []  # unparseable plan: the trainer answers with its own error
    labels = []
    for i, run in enumerate(runs):
        label = str(run.get("label") or "").strip() if isinstance(run, dict) else ""
        labels.append(label or (PLAN_RUN_LABELS[i] if i < len(PLAN_RUN_LABELS) else str(i + 1)))
    return labels


def _train_lora_names(training_type: str, name: str, args: list[str]) -> list[str]:
    """Resolve the base output and independent run-plan output names."""
    base_name = name
    if "--name" in args:
        base_name = args[args.index("--name") + 1]
    names = [base_name]
    names += [f"{base_name}-{label}" for label in _plan_lora_labels(args)]
    return names


def start_training(
    dataset: str,
    training_type: str,
    name: str,
    args: list[str],
    request: dict | None = None,
) -> Job:
    """Spawn scripts/train.py and track it. `args` are the CLI flags."""
    lora_names = _train_lora_names(training_type, name, args)
    # Clear stale cancel requests first: a cancel file left by an earlier run
    # of the same name would otherwise kill this one (the trainer only
    # unlinks its own cancel files at run start).
    for lora_name in lora_names:
        (JOBS_DIR / f"{lora_name}.cancel").unlink(missing_ok=True)

    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "train.py"), *args]
    job = Job(
        id=f"train-{uuid.uuid4().hex[:8]}",
        kind="train",
        label=f"{name} ({training_type})",
        dataset=dataset,
        training_type=training_type,
        lora_names=lora_names,
        command=cmd,
        request=request,
    )
    with _JOBS_LOCK:
        _JOBS[job.id] = job
    job.note_transition(job.status)
    job_records.write_record(job, JOBS_DIR, log_file=f"logs/{job.id}.log")
    _spawn(job, cmd, PROJECT_ROOT)
    threading.Thread(
        target=_poll_manifests,
        args=(job, job._stop_evt),
        daemon=True,
        name=f"job-{job.id}-poll",
    ).start()
    return job


def cancel_job(job_id: str) -> bool:
    """Request a cooperative cancel; the watcher force-kills after grace."""
    job = _JOBS.get(job_id)
    if job is None:
        return False
    if job.disk_job or job.status not in ("starting", "running"):
        return False
    names = list(job.lora_names)
    if job.kind != "train":
        # Prep stages, the dataset downloader and the model downloader poll
        # jobs/<job-id>.cancel (ADR 0002); only training reads the
        # <lora-name>.cancel files.
        names.append(job.id)
    # A fresh install may not have the jobs dir yet (the data root's
    # jobs/ only appears on first use): create it instead of letting the
    # touch fail silently and dropping the cancel request.
    try:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    for name in names:
        try:
            (JOBS_DIR / f"{name}.cancel").touch()
        except OSError:
            pass
    job.emit("log", line="cancel requested (jobs/<name>.cancel written)")
    if job._cancelled_evt is not None:
        job._cancelled_evt.set()
    return True


# ── Startup: dead artifacts and interrupted runs ────────────────────────

def sweep_stale_artifacts() -> None:
    """Delete dead job-*.json files from the jobs dir (see job_scan)."""
    job_scan.sweep_stale_artifacts(JOBS_DIR)


# ── Disk scan: surface runs from manifests across restarts ──────────────

def scan_disk_jobs() -> None:
    """Register read-only jobs for incomplete/recent manifests (see job_scan)."""
    job_scan.scan_disk_jobs(DATASETS_DIR, _JOBS, _JOBS_LOCK)


def load_persisted_jobs() -> None:
    """Startup reconciliation (0.13): persisted records seed the Jobs
    list (terminal history plus interrupted entries for records left
    non-terminal), then the manifest scan fills the gaps the records do
    not cover - runs started outside the backend (CLI) and legacy
    installs without records."""
    jobs, coverage = job_records.load_records(JOBS_DIR)
    with _JOBS_LOCK:
        for job in jobs:
            _JOBS.setdefault(job.id, job)
    job_scan.scan_disk_jobs(DATASETS_DIR, _JOBS, _JOBS_LOCK, coverage)
