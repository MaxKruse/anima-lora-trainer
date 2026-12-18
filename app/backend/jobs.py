"""Job manager: supervised training subprocesses with live progress.

Training runs as a `scripts/train.py` subprocess (crash-isolated from the
web server, cleanly tree-killable). Progress is read from the job manifest
the training run writes (authoritative step/phase/loss, updated every 20
steps) plus tensorboard events (live loss curve, read every 2s).

All job state is in-memory. Across backend restarts, incomplete runs are
re-surfaced from their manifests on disk (read-only); resuming one is just
starting a new train job for the same dataset + name (the CLI auto-resumes
completed phases).
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from app.backend.config import DATASETS_DIR, JOBS_DIR, PROJECT_ROOT

_LOG_CAP = 3000
_EVENT_CAP = 5000
_GRACE_AFTER_CANCEL = 20  # seconds before the process tree is killed


@dataclass
class Job:
    id: str
    kind: str  # "train"
    label: str
    dataset: str
    training_type: str
    lora_names: list[str]  # cancel-file names (base, plus -SweepN for sweeps)
    command: list[str]
    status: str = "starting"  # starting|running|completed|failed|cancelled
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    runs: list[dict] = field(default_factory=list)
    loss: list[tuple[int, float]] = field(default_factory=list)
    lr: list[tuple[int, float]] = field(default_factory=list)
    exit_code: int | None = None
    error: str | None = None
    disk_job: bool = False  # read-only, rebuilt from a manifest on disk
    chain_id: str | None = None
    chain_stages: list[str] = field(default_factory=list)
    chain_index: int = 0
    chain_error: str | None = None

    _process: "subprocess.Popen | None" = None
    _lines: deque = field(default_factory=lambda: deque(maxlen=_LOG_CAP))
    _events: deque = field(default_factory=lambda: deque(maxlen=_EVENT_CAP))
    _event_seq: int = 0
    _cond: "threading.Condition" = field(default_factory=threading.Condition)
    # Set once the job finalizes: the manifest poller (train jobs) stops on
    # it, so a finished job goes quiet instead of emitting status snapshots
    # at 1 Hz for the rest of the backend's life.
    _stop_evt: "threading.Event | None" = None
    # Pipeline chaining: called once with the finished job (prep stages).
    on_finish: "Callable[[Job], None] | None" = None

    def emit(self, event_type: str, **data) -> None:
        """Append an SSE event (log line or status snapshot)."""
        with self._cond:
            self._event_seq += 1
            self._events.append({"seq": self._event_seq, "type": event_type, **data})
            self._cond.notify_all()

    def add_line(self, line: str) -> None:
        if not line:
            return
        self._lines.append(line)
        self.emit("log", line=line)

    def tail_lines(self, n: int = 200) -> list[str]:
        return list(self._lines)[-n:]

    def event_count(self) -> int:
        with self._cond:
            return self._event_seq

    def view(self, include_logs: bool = True, include_loss: bool = True) -> dict:
        """JSON-serializable job snapshot (curves decimated for transport)."""
        loss: list[tuple[int, float]] = []
        lr: list[tuple[int, float]] = []
        if include_loss:
            loss = _decimate(self.loss)
            lr = _decimate(self.lr)
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "dataset": self.dataset,
            "training_type": self.training_type,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "runs": self.runs,
            "loss": loss,
            "lr": lr,
            "exit_code": self.exit_code,
            "error": self.error,
            "disk_job": self.disk_job,
            "chain": (
                {
                    "id": self.chain_id,
                    "stages": self.chain_stages,
                    "index": self.chain_index,
                    "error": self.chain_error,
                }
                if self.chain_id
                else None
            ),
            # Monotonic SSE sequence number: clients resume a dropped stream
            # with ?after=<event_count> instead of replaying everything.
            "event_count": self.event_count(),
            "log_tail": self.tail_lines() if include_logs else [],
        }

    def events_after(self, seq: int) -> list[dict]:
        with self._cond:
            return [e for e in self._events if e["seq"] > seq]

    def wait_for_events(self, seq: int, timeout: float) -> bool:
        """Block until a new event past `seq` exists or timeout expires."""
        with self._cond:
            self._cond.wait_for(lambda: self._event_seq > seq, timeout)
        return self._event_seq > seq


_JOBS: dict[str, Job] = {}
_JOBS_LOCK = threading.Lock()


def get_job(job_id: str) -> Job | None:
    return _JOBS.get(job_id)


def list_jobs() -> list[Job]:
    """Live jobs first (newest first), then disk-rebuilt ones."""
    jobs = sorted(_JOBS.values(), key=lambda j: j.started_at, reverse=True)
    return jobs


def running_train_job() -> Job | None:
    for j in _JOBS.values():
        if j.kind == "train" and j.status in ("starting", "running") and not j.disk_job:
            return j
    return None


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


# ── Stream reading ───────────────────────────────────────────────────────

def _stream_lines(stream, on_line, stop: threading.Event) -> None:
    """Drain a merged stdout/stderr stream, splitting on both \n and \r.

    tqdm rewrites its bar with \r; each \r-separated piece is emitted as
    its own log line so progress appears live.
    """
    pending = b""
    while not stop.is_set():
        try:
            chunk = os.read(stream.fileno(), 65536)
        except OSError:
            break
        if not chunk:
            break
        pending += chunk
        while True:
            m = re.search(rb"[\r\n]", pending)
            if m is None:
                break
            piece = pending[: m.end()].decode("utf-8", "replace").strip()
            pending = pending[m.end() :]
            if piece:
                on_line(piece)
    if pending:
        on_line(pending.decode("utf-8", "replace").strip())


# ── Manifest polling ─────────────────────────────────────────────────────

def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _collect_runs(job: Job) -> None:
    """Refresh only manifests written for this Studio job."""
    out_root = DATASETS_DIR / job.dataset / "out"
    runs = []
    for manifest in sorted(out_root.rglob("job_manifest.json")):
        if ".work" not in manifest.parts:
            continue
        data = _read_json(manifest)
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
    job.runs = runs


def _decimate(points: list[tuple[int, float]], cap: int = 400) -> list[tuple[int, float]]:
    """Evenly decimate a (step, value) curve to at most cap points."""
    if len(points) <= cap:
        return points
    every = len(points) / cap
    return [points[int(i * every)] for i in range(cap)] + [points[-1]]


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
    try:
        from scripts.training_chart import parse_tensorboard_events

        steps, losses, lrs = parse_tensorboard_events(
            max(fresh, key=lambda d: d.stat().st_mtime)
        )
    except Exception:
        return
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
        job.emit("status", view=job.view(include_logs=False, include_loss=tick % 4 == 0))
        if stop.wait(1.0):
            return
    _collect_runs(job)


# ── Finalization and kill ────────────────────────────────────────────────

def _kill_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            check=False,
        )
    else:
        import signal

        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()


def _finalize(job: Job, cancelled: bool) -> None:
    if job.finished_at is not None:
        return
    job.finished_at = time.time()
    if job._process is not None:
        try:
            job.exit_code = job._process.wait(timeout=5)
        except Exception:
            pass
    if job.kind == "train":
        # Final manifest refresh: a fast run (every phase already complete,
        # an instant skip) can exit inside the poller's 1s tick window,
        # before the poller collected the final statuses. The manifests are
        # authoritative for training.
        _collect_runs(job)
    statuses = [r["status"] for r in job.runs]
    if cancelled:
        # A cancel was requested; the manifest may still say "running" if
        # the tree had to be force-killed before kohya noticed the signal.
        job.status = "cancelled"
    elif job.runs:
        # Training job: the manifests are authoritative.
        if all(s == "completed" for s in statuses):
            job.status = "completed"
        else:
            job.status = "failed"
            tail = job.tail_lines(5)
            job.error = "\n".join(tail) if tail else f"exit code {job.exit_code}"
    elif job.exit_code == 0:
        # Sidecar job (no manifests): exit code is authoritative.
        job.status = "completed"
    else:
        job.status = "failed"
        tail = job.tail_lines(5)
        job.error = "\n".join(tail) if tail else f"exit code {job.exit_code}"
    job.emit("status", view=job.view(include_logs=False))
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


def _watch_process(job: Job, stop: threading.Event, cancelled: threading.Event) -> None:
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
            job.status = "running"
            job.emit("status", view=job.view(include_logs=False))
        if cancelled.is_set():
            # Give the cooperative cancel (jobs/<id>.cancel) the grace
            # window to land, then kill the tree.
            time.sleep(_GRACE_AFTER_CANCEL)
            if job._process.poll() is None:
                _kill_tree(job._process)
            continue
        stop.wait(0.5)


# ── Starting jobs ────────────────────────────────────────────────────────

def _spawn(job: Job, cmd: list[str], cwd: Path) -> None:
    """Start the job's process and the reader/watcher threads."""
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    job._process = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        creationflags=creationflags,
        start_new_session=os.name != "nt",
        env={**os.environ, "ANIMA_STUDIO_JOB_ID": job.id},
    )
    stop = threading.Event()
    cancelled = threading.Event()
    job._cancelled_evt = cancelled
    job._stop_evt = stop
    job.emit("status", view=job.view(include_logs=False))
    job.emit("log", line="$ " + " ".join(cmd))

    threading.Thread(
        target=_stream_lines,
        args=(job._process.stdout, job.add_line, stop),
        daemon=True,
        name=f"job-{job.id}-stream",
    ).start()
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
    _spawn(job, cmd, PROJECT_ROOT)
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
    job.emit("status", view=job.view(include_logs=False))
    return job


def chain_jobs(chain_id: str) -> list[Job]:
    with _JOBS_LOCK:
        return [job for job in _JOBS.values() if job.chain_id == chain_id]


def _plan_lora_labels(args: list[str]) -> list[str]:
    """Run-plan labels resolved from the --run-plan arg, using the trainer's
    rule: the explicit label, else A..Z then numbers (PLAN_RUN_LABELS)."""
    from scripts.constants import PLAN_RUN_LABELS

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
    """Every LoRA name one train job will run: the base, the concept sweep
    names (concept without an explicit --strategy), and one <Name>-<Label>
    per run-plan entry. Cancel files are written per name, so this list must
    match what scripts/train.py will actually start."""
    base_name = name
    if "--name" in args:
        base_name = args[args.index("--name") + 1]
    names = [base_name]
    if training_type == "concept" and "--strategy" not in args:
        from scripts.constants import CONCEPT_STRATEGIES

        names += [f"{base_name}-Sweep{i}" for i in range(1, len(CONCEPT_STRATEGIES) + 1)]
    names += [f"{base_name}-{label}" for label in _plan_lora_labels(args)]
    return names


def start_training(dataset: str, training_type: str, name: str, args: list[str]) -> Job:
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
    )
    with _JOBS_LOCK:
        _JOBS[job.id] = job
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
    if job is None or job.disk_job or job.status not in ("starting", "running"):
        return False
    for lora_name in job.lora_names:
        try:
            (JOBS_DIR / f"{lora_name}.cancel").touch()
        except OSError:
            pass
    job.emit("log", line="cancel requested (jobs/<name>.cancel written)")
    if getattr(job, "_cancelled_evt", None) is not None:
        job._cancelled_evt.set()
    return True


# ── Startup: dead artifacts and interrupted runs ────────────────────────

def sweep_stale_artifacts() -> None:
    """Delete dead job-*.json files from JOBS_DIR.

    An old per-job manifest scheme wrote state there; nothing writes that
    format anymore (the jobs dir now holds <lora-name>.cancel files only).
    Only job-*.json goes: .cancel files and anything else there belong to
    the training side and must survive a backend restart.
    """
    for stale in JOBS_DIR.glob("job-*.json"):
        try:
            stale.unlink()
        except OSError as e:
            print(f"[studio] could not remove stale artifact {stale}: {e}", file=sys.stderr)


# ── Disk scan: surface runs from manifests across restarts ──────────────

def scan_disk_jobs() -> None:
    """Register read-only jobs for incomplete/recent manifests.

    Called once at backend startup so the Jobs page shows runs that were
    interrupted by a restart (and their resume point).
    """
    if not DATASETS_DIR.is_dir():
        return
    # Downloads that died with their backend: the manifest the downloader
    # writes says "running" forever if the process was killed mid-run.
    for manifest in sorted(DATASETS_DIR.glob("*/downloads/download_job.json")):
        data = _read_json(manifest)
        if data is None or data.get("status") != "running":
            continue
        dataset = manifest.relative_to(DATASETS_DIR).parts[0]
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
        with _JOBS_LOCK:
            _JOBS[job.id] = job
        job.emit("status", view=job.view(include_logs=False))
    for manifest in sorted(DATASETS_DIR.rglob("job_manifest.json")):
        if ".work" not in manifest.parts:
            continue
        data = _read_json(manifest)
        if data is None or data.get("status") not in ("running", "failed", "cancelled"):
            continue
        dataset = manifest.relative_to(DATASETS_DIR).parts[0]
        name = data.get("jobId", "?")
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
        with _JOBS_LOCK:
            _JOBS[job.id] = job
        job.emit("status", view=job.view(include_logs=False))
