"""Job state record plus the process/stream helpers that feed it."""

import json
import os
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from app.backend.job_logs import JobLogWriter

_LOG_CAP = 3000
_EVENT_CAP = 5000


@dataclass
class Job:
    id: str
    kind: str  # "train"
    label: str
    dataset: str
    training_type: str
    lora_names: list[str]  # cancel-file names (the base output name)
    command: list[str]
    request: dict | None = None  # TrainRequest payload of a training start
    # Latest parsed model download progress (0.15); see job_progress.py.
    progress: dict | None = None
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
    # Status changes for the persisted record (0.13 history); the initial
    # "starting" is implicit when nothing was noted.
    _transitions: list = field(default_factory=list)
    # RLock: view() snapshots under this lock and emit() re-enters it.
    _cond: "threading.Condition" = field(
        default_factory=lambda: threading.Condition(threading.RLock())
    )
    # Set once the job finalizes: the manifest poller (train jobs) stops on
    # it, so a finished job goes quiet instead of emitting status snapshots
    # at 1 Hz for the rest of the backend's life.
    _stop_evt: "threading.Event | None" = None
    _cancelled_evt: "threading.Event | None" = None
    _reader_thread: "threading.Thread | None" = None
    _manifest_paths: "list[Path] | None" = None
    _tb_stamp: "tuple[str, int, int] | None" = None
    # Per-job log file tee (0.13); set at spawn, closed at finalize.
    _log_writer: JobLogWriter | None = None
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

    def note_transition(self, status: str) -> None:
        """Record a status change for the persisted record (0.13)."""
        self._transitions.append([status, time.time()])

    def tail_lines(self, n: int = 200) -> list[str]:
        return list(self._lines)[-n:]

    def event_count(self) -> int:
        with self._cond:
            return self._event_seq

    def view(self, include_loss: bool = True) -> dict:
        """JSON-serializable job snapshot (curves decimated for transport).

        Log lines are not embedded: they stream via SSE (and replay from the
        event ring), so list polls do not resend them for every job."""
        with self._cond:
            loss: list[tuple[int, float]] = []
            lr: list[tuple[int, float]] = []
            if include_loss:
                loss = decimate(self.loss)
                lr = decimate(self.lr)
            return {
                "id": self.id,
                "kind": self.kind,
                "label": self.label,
                "dataset": self.dataset,
                "training_type": self.training_type,
                "request": (
                    dict(self.request) if isinstance(self.request, dict) else None
                ),
                "progress": (
                    dict(self.progress)
                    if isinstance(self.progress, dict)
                    else None
                ),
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
                # Monotonic SSE sequence number: clients resume a dropped
                # stream from here instead of replaying everything.
                "event_count": self._event_seq,
            }

    def events_after(self, seq: int) -> list[dict]:
        with self._cond:
            return [e for e in self._events if e["seq"] > seq]

    def wait_for_events(self, seq: int, timeout: float) -> bool:
        """Block until a new event past `seq` exists or timeout expires."""
        with self._cond:
            self._cond.wait_for(lambda: self._event_seq > seq, timeout)
        return self._event_seq > seq


def decimate(points: list[tuple[int, float]], cap: int = 400) -> list[tuple[int, float]]:
    """Evenly decimate a (step, value) curve to at most cap points."""
    if len(points) <= cap:
        return points
    every = len(points) / cap
    return [points[int(i * every)] for i in range(cap)] + [points[-1]]


def stream_lines(stream, on_line, stop: threading.Event) -> None:
    """Drain a merged stdout/stderr stream one terminal line at a time.

    A newline ends a line. A carriage return rewrites the current line from
    the start (tqdm progress bars), so only the final text of that line is
    emitted; CRLF counts as one line break.
    """
    pending = b""
    pending_cr = False

    def emit(raw: bytes) -> None:
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        text = raw.rsplit(b"\r", 1)[-1].decode("utf-8", "replace").strip()
        if text:
            on_line(text)

    while not stop.is_set():
        try:
            chunk = os.read(stream.fileno(), 65536)
        except OSError:
            break
        if not chunk:
            break
        if pending_cr:
            pending_cr = False
            if chunk.startswith(b"\n"):
                emit(pending)
                chunk = chunk[1:]
            pending = b""
        pending += chunk
        start = 0
        while True:
            newline = pending.find(b"\n", start)
            if newline == -1:
                break
            emit(pending[start:newline])
            start = newline + 1
        pending = pending[start:]
        rewrite = pending.rfind(b"\r")
        if rewrite != -1:
            if rewrite == len(pending) - 1:
                pending_cr = True
                pending = pending[:-1].rsplit(b"\r", 1)[-1]
            else:
                pending = pending[rewrite + 1 :]
    if pending:
        emit(pending)


def kill_tree(process: subprocess.Popen) -> None:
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


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
