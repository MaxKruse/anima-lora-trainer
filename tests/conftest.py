"""Pytest configuration — add project root to sys.path so `scripts` is importable.

Also hosts the stub training script shared by the backend job tests
(test_backend_jobs.py, test_backend_api_e2e.py).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Minimal stand-in for scripts/train.py: same CLI flags the backend passes,
# same job_manifest.json contract the backend polls. STUB_* env knobs steer
# the outcome; the backend runs in-process under pytest, so spawned children
# inherit the test environment.
STUB_TRAIN = """\
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
dataset = Path(args[args.index("--dataset") + 1])
name = args[args.index("--name") + 1] if "--name" in args else "Stub-Anima"
work = dataset / "out" / ".work"
work.mkdir(parents=True, exist_ok=True)
manifest = work / "job_manifest.json"

def write(status, step, total=20):
    manifest.write_text(json.dumps({
        "jobId": name, "status": status,
        "studio_job_id": os.environ.get("ANIMA_STUDIO_JOB_ID"),
        "params": {"training_type": "character"},
        "phase": 0, "phase_count": 1,
        "current_step": step, "total_steps": total, "avg_loss": None,
    }), encoding="utf-8")

sleep = float(os.environ.get("STUB_SLEEP", "0"))
fail = os.environ.get("STUB_FAIL", "0") == "1"
oom = os.environ.get("STUB_OOM", "0") == "1"
disk_full = os.environ.get("STUB_DISK_FULL", "0") == "1"
write("running", 0)
print("stub: training started", flush=True)
for i in range(1, 4):
    time.sleep(sleep / 3 if sleep else 0.05)
    if disk_full and i == 2:
        write("failed", i)
        print(
            "OSError: [WinError 112] There is not enough space on the disk",
            file=sys.stderr, flush=True,
        )
        sys.exit(1)
    if fail and i == 2:
        write("failed", i)
        print("stub: boom", file=sys.stderr, flush=True)
        sys.exit(1)
    if oom and i == 2:
        write("failed", i)
        print("stub: oom", file=sys.stderr, flush=True)
        print(
            "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
            file=sys.stderr, flush=True,
        )
        sys.exit(1)
    write("running" if fail else "completed", i * 5)
print("stub: done", flush=True)
sys.exit(1 if fail else 0)
"""

TERMINAL = ("completed", "failed", "cancelled")


def wait_for(predicate, timeout=15.0, interval=0.1):
    """Poll `predicate` until true or the deadline passes; bool outcome."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False
