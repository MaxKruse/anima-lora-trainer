"""Real-process restart test (0.15): kill the backend mid-training, start a
new backend on the same temp data dirs, and verify history, logs and state.

The backend runs as a separate OS process on a free local port. A small
launcher written into tmp_path imports the repo modules, points config and
the job manager at the throwaway root (stubbed scripts/train.py, stub base
models, a stub venv and a neutral disk probe) and serves the real FastAPI
app with uvicorn. Every directory comes from env vars under tmp_path; the
real %LOCALAPPDATA% data root is never touched.

The training stub sleeps STUB_SLEEP=30 seconds so the backend can be killed
mid-job; after the restart a new job runs with STUB_SLEEP=0 and completes,
proving the one-GPU gate and history seeding do not leave the app stuck.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import STUB_TRAIN, TERMINAL
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent

LAUNCHER = """\
import os
import sys
from pathlib import Path
from types import SimpleNamespace

repo = Path(os.environ["ANIMA_TEST_REPO"])
tmp_root = Path(os.environ["ANIMA_TEST_ROOT"])
sys.path.insert(0, str(repo))

import app.backend.config as config

config.PROJECT_ROOT = tmp_root
config.FRONTEND_DIST = tmp_root / "app" / "web" / "dist"

import app.backend.datasets as ds
import app.backend.jobs as jm
import app.backend.preflight as preflight

jm.PROJECT_ROOT = tmp_root
ds.DATASETS_DIR = Path(os.environ["ANIMA_DATASETS_DIR"])
preflight._disk_usage = lambda path: SimpleNamespace(
    total=500 * 1024**3, free=100 * 1024**3
)

import uvicorn

from app.backend import main

uvicorn.run(
    main.app,
    host="127.0.0.1",
    port=int(os.environ["ANIMA_TEST_PORT"]),
    log_level="warning",
    access_log=False,
)
"""

MODEL_FILES = (
    "diffusion_model/anima-base-v1.0.safetensors",
    "text_encoder/qwen_3_06b_base.safetensors",
    "vae/qwen_image_vae.safetensors",
)

MARKER = "stub: training started"
DATASET = "restart-ds"


@pytest.fixture()
def env_dirs(tmp_path):
    """Throwaway repo/data/datasets/models/venv tree for one restart test."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "train.py").write_text(STUB_TRAIN, encoding="utf-8")
    data = tmp_path / "data"
    datasets = tmp_path / "datasets"
    models = tmp_path / "models"
    venv = tmp_path / "venv"
    data.mkdir()
    datasets.mkdir()
    for rel in MODEL_FILES:
        target = models / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub-model")
    for rel in ("Scripts/python.exe", "bin/python"):
        target = venv / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    return SimpleNamespace(
        root=root,
        data=data,
        datasets=datasets,
        models=models,
        venv=venv,
        config=data / "config.json",
        tmp=tmp_path,
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_json(base: str, method: str, path: str, body=None, timeout: float = 10):
    """One request on a fresh connection; returns (status, decoded body)."""
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["content-type"] = "application/json"
    request = urllib.request.Request(
        base + path, data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def read_log(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _posix_descendants(root_pid: int) -> list[int]:
    """Child PIDs of root_pid via `ps` (the job child starts its own session,
    so a process-group kill would miss it)."""
    try:
        output = subprocess.run(
            ["ps", "-eo", "pid,ppid"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:
        return []
    children: dict[int, list[int]] = {}
    for line in output.splitlines()[1:]:
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found: list[int] = []
    stack = [root_pid]
    while stack:
        for child in children.get(stack.pop(), []):
            found.append(child)
            stack.append(child)
    return found


def kill_tree(proc: subprocess.Popen | None) -> None:
    """Force-kill the backend process tree and wait for the root to exit."""
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        for pid in reversed(_posix_descendants(proc.pid)):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def backend_env(dirs, port: int, stub_sleep: float) -> dict:
    env = dict(os.environ)
    env.update(
        {
            "ANIMA_DATA_DIR": str(dirs.data),
            "ANIMA_DATASETS_DIR": str(dirs.datasets),
            "ANIMA_CONFIG": str(dirs.config),
            "ANIMA_MODELS_DIR": str(dirs.models),
            "UV_PROJECT_ENVIRONMENT": str(dirs.venv),
            "ANIMA_APP_VERSION": "restart-test",
            "ANIMA_TEST_REPO": str(REPO_ROOT),
            "ANIMA_TEST_ROOT": str(dirs.root),
            "ANIMA_TEST_PORT": str(port),
            "STUB_SLEEP": str(stub_sleep),
        }
    )
    for key in ("STUB_FAIL", "STUB_OOM", "STUB_DISK_FULL"):
        env.pop(key, None)
    return env


def start_backend(dirs, port: int, stub_sleep: float, launcher: Path, log: Path):
    stdout = open(log, "wb")
    try:
        return subprocess.Popen(
            [sys.executable, str(launcher)],
            cwd=str(dirs.root),
            env=backend_env(dirs, port, stub_sleep),
            stdout=stdout,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            start_new_session=os.name != "nt",
        )
    finally:
        stdout.close()


def wait_health(base: str, proc: subprocess.Popen, log: Path) -> dict:
    deadline = time.time() + 40
    last_error = "no response"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError(
                f"backend exited early ({proc.returncode}):\n{read_log(log)[-4000:]}"
            )
        try:
            status, body = http_json(base, "GET", "/api/health", timeout=2)
            if status == 200 and body.get("ok") and body.get("service") == "anima-studio":
                return body
            last_error = f"status {status}: {body}"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(0.1)
    raise AssertionError(f"backend never became healthy ({last_error}):\n{read_log(log)[-4000:]}")


def create_validated_dataset(dirs, base: str) -> None:
    img = dirs.datasets / DATASET / "img"
    img.mkdir(parents=True)
    Image.new("RGB", (16, 16), (200, 30, 30)).save(img / "one.jpg", "JPEG")
    (img / "one.txt").write_text("1girl, solo", encoding="utf-8")
    status, body = http_json(
        base,
        "POST",
        f"/api/datasets/{DATASET}/validate",
        {"training_type": "character", "batch_size": 4},
    )
    assert status == 200, body
    assert body["valid"] is True, body


def find_job(base: str, job_id: str) -> dict | None:
    status, jobs = http_json(base, "GET", "/api/jobs")
    assert status == 200, jobs
    return next((job for job in jobs if job["id"] == job_id), None)


def wait_job(base: str, job_id: str, statuses: tuple[str, ...], timeout: float = 20) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = find_job(base, job_id)
        if job and job["status"] in statuses:
            return job
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} never reached {statuses}: {find_job(base, job_id)}")


def save_preset_and_settings(base: str) -> None:
    preset = {
        "name": "restart-preset",
        "type": "character",
        "advanced": {"batch_size": "4", "rebalance": True},
        "runs": [{"id": 1, "label": "A", "max_steps": "", "learning_rate": ""}],
    }
    status, body = http_json(base, "PUT", "/api/presets", {"presets": [preset]})
    assert status == 200, body
    status, body = http_json(
        base,
        "PUT",
        "/api/settings",
        {"training": {"default_type": "style", "default_batch_size": 2}},
    )
    assert status == 200, body
    assert body["restart_required"] == []


def start_long_job(base: str) -> str:
    status, body = http_json(
        base,
        "POST",
        "/api/train",
        {"dataset": DATASET, "type": "character", "name": "Restart-Anima"},
    )
    assert status == 200, body
    job_id = body["job_id"]
    wait_job(base, job_id, ("running",))
    deadline = time.time() + 20
    while time.time() < deadline:
        status, log = http_json(base, "GET", f"/api/jobs/{job_id}/log")
        if status == 200 and any(MARKER in line for line in log["lines"]):
            return job_id
        time.sleep(0.1)
    raise AssertionError(f"marker line never appeared in the job log: {log}")


def verify_history(base: str, dirs, job_id: str) -> None:
    status, jobs = http_json(base, "GET", "/api/jobs")
    assert status == 200, jobs
    restored = next((job for job in jobs if job["id"] == job_id), None)
    assert restored is not None
    assert restored["status"] == "failed"
    assert restored["disk_job"] is True
    assert restored["finished_at"] is not None
    assert "interrupted" in (restored["error"] or "")
    assert "interrupted" in restored["label"]
    # The desktop close gate must not see a live job after the kill.
    assert not any(job["status"] in ("starting", "running") for job in jobs)

    status, log = http_json(base, "GET", f"/api/jobs/{job_id}/log")
    assert status == 200, log
    assert log["source"] == "file"
    assert any(MARKER in line for line in log["lines"])

    record = json.loads(
        (dirs.data / "jobs" / f"{job_id}.json").read_text(encoding="utf-8")
    )
    assert record["status"] == "failed"
    assert record["finished_at"] is not None
    assert "interrupted" in record["error"]
    assert "interrupted" in record["label"]
    assert record["log_file"] == f"logs/{job_id}.log"
    assert record["request"]["dataset"] == DATASET


def verify_persisted_state(base: str) -> None:
    status, presets = http_json(base, "GET", "/api/presets")
    assert status == 200, presets
    assert [p["name"] for p in presets["presets"]] == ["restart-preset"]
    status, settings = http_json(base, "GET", "/api/settings")
    assert status == 200, settings
    assert settings["settings"]["training"]["default_batch_size"] == 2
    assert settings["settings"]["training"]["default_type"] == "style"
    assert settings["config_exists"] is True
    status, datasets = http_json(base, "GET", "/api/datasets")
    assert status == 200, datasets
    listed = {d["name"]: d for d in datasets}
    assert DATASET in listed
    assert listed[DATASET]["validated"] is True
    assert listed[DATASET]["validation_stale"] is False


def start_new_job_to_completion(base: str) -> None:
    status, body = http_json(
        base,
        "POST",
        "/api/train",
        {"dataset": DATASET, "type": "character", "name": "Restart2-Anima"},
    )
    assert status == 200, body
    job = wait_job(base, body["job_id"], TERMINAL)
    assert job["status"] == "completed", job.get("error")
    assert job["finished_at"] is not None


def test_backend_restart_mid_training_preserves_history_and_state(env_dirs):
    dirs = env_dirs
    launcher = dirs.tmp / "launch_backend.py"
    launcher.write_text(LAUNCHER, encoding="utf-8")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log1 = dirs.tmp / "backend-1.log"
    log2 = dirs.tmp / "backend-2.log"
    processes: list[subprocess.Popen] = []
    try:
        proc1 = start_backend(dirs, port, 30, launcher, log1)
        processes.append(proc1)
        health = wait_health(base, proc1, log1)
        # The venv python.exe shim on Windows spawns the real interpreter, so
        # health.pid is a child of the launched process, never this pytest.
        assert isinstance(health["pid"], int) and health["pid"] != os.getpid()
        assert Path(health["project_root"]) == dirs.root.resolve()
        assert Path(health["data_dir"]) == dirs.data.resolve()
        assert health["datasets_dir"] == str(dirs.datasets)

        create_validated_dataset(dirs, base)
        save_preset_and_settings(base)
        job_id = start_long_job(base)

        kill_tree(proc1)
        assert proc1.poll() is not None

        proc2 = start_backend(dirs, port, 0, launcher, log2)
        processes.append(proc2)
        health2 = wait_health(base, proc2, log2)
        assert isinstance(health2["pid"], int)
        assert health2["pid"] != health["pid"]

        verify_history(base, dirs, job_id)
        verify_persisted_state(base)
        start_new_job_to_completion(base)
    finally:
        for proc in processes:
            kill_tree(proc)
