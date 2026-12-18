"""End-to-end: the real FastAPI app over HTTP, with a stubbed train.py.

Drives the lifecycle the Jobs page and the desktop shell depend on:
POST /api/train -> running -> completed, the one-GPU 409 gate, the SSE
stream ending with `done`, the job going quiet after completion, and the
disk scan never claiming an interrupted run is still running (the desktop
shell minimizes instead of closing while any job reports running).

The app object is built at import time, so the tmp-repo fixture is
module-scoped; each test uses its own dataset name.
"""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import STUB_TRAIN, TERMINAL, wait_for
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """Real backend pointed at a throwaway repo, restored after the module."""
    root = tmp_path_factory.mktemp("studio-repo")
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "train.py").write_text(STUB_TRAIN, encoding="utf-8")
    datasets = root / "datasets"
    datasets.mkdir()
    jobs_dir = root / "jobs"
    jobs_dir.mkdir()

    import app.backend.jobs as jm

    originals = {
        "jm": {n: getattr(jm, n) for n in ("PROJECT_ROOT", "DATASETS_DIR", "JOBS_DIR", "_JOBS")},
    }
    jm.PROJECT_ROOT = root
    jm.DATASETS_DIR = datasets
    jm.JOBS_DIR = jobs_dir
    jm._JOBS = {}
    # First import of main runs scan_disk_jobs() - against the tmp tree.
    from app.backend import main

    originals["main"] = {n: getattr(main, n) for n in ("DATASETS_DIR", "PROJECT_ROOT")}
    main.DATASETS_DIR = datasets
    main.PROJECT_ROOT = root

    try:
        with TestClient(main.app) as client:
            yield SimpleNamespace(
                client=client, root=root, datasets=datasets, jobs_dir=jobs_dir,
                jm=jm, main=main,
            )
    finally:
        for name, value in originals["jm"].items():
            setattr(jm, name, value)
        for name, value in originals["main"].items():
            setattr(main, name, value)


def make_dataset(studio, name: str) -> Path:
    """A dataset that passes the /api/train validation gate."""
    ds = studio.datasets / name
    (ds / "img").mkdir(parents=True)
    (ds / "out").mkdir()
    marker = {"dataset": (ds / "img").resolve().as_posix(), "validated_at": "e2e-test"}
    (ds / "out" / ".validation.json").write_text(json.dumps(marker), encoding="utf-8")
    return ds


def train(studio, dataset: str) -> str:
    r = studio.client.post(
        "/api/train",
        json={"dataset": dataset, "type": "character", "name": f"{dataset}-Anima"},
    )
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


def get_job(studio, job_id: str) -> dict:
    r = studio.client.get(f"/api/jobs/{job_id}")
    assert r.status_code == 200, r.text
    return r.json()


def wait_terminal(studio, job_id: str, timeout: float = 20.0) -> dict:
    assert wait_for(
        lambda: get_job(studio, job_id)["status"] in TERMINAL, timeout
    ), f"job {job_id} never reached a terminal state"
    return get_job(studio, job_id)


def test_train_lifecycle(studio, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2ea")
    job_id = train(studio, "e2ea")

    view = wait_terminal(studio, job_id)
    assert view["status"] == "completed", view.get("error")
    assert view["exit_code"] == 0
    assert view["finished_at"] is not None
    completed_runs = [r for r in view["runs"] if r["status"] == "completed"]
    assert completed_runs and completed_runs[0]["total"] == 20
    assert any("stub: training started" in line for line in view["log_tail"])

    listed = studio.client.get("/api/jobs").json()
    assert any(j["id"] == job_id for j in listed)


def test_one_gpu_gate(studio, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "3")
    make_dataset(studio, "e2eb")
    make_dataset(studio, "e2ec")
    job_id = train(studio, "e2eb")
    assert wait_for(lambda: get_job(studio, job_id)["status"] == "running", 10)

    r = studio.client.post(
        "/api/train", json={"dataset": "e2ec", "type": "character"}
    )
    assert r.status_code == 409, r.text  # one GPU: a train job is in flight

    wait_terminal(studio, job_id)
    second = train(studio, "e2ec")  # gate opens once the first job finished
    wait_terminal(studio, second)


def test_sse_stream_ends_with_done(studio, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2ed")
    job_id = train(studio, "e2ed")

    events = []
    with studio.client.stream("GET", f"/api/jobs/{job_id}/stream") as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[len("data: "):])
            events.append(ev)
            if ev["type"] == "done":
                break
    assert events, "stream produced no events"
    assert events[-1]["type"] == "done"
    assert events[-1]["status"] == "completed"
    assert any(e["type"] == "log" for e in events)


def test_job_goes_quiet_after_completion(studio, monkeypatch):
    """Regression: completed jobs used to keep a poller thread emitting
    status snapshots at 1 Hz for the rest of the backend's life."""
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2ee")
    job_id = train(studio, "e2ee")
    wait_terminal(studio, job_id)

    job = studio.jm.get_job(job_id)
    seq = job.event_count()
    assert not wait_for(lambda: job.event_count() > seq, timeout=0.5)
    time.sleep(2.5)  # >2 poll ticks
    assert job.event_count() == seq
    assert not any(
        t.name == f"job-{job_id}-poll" and t.is_alive()
        for t in threading.enumerate()
    )


def test_interrupted_run_does_not_block_close(studio):
    """Regression: a manifest left at "running" (app killed mid-training)
    used to re-surface as a running job, which makes the desktop shell
    minimize instead of closing - forever."""
    ds = make_dataset(studio, "e2ef")
    work = ds / "out" / ".work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "job_manifest.json").write_text(json.dumps({
        "jobId": "E2ef-Anima", "status": "running",
        "params": {"training_type": "character"},
        "phase": 1, "phase_count": 2,
        "current_step": 300, "total_steps": 1000, "avg_loss": None,
    }), encoding="utf-8")

    studio.jm.scan_disk_jobs()
    jobs = studio.client.get("/api/jobs").json()
    disk = [j for j in jobs if j["disk_job"]]
    assert len(disk) == 1
    assert disk[0]["status"] == "failed"
    assert "interrupted" in disk[0]["error"]
    # The desktop shell's close gate reads exactly this: no job may report
    # starting/running, or the window can never be closed.
    assert not any(j["status"] in ("starting", "running") for j in jobs)


# ===========================================================================
# /api/defaults with an optimizer override
# ===========================================================================

class TestDefaultsOptimizer:
    """/api/defaults reflects the optimizer's phase plan.

    Automagic3 adapts the LR itself: the plan preview collapses to a single
    constant-LR phase, exactly like a run with --optimizer Automagic3.
    """

    def test_default_optimizer_is_single_phase(self, studio):
        # Automagic3 is the default optimizer: single constant-LR phase.
        r = studio.client.get("/api/defaults", params={"type": "character"})
        assert r.status_code == 200
        body = r.json()
        assert body["optimizer"] == "Automagic3"
        assert len(body["phases"]) == 1

    def test_adamw8bit_keeps_two_phases(self, studio):
        r = studio.client.get(
            "/api/defaults", params={"type": "character", "optimizer": "AdamW8Bit"}
        )
        assert r.status_code == 200
        assert len(r.json()["phases"]) == 2

    def test_defaults_honour_custom_steps_and_scheduler(self, studio):
        r = studio.client.get(
            "/api/defaults",
            params={"type": "character", "batch_size": 4, "max_steps": 400,
                    "scheduler": "constant"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["max_steps"] == 400
        phases = body["phases"]
        assert sum(p["steps"] for p in phases) == 400
        # An explicit non-cosine scheduler is applied verbatim to all phases.
        assert all(p["scheduler"] == "constant" for p in phases)

    def test_automagic3_defaults_single_constant_phase(self, studio):
        r = studio.client.get(
            "/api/defaults",
            params={"type": "character", "optimizer": "Automagic3"},
        )
        assert r.status_code == 200
        phases = r.json()["phases"]
        assert len(phases) == 1
        assert phases[0]["scheduler"] == "constant"
        assert phases[0]["steps"] == 1000  # full character budget at bs=4
        # The requested optimizer is echoed back (the UI re-fills its field
        # from the response; a stale default would clobber what was typed).
        assert r.json()["optimizer"] == "Automagic3"


# ===========================================================================
# Run plans (A/B/C... comparison runs)
# ===========================================================================

class TestTrainRunPlan:
    """POST /api/train with a user-defined run plan.

    The plan travels as --run-plan <json>; per-run fields (optimizer,
    scheduler, steps, lr, strategy) must not also arrive as flat flags.
    """

    def test_runs_carry_run_plan_arg(self, studio):
        make_dataset(studio, "e2e-plan")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan",
                "type": "character",
                "runs": [
                    {"label": "A", "optimizer": "Automagic3",
                     "scheduler": "constant", "max_steps": 400},
                    {"optimizer": "AdamW8Bit", "max_steps": 800},
                ],
            },
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        assert "--run-plan" in cmd
        plan = json.loads(cmd[cmd.index("--run-plan") + 1])
        assert [x["label"] for x in plan["runs"]] == ["A", "B"]
        assert plan["runs"][0]["optimizer"] == "Automagic3"
        assert plan["runs"][1]["max_steps"] == 800
        # Per-run fields must not leak into flat CLI flags.
        assert "--optimizer" not in cmd
        assert "--scheduler" not in cmd
        assert "--max-steps" not in cmd
        wait_terminal(studio, job_id)

    def test_labels_auto_assigned_when_missing(self, studio):
        make_dataset(studio, "e2e-plan-lbl")
        r = studio.client.post(
            "/api/train",
            json={"dataset": "e2e-plan-lbl", "type": "character", "runs": [{}, {}]},
        )
        assert r.status_code == 200, r.text
        cmd = studio.jm._JOBS[r.json()["job_id"]].command
        plan = json.loads(cmd[cmd.index("--run-plan") + 1])
        assert [x["label"] for x in plan["runs"]] == ["A", "B"]
        wait_terminal(studio, r.json()["job_id"])

    def test_plan_conflicts_with_flat_fields(self, studio):
        make_dataset(studio, "e2e-plan-conf")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan-conf",
                "type": "character",
                "optimizer": "AdamW8Bit",
                "runs": [{}],
            },
        )
        assert r.status_code == 400

    def test_concept_runs_need_strategy(self, studio):
        make_dataset(studio, "e2e-plan-cs")
        r = studio.client.post(
            "/api/train",
            json={"dataset": "e2e-plan-cs", "type": "concept", "runs": [{}]},
        )
        assert r.status_code == 400

    def test_concept_rejects_automagic3_run(self, studio):
        make_dataset(studio, "e2e-plan-ca")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan-ca",
                "type": "concept",
                "runs": [{"strategy": "constant", "optimizer": "Automagic3"}],
            },
        )
        assert r.status_code == 400

    def test_duplicate_labels_rejected(self, studio):
        make_dataset(studio, "e2e-plan-dup")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan-dup",
                "type": "character",
                "runs": [{"label": "A"}, {"label": "A"}],
            },
        )
        assert r.status_code == 400