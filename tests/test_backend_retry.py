"""OOM retry with a lower batch size (0.15).

POST /api/jobs/{id}/retry-lower starts a new training job for a failed OOM
train job without re-running validation: it reuses the saved training
request, halves the effective batch size and passes the same readiness,
validation-marker and one-GPU gates as POST /api/train.
"""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import STUB_TRAIN, TERMINAL, wait_for
from fastapi.testclient import TestClient

from scripts.dataset_fingerprint import dataset_fingerprint


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """Real backend over HTTP with a stubbed train.py and isolated dirs."""
    root = tmp_path_factory.mktemp("retry-repo")
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "train.py").write_text(STUB_TRAIN, encoding="utf-8")
    datasets = root / "datasets"
    datasets.mkdir()
    jobs_dir = root / "jobs"
    jobs_dir.mkdir()
    models = root / "models"
    for rel in (
        "models/diffusion_model/anima-base-v1.0.safetensors",
        "models/text_encoder/qwen_3_06b_base.safetensors",
        "models/vae/qwen_image_vae.safetensors",
    ):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub-model")
    venv = root / ".venv"
    for rel in ("Scripts/python.exe", "bin/python"):
        target = venv / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")

    import app.backend.jobs as jm
    from app.backend import config
    from app.backend import datasets as ds
    from app.backend import preflight

    originals = {
        "jm": {
            n: getattr(jm, n)
            for n in ("PROJECT_ROOT", "DATASETS_DIR", "JOBS_DIR", "_JOBS")
        },
        "ds": {"DATASETS_DIR": ds.DATASETS_DIR},
        "config": {
            "DATASETS_DIR": config.DATASETS_DIR,
            "PROJECT_ROOT": config.PROJECT_ROOT,
        },
    }
    jm.PROJECT_ROOT = root
    jm.DATASETS_DIR = datasets
    jm.JOBS_DIR = jobs_dir
    jm._JOBS = {}
    ds.DATASETS_DIR = datasets
    config.DATASETS_DIR = datasets
    config.PROJECT_ROOT = root
    originals["preflight_disk_usage"] = preflight._disk_usage
    preflight._disk_usage = lambda path: SimpleNamespace(
        total=500 * 1024**3, free=100 * 1024**3
    )
    old_models_env = os.environ.get("ANIMA_MODELS_DIR")
    os.environ["ANIMA_MODELS_DIR"] = str(models)

    from app.backend import main

    try:
        with TestClient(main.app) as client:
            yield SimpleNamespace(
                client=client,
                root=root,
                datasets=datasets,
                jobs_dir=jobs_dir,
                jm=jm,
            )
    finally:
        for name, value in originals["jm"].items():
            setattr(jm, name, value)
        for name, value in originals["ds"].items():
            setattr(ds, name, value)
        for name, value in originals["config"].items():
            setattr(config, name, value)
        preflight._disk_usage = originals["preflight_disk_usage"]
        if old_models_env is None:
            os.environ.pop("ANIMA_MODELS_DIR", None)
        else:
            os.environ["ANIMA_MODELS_DIR"] = old_models_env


def make_dataset(studio, name: str) -> Path:
    """A validated dataset (marker fingerprint matches the empty img/)."""
    ds = studio.datasets / name
    (ds / "img").mkdir(parents=True)
    (ds / "out").mkdir()
    marker = {
        "dataset": (ds / "img").resolve().as_posix(),
        "validated_at": "retry-test",
        "fingerprint": dataset_fingerprint(ds / "img"),
    }
    (ds / "out" / ".validation.json").write_text(
        json.dumps(marker), encoding="utf-8"
    )
    return ds


def get_job(studio, job_id: str) -> dict | None:
    r = studio.client.get("/api/jobs")
    assert r.status_code == 200, r.text
    return next((j for j in r.json() if j["id"] == job_id), None)


def wait_terminal(studio, job_id: str, timeout: float = 20.0) -> dict:
    assert wait_for(
        lambda: (get_job(studio, job_id) or {}).get("status") in TERMINAL, timeout
    ), f"job {job_id} never reached a terminal state"
    return get_job(studio, job_id)


def start_train(studio, dataset: str, name: str, **extra) -> str:
    body = {"dataset": dataset, "type": "character", "name": name, **extra}
    r = studio.client.post("/api/train", json=body)
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


def retry_lower(studio, job_id: str):
    return studio.client.post(f"/api/jobs/{job_id}/retry-lower")


def test_retry_starts_lower_batch_without_revalidation(studio, monkeypatch):
    ds = make_dataset(studio, "retry-a")
    marker = ds / "out" / ".validation.json"
    before = marker.read_bytes()
    import scripts.validation as validation

    def forbidden_revalidation(*args, **kwargs):
        raise AssertionError("retry must not re-run validate_dataset")

    monkeypatch.setattr(validation, "validate_dataset", forbidden_revalidation)
    monkeypatch.setenv("STUB_OOM", "1")
    failed_id = start_train(studio, "retry-a", "Retrya-Anima")
    failed = wait_terminal(studio, failed_id)
    assert failed["status"] == "failed"
    assert "out of memory" in (failed["error"] or "").lower()
    assert failed["request"]["dataset"] == "retry-a"
    record = json.loads(
        (studio.jobs_dir / f"{failed_id}.json").read_text(encoding="utf-8")
    )
    assert record["request"]["dataset"] == "retry-a"

    monkeypatch.setenv("STUB_OOM", "0")
    r = retry_lower(studio, failed_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["batch_size"] == 2
    assert body["previous_batch_size"] == 4
    new_job = studio.jm.get_job(body["job_id"])
    assert new_job is not None
    assert new_job.command[new_job.command.index("--bs") + 1] == "2"
    assert new_job.view()["request"]["batch_size"] == 2
    done = wait_terminal(studio, body["job_id"])
    assert done["status"] == "completed", done.get("error")
    assert done["request"]["batch_size"] == 2
    new_record = json.loads(
        (studio.jobs_dir / f"{body['job_id']}.json").read_text(encoding="utf-8")
    )
    assert new_record["request"]["batch_size"] == 2
    assert marker.read_bytes() == before


def test_retry_halves_until_one_then_stops(studio, monkeypatch):
    ds = make_dataset(studio, "retry-chain")
    marker = ds / "out" / ".validation.json"
    before = marker.read_bytes()
    monkeypatch.setenv("STUB_OOM", "1")
    failed = start_train(studio, "retry-chain", "Chain-Anima")
    assert wait_terminal(studio, failed)["status"] == "failed"

    first = retry_lower(studio, failed)
    assert first.status_code == 200, first.text
    assert (first.json()["previous_batch_size"], first.json()["batch_size"]) == (4, 2)
    assert wait_terminal(studio, first.json()["job_id"])["status"] == "failed"

    second = retry_lower(studio, first.json()["job_id"])
    assert second.status_code == 200, second.text
    assert (second.json()["previous_batch_size"], second.json()["batch_size"]) == (2, 1)
    bs_one_job = studio.jm.get_job(second.json()["job_id"])
    assert bs_one_job.command[bs_one_job.command.index("--bs") + 1] == "1"
    assert wait_terminal(studio, second.json()["job_id"])["status"] == "failed"

    third = retry_lower(studio, second.json()["job_id"])
    assert third.status_code == 400, third.text
    assert "already 1" in third.json()["detail"]
    assert marker.read_bytes() == before


def test_retry_rejects_non_oom_failure(studio, monkeypatch):
    make_dataset(studio, "retry-nonoom")
    monkeypatch.setenv("STUB_FAIL", "1")
    job_id = start_train(studio, "retry-nonoom", "NonOom-Anima")
    assert wait_terminal(studio, job_id)["status"] == "failed"
    r = retry_lower(studio, job_id)
    assert r.status_code == 400, r.text
    assert "out-of-memory" in r.json()["detail"]


def test_retry_rejects_non_train_job(studio):
    job = studio.jm.start_sidecar(
        "prep", "prep probe", [sys.executable, "-c", "raise SystemExit(1)"]
    )
    assert wait_for(lambda: job.status in TERMINAL, 10), job.status
    r = retry_lower(studio, job.id)
    assert r.status_code == 400, r.text


def test_retry_missing_job_is_404(studio):
    assert retry_lower(studio, "train-does-not-exist").status_code == 404


def test_retry_without_saved_request_is_400(studio):
    job = studio.jm.Job(
        id="train-norequest", kind="train", label="Old (character)",
        dataset="retry-a", training_type="character", lora_names=[],
        command=[], status="failed", finished_at=time.time(),
        error="torch.cuda.OutOfMemoryError: CUDA out of memory",
    )
    studio.jm._JOBS[job.id] = job
    try:
        r = retry_lower(studio, job.id)
        assert r.status_code == 400, r.text
        assert "no saved training request" in r.json()["detail"]
    finally:
        studio.jm._JOBS.pop(job.id, None)


def test_retry_rejected_while_another_train_runs(studio, monkeypatch):
    make_dataset(studio, "retry-active")
    request = {
        "dataset": "retry-active", "type": "character", "name": "Active-Anima"
    }
    job = studio.jm.Job(
        id="train-oomwait", kind="train", label="Old (character)",
        dataset="retry-active", training_type="character", lora_names=[],
        command=[], status="failed", finished_at=time.time(),
        error="torch.cuda.OutOfMemoryError: CUDA out of memory", request=request,
    )
    studio.jm._JOBS[job.id] = job
    monkeypatch.setenv("STUB_SLEEP", "3")
    active_id = start_train(studio, "retry-active", "Active-Anima")
    assert wait_for(
        lambda: (get_job(studio, active_id) or {}).get("status") == "running", 10
    )
    try:
        r = retry_lower(studio, job.id)
        assert r.status_code == 409, r.text
        assert "already running" in r.json()["detail"]
    finally:
        studio.jm._JOBS.pop(job.id, None)
        wait_terminal(studio, active_id)


def test_retry_enforces_readiness_gate(studio, monkeypatch):
    make_dataset(studio, "retry-gate")
    request = {
        "dataset": "retry-gate", "type": "character", "name": "Gate-Anima"
    }
    job = studio.jm.Job(
        id="train-gatewait", kind="train", label="Old (character)",
        dataset="retry-gate", training_type="character", lora_names=[],
        command=[], status="failed", finished_at=time.time(),
        error="torch.cuda.OutOfMemoryError: CUDA out of memory", request=request,
    )
    studio.jm._JOBS[job.id] = job
    empty_models = studio.root / "empty-models"
    empty_models.mkdir(exist_ok=True)
    monkeypatch.setenv("ANIMA_MODELS_DIR", str(empty_models))
    try:
        before = len(studio.client.get("/api/jobs").json())
        r = retry_lower(studio, job.id)
        assert r.status_code == 400, r.text
        assert "not ready to train" in r.json()["detail"]
        assert len(studio.client.get("/api/jobs").json()) == before
    finally:
        studio.jm._JOBS.pop(job.id, None)


def test_retry_rejects_stage_plan_conflicts(studio):
    make_dataset(studio, "retry-conflict")
    request = {
        "dataset": "retry-conflict",
        "type": "character",
        "name": "Conflict-Anima",
        "max_steps": 100,
        "stages": [{}],
    }
    job = studio.jm.Job(
        id="train-conflict", kind="train", label="Old (character)",
        dataset="retry-conflict", training_type="character", lora_names=[],
        command=[], status="failed", finished_at=time.time(),
        error="torch.cuda.OutOfMemoryError: CUDA out of memory", request=request,
    )
    studio.jm._JOBS[job.id] = job
    try:
        r = retry_lower(studio, job.id)
        assert r.status_code == 400, r.text
    finally:
        studio.jm._JOBS.pop(job.id, None)


def test_retry_uses_type_default_batch_when_request_omits_it(studio, monkeypatch):
    make_dataset(studio, "retry-style")
    monkeypatch.setenv("STUB_OOM", "1")
    body = {"dataset": "retry-style", "type": "style", "name": "Style-Anima"}
    r = studio.client.post("/api/train", json=body)
    assert r.status_code == 200, r.text
    failed = r.json()["job_id"]
    assert wait_terminal(studio, failed)["status"] == "failed"
    monkeypatch.setenv("STUB_OOM", "0")
    retry = retry_lower(studio, failed)
    assert retry.status_code == 200, retry.text
    assert retry.json()["previous_batch_size"] == 4
    assert retry.json()["batch_size"] == 2
    wait_terminal(studio, retry.json()["job_id"])


def test_train_route_reports_spawn_failure_clearly(studio, monkeypatch):
    make_dataset(studio, "retry-spawn")

    def fail_popen(*args, **kwargs):
        raise OSError("no such executable")

    monkeypatch.setattr(studio.jm.subprocess, "Popen", fail_popen)
    r = studio.client.post(
        "/api/train",
        json={"dataset": "retry-spawn", "type": "character", "name": "Spawn-Anima"},
    )
    assert r.status_code == 500, r.text
    assert "failed to start job: no such executable" in r.json()["detail"]
    listed = studio.client.get("/api/jobs").json()
    failed = [
        j for j in listed if j["dataset"] == "retry-spawn" and j["kind"] == "train"
    ]
    assert failed, "the failed job must stay visible"
    assert failed[0]["status"] == "failed"
    assert failed[0]["finished_at"] is not None
    assert "failed to start job" in failed[0]["error"]
    for job in failed:
        studio.jm._JOBS.pop(job["id"], None)
