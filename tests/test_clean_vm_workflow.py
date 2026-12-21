"""Clean-install workflow (0.15): the non-GPU happy path end to end.

Automates the parts of docs/release-checklist.md that need no GPU and no
network: fresh data root (no config file) -> GET /api/preflight ->
PUT /api/settings -> manually imported dataset -> validate -> stub
training -> job history/log -> diagnostics export -> presets -> trash
delete/restore -> health identity. The real-process, desktop-shell and
installer steps are covered by tests/test_backend_restart.py,
tests/e2e_desktop_shell.py and the manual checklist; GPU training,
env sync, model download and the NSIS install stay manual.
"""

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import STUB_TRAIN, TERMINAL, wait_for
from fastapi.testclient import TestClient
from PIL import Image

from scripts.constants import MODEL_PATHS
from scripts.trash import restore_batch

SECRET_CAPTION = "cleanvm-unique-caption-tag"
STUB_MODEL_BYTES = b"cleanvm-stub-model-payload"


def _write_model_stubs(models: Path) -> None:
    for rel in MODEL_PATHS.values():
        target = models / Path(rel).relative_to("models")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(STUB_MODEL_BYTES)


def _prepare_clean_root(tmp_path: Path) -> SimpleNamespace:
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "train.py").write_text(STUB_TRAIN, encoding="utf-8")
    data = tmp_path / "data"
    datasets = data / "datasets"
    models = data / "models"
    venv = data / "venv"
    logs = data / "logs"
    jobs_dir = data / "jobs"
    for directory in (datasets, models, logs, jobs_dir):
        directory.mkdir(parents=True)
    _write_model_stubs(models)
    for rel in ("Scripts/python.exe", "bin/python"):
        target = venv / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    (logs / "env-setup.log").write_text("uv sync ok\n", encoding="utf-8")
    (logs / "backend-1000-gen1.log").write_text("backend started\n", encoding="utf-8")
    (data / "EBWebView").mkdir()
    return SimpleNamespace(
        root=root,
        data=data,
        datasets=datasets,
        models=models,
        venv=venv,
        logs=logs,
        jobs_dir=jobs_dir,
        config_path=data / "config.json",
    )


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    tree = _prepare_clean_root(tmp_path)
    assert not tree.config_path.exists()
    import app.backend.config as config
    import app.backend.datasets as ds
    import app.backend.jobs as jm
    import app.backend.preflight as preflight
    from app.backend import about

    monkeypatch.setenv("ANIMA_DATA_DIR", str(tree.data))
    monkeypatch.setenv("ANIMA_CONFIG", str(tree.config_path))
    monkeypatch.setenv("ANIMA_DATASETS_DIR", str(tree.datasets))
    monkeypatch.setenv("ANIMA_MODELS_DIR", str(tree.models))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tree.venv))
    monkeypatch.setenv("ANIMA_APP_VERSION", "clean-vm-test")
    monkeypatch.setenv("STUB_SLEEP", "0")
    for name in ("STUB_FAIL", "STUB_OOM", "STUB_DISK_FULL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "DATASETS_DIR", tree.datasets)
    monkeypatch.setattr(config, "JOBS_DIR", tree.jobs_dir)
    monkeypatch.setattr(config, "PROJECT_ROOT", tree.root)
    monkeypatch.setattr(ds, "DATASETS_DIR", tree.datasets)
    monkeypatch.setattr(jm, "DATASETS_DIR", tree.datasets)
    monkeypatch.setattr(jm, "JOBS_DIR", tree.jobs_dir)
    monkeypatch.setattr(jm, "PROJECT_ROOT", tree.root)
    monkeypatch.setattr(jm, "_JOBS", {})
    monkeypatch.setattr(
        preflight,
        "_disk_usage",
        lambda path: SimpleNamespace(total=500 * 1024**3, free=100 * 1024**3),
    )
    monkeypatch.setattr(
        preflight, "_run_nvidia_smi", lambda: (0, "NVIDIA GeForce RTX 5090, 572.61\n")
    )
    monkeypatch.setattr(preflight, "_read_webview2_version", lambda: "120.0.2345.67")
    monkeypatch.setattr(preflight, "_find_uv", lambda: tree.root / "uv.exe")
    monkeypatch.setattr(about, "_torch_info", lambda: None)
    monkeypatch.setattr(about, "_git_commit", lambda directory: None)
    about.reset_cache()
    from app.backend import main

    tree.client = TestClient(main.app)
    try:
        yield tree
    finally:
        about.reset_cache()


def _assert_preflight_reports_checks(studio):
    response = studio.client.get("/api/preflight")
    assert response.status_code == 200, response.text
    body = response.json()
    assert [check["id"] for check in body["checks"]] == [
        "gpu",
        "disk",
        "uv",
        "webview2",
        "env",
        "models",
        "datasets",
        "rule34",
    ]
    assert all(
        check["status"] == "ok"
        for check in body["checks"]
        if check["id"] != "rule34"
    ), body["checks"]
    rule34 = next(check for check in body["checks"] if check["id"] == "rule34")
    assert rule34["status"] in ("ok", "warning")
    if rule34["status"] == "warning":
        assert rule34["action"] == "rule34-credentials"
    assert body["ready"] is True
    assert body["train_ready"] is True


def _configure_and_import_dataset(studio):
    saved = studio.client.put(
        "/api/settings", json={"dataset_dir": str(studio.datasets)}
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["schema_version"] == 1
    assert saved.json()["restart_required"] == ["dataset_dir"]
    assert studio.config_path.is_file()

    img = studio.datasets / "imported" / "img"
    img.mkdir(parents=True)
    Image.new("RGB", (16, 16), (200, 30, 30)).save(img / "0001.jpg", "JPEG")
    (img / "0001.txt").write_text(SECRET_CAPTION, encoding="utf-8")

    listed = studio.client.get("/api/datasets")
    assert listed.status_code == 200, listed.text
    assert [entry["name"] for entry in listed.json()] == ["imported"]
    validated = studio.client.post(
        "/api/datasets/imported/validate",
        json={"training_type": "character", "batch_size": 4},
    )
    assert validated.status_code == 200, validated.text
    assert validated.json()["valid"] is True


def _train_and_check_history(studio):
    response = studio.client.post(
        "/api/train",
        json={"dataset": "imported", "type": "character", "name": "CleanVm-Anima"},
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]

    def current_job():
        jobs = studio.client.get("/api/jobs").json()
        return next((job for job in jobs if job["id"] == job_id), None)

    assert wait_for(
        lambda: (current_job() or {}).get("status") in TERMINAL, 20
    ), "job never finished"
    job = current_job()
    assert job["status"] == "completed", job.get("error")
    log = studio.client.get(f"/api/jobs/{job_id}/log")
    assert log.status_code == 200, log.text
    assert any("stub: training started" in line for line in log.json()["lines"])
    record = json.loads(
        (studio.jobs_dir / f"{job_id}.json").read_text(encoding="utf-8")
    )
    assert record["status"] == "completed"


def _check_diagnostics_export(studio):
    response = studio.client.post("/api/diagnostics/export")
    assert response.status_code == 200, response.text
    path = Path(response.json()["path"])
    assert path.is_file()
    assert path.parent == studio.data / "diagnostics"
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        payloads = {name: archive.read(name) for name in names}
    assert "facts.json" in names
    assert "config.json" in names
    assert "logs/backend-1000-gen1.log" in names
    assert "logs/env-setup.log" in names
    for name in names:
        assert not name.startswith(("datasets/", "models/", "venv/"))
        assert not name.endswith((".jpg", ".safetensors"))
    joined = b"\n".join(payloads.values())
    assert SECRET_CAPTION.encode() not in joined
    assert STUB_MODEL_BYTES not in joined


def _check_presets_round_trip(studio):
    assert studio.client.get("/api/presets").json() == {"presets": []}
    preset = {
        "name": "clean-vm",
        "type": "character",
        "advanced": {"batch_size": "4", "rebalance": True},
        "runs": [{"id": 1, "label": "A", "max_steps": "", "learning_rate": ""}],
    }
    saved = studio.client.put("/api/presets", json={"presets": [preset]})
    assert saved.status_code == 200, saved.text
    body = studio.client.get("/api/presets").json()
    assert [entry["name"] for entry in body["presets"]] == ["clean-vm"]
    assert (studio.data / "presets.json").is_file()


def _delete_to_trash_and_restore(studio):
    dataset = studio.datasets / "imported"
    response = studio.client.request(
        "DELETE", "/api/datasets/imported", json={"confirm_name": "imported"}
    )
    assert response.status_code == 200, response.text
    assert response.json()["deleted"] == "imported"
    assert not dataset.exists()
    batch = Path(response.json()["trash_dir"])
    assert batch.is_dir()

    restored = restore_batch(batch)

    assert restored["restored"] == ["imported"]
    assert restored["conflicts"] == []
    assert restored["removed"] is True
    assert (dataset / "img" / "0001.jpg").is_file()
    assert [entry["name"] for entry in studio.client.get("/api/datasets").json()] == [
        "imported"
    ]


def _check_health_identity(studio):
    response = studio.client.get("/api/health")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True
    assert body["service"] == "anima-studio"
    assert body["version"] == "clean-vm-test"
    assert isinstance(body["pid"], int)
    assert body["project_root"] == str(studio.root)
    assert body["data_dir"] == str(studio.data)
    assert body["datasets_dir"] == str(studio.datasets)
    assert body["jobs_dir"] == str(studio.jobs_dir)


def test_clean_vm_first_run_happy_path(studio):
    _assert_preflight_reports_checks(studio)
    _configure_and_import_dataset(studio)
    _train_and_check_history(studio)
    _check_diagnostics_export(studio)
    _check_presets_round_trip(studio)
    _delete_to_trash_and_restore(studio)
    _check_health_identity(studio)
