"""Upgrade compatibility (0.15): a 0.10.0-era data root opens in 1.0.0.

Builds the layout a 0.10.0 install left behind under tmp_path: a
hand-written config.json without schema_version, datasets with old
validation markers (one with a fingerprint, one legacy marker without),
base models, a stamp-less venv, logs, EBWebView and old repo-root jobs
artifacts. Exercises the current startup/read paths against it with
isolated env vars. The real NSIS in-place upgrade stays a manual
release-machine step (docs/release-checklist.md).
"""

import hashlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.backend import base_models, config, presets, preflight, settings
from scripts.constants import MODEL_PATHS
from scripts.dataset_fingerprint import dataset_fingerprint


def _write_model_stubs(models: Path) -> None:
    for rel in MODEL_PATHS.values():
        target = models / Path(rel).relative_to("models")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"legacy-model-" + target.name.encode())


def _make_dataset(
    root: Path, name: str, image: bytes, with_fingerprint: bool
) -> Path:
    dataset = root / name
    img = dataset / "img"
    img.mkdir(parents=True)
    (img / "0001.jpg").write_bytes(image)
    (img / "0001.txt").write_text("1girl, solo", encoding="utf-8")
    out = dataset / "out"
    out.mkdir()
    marker = {
        "dataset": img.resolve().as_posix(),
        "validated_at": "2025-01-01 00:00:00",
        "total_images": 1,
        "total_captions": 1,
        "params": {"max_steps": 800, "batch_size": 4},
    }
    if with_fingerprint:
        marker["fingerprint"] = dataset_fingerprint(img)
    (out / ".validation.json").write_text(json.dumps(marker), encoding="utf-8")
    return dataset


def _snapshot(root: Path) -> dict[str, tuple[int, str]]:
    if not root.is_dir():
        return {}
    return {
        path.relative_to(root).as_posix(): (
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _build_legacy_tree(tmp_path: Path) -> SimpleNamespace:
    data = tmp_path / "Anima Studio"
    datasets = data / "datasets"
    models = data / "models"
    venv = data / "venv"
    logs = data / "logs"
    jobs_dir = data / "jobs"
    ebwebview = data / "EBWebView"
    for directory in (datasets, models, logs, jobs_dir, ebwebview):
        directory.mkdir(parents=True)
    _write_model_stubs(models)
    for rel in ("Scripts/python.exe", "bin/python"):
        target = venv / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    (logs / "backend-1000-gen1.log").write_text(
        "legacy backend log line\n", encoding="utf-8"
    )
    (logs / "env-setup.log").write_text("legacy env setup\n", encoding="utf-8")
    (ebwebview / "EBWebView").mkdir()
    (ebwebview / "EBWebView" / "Local State").write_text("{}", encoding="utf-8")
    (jobs_dir / "Older-Anima.cancel").write_text("", encoding="utf-8")
    (jobs_dir / "notes.txt").write_text("keep me\n", encoding="utf-8")
    legacy_repo = tmp_path / "legacy-repo"
    (legacy_repo / "jobs").mkdir(parents=True)
    (legacy_repo / "jobs" / "job-old1.json").write_text("{}", encoding="utf-8")
    (legacy_repo / "jobs" / "Old-Anima.cancel").write_text("", encoding="utf-8")
    config_path = data / "config.json"
    config_path.write_text(
        json.dumps(
            {"dataset_dir": "datasets", "legacy_key": {"enabled": True, "note": "kept"}}
        ),
        encoding="utf-8",
    )
    _make_dataset(datasets, "preserved", b"legacy-image-bytes", True)
    _make_dataset(datasets, "legacy-marker", b"legacy-marker-bytes", False)
    return SimpleNamespace(
        data=data,
        datasets=datasets,
        models=models,
        venv=venv,
        logs=logs,
        jobs_dir=jobs_dir,
        ebwebview=ebwebview,
        legacy_repo=legacy_repo,
        config_path=config_path,
    )


@pytest.fixture()
def legacy(tmp_path, monkeypatch):
    tree = _build_legacy_tree(tmp_path)
    import app.backend.datasets as ds
    import app.backend.jobs as jm
    from app.backend import about

    monkeypatch.setenv("ANIMA_DATA_DIR", str(tree.data))
    monkeypatch.setenv("ANIMA_CONFIG", str(tree.config_path))
    monkeypatch.setenv("ANIMA_DATASETS_DIR", str(tree.datasets))
    monkeypatch.setenv("ANIMA_MODELS_DIR", str(tree.models))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tree.venv))
    monkeypatch.setenv("ANIMA_APP_VERSION", "1.0.0")
    monkeypatch.setattr(config, "DATASETS_DIR", tree.datasets)
    monkeypatch.setattr(config, "JOBS_DIR", tree.jobs_dir)
    monkeypatch.setattr(config, "PROJECT_ROOT", tree.legacy_repo)
    monkeypatch.setattr(ds, "DATASETS_DIR", tree.datasets)
    monkeypatch.setattr(jm, "DATASETS_DIR", tree.datasets)
    monkeypatch.setattr(jm, "JOBS_DIR", tree.jobs_dir)
    monkeypatch.setattr(jm, "_JOBS", {})
    monkeypatch.setattr(preflight, "_run_nvidia_smi", lambda: None)
    monkeypatch.setattr(about, "_torch_info", lambda: None)
    monkeypatch.setattr(about, "_git_commit", lambda directory: None)
    about.reset_cache()
    try:
        yield tree
    finally:
        about.reset_cache()


def _data_snapshot(tree) -> dict[str, dict[str, tuple[int, str]]]:
    return {
        "datasets": _snapshot(tree.datasets),
        "models": _snapshot(tree.models),
        "logs": _snapshot(tree.logs),
        "venv": _snapshot(tree.venv),
        "ebwebview": _snapshot(tree.ebwebview),
    }


def test_legacy_config_is_version_1_and_put_preserves_data(legacy):
    effective = settings.effective()
    assert effective["schema_version"] == 1
    assert effective["dataset_dir"] == "datasets"
    assert settings.problems() == []
    before = _data_snapshot(legacy)
    from app.backend import main

    client = TestClient(main.app)
    response = client.put(
        "/api/settings",
        json={"training": {"default_type": "style", "default_batch_size": 2}},
    )

    assert response.status_code == 200, response.text
    assert response.json()["schema_version"] == 1
    assert response.json()["restart_required"] == []
    raw = json.loads(legacy.config_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["dataset_dir"] == "datasets"
    assert raw["legacy_key"] == {"enabled": True, "note": "kept"}
    assert raw["training"]["default_type"] == "style"
    assert _data_snapshot(legacy) == before


def test_configured_relative_dataset_dir_resolves_against_config_dir(
    legacy, monkeypatch
):
    monkeypatch.delenv("ANIMA_DATASETS_DIR")

    assert config._initial_datasets_dir() == legacy.datasets


def test_datasets_and_validation_state_resolve(legacy):
    from app.backend import main

    response = TestClient(main.app).get("/api/datasets")

    assert response.status_code == 200, response.text
    by_name = {entry["name"]: entry for entry in response.json()}
    assert set(by_name) == {"preserved", "legacy-marker"}
    assert by_name["preserved"]["validated"] is True
    assert by_name["preserved"]["validation_stale"] is False
    assert by_name["preserved"]["validation_stale_reason"] is None
    assert by_name["legacy-marker"]["validated"] is False
    assert by_name["legacy-marker"]["validation_stale"] is True
    assert by_name["legacy-marker"]["validation_stale_reason"] == "invalid"


def test_models_registry_and_preflight_accept_existing_install(legacy):
    files = base_models.registry()

    assert [entry["state"] for entry in files] == ["present"] * 3
    assert all(Path(entry["path"]).is_relative_to(legacy.models) for entry in files)
    assert not (legacy.venv / ".anima-sync-stamp").exists()
    logs_before = _snapshot(legacy.logs)
    assert preflight.env_check().status == preflight.OK
    assert preflight.models_check().status == preflight.OK
    assert preflight.datasets_check().status == preflight.OK
    assert _snapshot(legacy.logs) == logs_before
    from app.backend import main

    body = TestClient(main.app).get("/api/models").json()
    assert body["models_dir"] == str(legacy.models)
    assert [entry["state"] for entry in body["files"]] == ["present"] * 3


def test_jobs_dir_moves_to_data_root_and_keeps_files(legacy, monkeypatch):
    import app.backend.jobs as jm

    assert config._initial_jobs_dir() == legacy.jobs_dir
    repo_jobs = legacy.legacy_repo / "jobs"
    repo_before = _snapshot(repo_jobs)
    jm.load_persisted_jobs()
    jm.sweep_stale_artifacts()

    assert _snapshot(repo_jobs) == repo_before
    assert (legacy.jobs_dir / "Older-Anima.cancel").is_file()
    assert (legacy.jobs_dir / "notes.txt").read_text(encoding="utf-8") == "keep me\n"

    monkeypatch.delenv("ANIMA_DATA_DIR")
    assert config._initial_jobs_dir() == legacy.legacy_repo / "jobs"


def test_presets_absent_is_an_empty_list(legacy):
    from app.backend import main

    client = TestClient(main.app)

    assert presets.presets_path() == legacy.data / "presets.json"
    assert not presets.presets_path().exists()
    assert client.get("/api/presets").json() == {"presets": []}


def test_diagnostics_bundle_works_and_excludes_user_data(legacy):
    from app.backend import main

    response = TestClient(main.app).post("/api/diagnostics/export")

    assert response.status_code == 200, response.text
    path = Path(response.json()["path"])
    assert path.is_file()
    assert path.parent == legacy.data / "diagnostics"
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        payloads = {name: archive.read(name) for name in names}
    assert "facts.json" in names
    assert "config.json" in names
    assert "logs/backend-1000-gen1.log" in names
    assert "logs/env-setup.log" in names
    assert not any(
        name.startswith(("datasets/", "models/", "venv/", "EBWebView/"))
        for name in names
    )
    assert not any(name.endswith((".jpg", ".safetensors")) for name in names)
    joined = b"\n".join(payloads.values())
    for marker in (
        b"legacy-image-bytes",
        b"legacy-marker-bytes",
        b"legacy-model-",
        b"1girl, solo",
    ):
        assert marker not in joined
