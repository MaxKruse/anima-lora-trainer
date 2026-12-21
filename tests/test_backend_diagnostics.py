"""Diagnostics bundle (0.13): a support request answered with a zip.

POST /api/diagnostics/export writes facts, the redacted config, recent
backend logs and the newest job records (with log tails) under the data
dir. Datasets, images, captions and model weights never enter the
bundle; every source is tolerated missing (a dev run has no backend
logs).
"""

import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.backend import config, diagnostics


@pytest.fixture()
def data(tmp_path, monkeypatch):
    """A shaped data base: config with a secret, backend logs, job
    records + logs, and a datasets folder that must never leak in."""
    base = tmp_path / "data"
    (base / "logs").mkdir(parents=True)
    cfg = base / "config.json"
    cfg.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_dir": "datasets",
                "download": {
                    "api_token": "hunter2",
                    "rule34_api_key": "0123456789abcdef0123456789abcdef",
                    "rate_limit": 2400,
                },
            }
        ),
        encoding="utf-8",
    )
    (base / "logs" / "backend-1000-gen1.log").write_text(
        "backend line\n" * 10, encoding="utf-8"
    )
    (base / "logs" / "env-setup.log").write_text("uv sync ok\n", encoding="utf-8")
    jobs = base / "jobs"
    jobs.mkdir()
    record = {
        "id": "train-abc",
        "kind": "train",
        "label": "Sample (character)",
        "dataset": "sample",
        "training_type": "character",
        "lora_names": [],
        "command": [],
        "status": "failed",
        "started_at": 10.0,
        "finished_at": 20.0,
        "error": "CUDA out of memory",
    }
    (jobs / "train-abc.json").write_text(json.dumps(record), encoding="utf-8")
    (jobs / "logs").mkdir()
    (jobs / "logs" / "train-abc.log").write_text("step 1\nCUDA out of memory\n", encoding="utf-8")
    # A dataset with images: nothing from here may enter the bundle.
    (base / "datasets" / "sample" / "img").mkdir(parents=True)
    (base / "datasets" / "sample" / "img" / "0001.jpg").write_bytes(b"secret-image")

    monkeypatch.setattr(config, "JOBS_DIR", jobs)
    monkeypatch.setenv("ANIMA_CONFIG", str(cfg))
    return base


def _read_zip(path):
    with zipfile.ZipFile(path) as zf:
        return {name: zf.read(name) for name in zf.namelist()}


def test_bundle_contents_and_redaction(data):
    dest = diagnostics.build_bundle(data / "out")
    assert dest.is_file()
    names = _read_zip(dest).keys()
    facts = json.loads(_read_zip(dest)["facts.json"])
    assert facts["app_version"]
    for key in ("engine_commit", "python", "torch", "uv_lock", "gpu", "memory"):
        assert key in facts
    assert facts["disk"]["free_bytes"] > 0
    # The config is in, its secret key is redacted, the rest survives.
    cfg = json.loads(_read_zip(dest)["config.json"])
    assert cfg["dataset_dir"] == "datasets"
    assert cfg["download"]["api_token"] == "[redacted]"
    assert cfg["download"]["rule34_api_key"] == "[redacted]"
    assert cfg["download"]["rate_limit"] == 2400
    # Recent logs + job records + job log tail.
    assert "logs/backend-1000-gen1.log" in names
    assert "logs/env-setup.log" in names
    assert "jobs/train-abc.json" in names
    assert "jobs/logs/train-abc.log" in names
    assert b"CUDA out of memory" in _read_zip(dest)["jobs/logs/train-abc.log"]
    # No dataset content anywhere in the bundle.
    joined = b"\n".join(_read_zip(dest).values())
    assert b"secret-image" not in joined
    assert not any("datasets/" in n for n in names)


def test_bundle_tolerates_missing_sources(tmp_path, monkeypatch):
    base = tmp_path / "empty"
    base.mkdir()
    monkeypatch.setattr(config, "JOBS_DIR", base / "jobs")  # absent
    monkeypatch.setenv("ANIMA_CONFIG", str(base / "absent-config.json"))
    dest = diagnostics.build_bundle(base / "out")
    names = _read_zip(dest).keys()
    assert "facts.json" in names
    assert "config.json" not in names
    assert not any(n.startswith("logs/") for n in names)
    assert not any(n.startswith("jobs/") for n in names)


def test_backend_logs_are_tail_capped(data, monkeypatch):
    big = data / "logs" / "backend-2000-gen1.log"
    big.write_bytes(b"x" * (3 * 1024 * 1024))  # over the 1 MB cap
    monkeypatch.setattr(diagnostics, "LOG_TAIL_BYTES", 100 * 1024)
    dest = diagnostics.build_bundle(data / "out")
    payload = _read_zip(dest)["logs/backend-2000-gen1.log"]
    assert len(payload) <= 100 * 1024 + 64
    assert payload.startswith(b"[... earlier output truncated ...]")


def test_only_newest_records_are_included(data):
    for i in range(25):
        record = {
            "id": f"train-{i:02d}",
            "kind": "train",
            "label": "L",
            "dataset": "sample",
            "training_type": "",
            "lora_names": [],
            "command": [],
            "status": "completed",
            "started_at": float(i),
            "finished_at": float(i) + 1,
        }
        (data / "jobs" / f"train-{i:02d}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )
    dest = diagnostics.build_bundle(data / "out")
    names = [n for n in _read_zip(dest).keys() if n.startswith("jobs/train-")]
    assert len(names) == 20  # the roadmap's "last N job records"
    # The oldest entries fall off; the fixture's record (started_at 10)
    # and the newest survive.
    assert "jobs/train-00.json" not in names
    assert "jobs/train-24.json" in names
    assert "jobs/train-abc.json" in names


# ── Route level ───────────────────────────────────────────────────────────


def test_export_route(data):
    from app.backend import main

    client = TestClient(main.app)
    r = client.post("/api/diagnostics/export")
    assert r.status_code == 200, r.text
    body = r.json()
    from pathlib import Path

    path = Path(body["path"])
    assert path.is_file()
    assert body["bytes"] == path.stat().st_size
    assert path.name.startswith("diagnostics-")
