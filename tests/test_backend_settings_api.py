"""GET/PUT /api/settings over the real FastAPI app.

The route answers with the effective settings (defaults filled in), the
resolved absolute directories, and the config file location/state. PUT
validates strictly (400s with clear messages) and flags keys whose change
only takes effect after an app restart.
"""

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setenv("ANIMA_CONFIG", str(path))
    return path


@pytest.fixture
def client(cfg):
    from app.backend import main

    return TestClient(main.app)


def test_get_settings_without_file(client, cfg):
    r = client.get("/api/settings")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["config_exists"] is False
    assert body["config_path"] == str(cfg)
    assert body["schema_version"] == 1
    assert body["settings"]["dataset_dir"] is None
    assert body["settings"]["download"]["rate_limit"] == 60
    assert body["settings"]["training"]["default_type"] == "character"
    # The resolved dataset dir is the one the backend actually uses.
    from app.backend import config

    assert body["resolved"]["dataset_dir"] == str(config.DATASETS_DIR)


def test_put_roundtrip_persists(client, cfg):
    r = client.put(
        "/api/settings",
        json={
            "download": {"rate_limit": 100},
            "training": {"default_batch_size": 8, "default_steps_style": 2000},
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["settings"]["download"]["rate_limit"] == 100
    assert r.json()["restart_required"] == []

    raw = json.loads(cfg.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["download"]["rate_limit"] == 100
    assert raw["training"]["default_batch_size"] == 8
    assert raw["training"]["default_steps_style"] == 2000

    body = client.get("/api/settings").json()
    assert body["config_exists"] is True
    assert body["settings"]["download"]["rate_limit"] == 100
    assert body["settings"]["training"]["default_batch_size"] == 8
    assert body["settings"]["training"]["default_steps_style"] == 2000


def test_put_dataset_dir_requires_restart(client, cfg):
    r = client.put("/api/settings", json={"dataset_dir": str(cfg.parent / "ds2")})
    assert r.status_code == 200, r.text
    assert r.json()["restart_required"] == ["dataset_dir"]


def test_put_unknown_key_is_400(client):
    r = client.put("/api/settings", json={"bogus": 1})
    assert r.status_code == 400
    assert "bogus" in r.json()["detail"]


def test_put_wrong_type_is_400(client):
    r = client.put("/api/settings", json={"dataset_dir": 5})
    assert r.status_code == 400
    assert "dataset_dir" in r.json()["detail"]


def test_put_non_object_body_is_400(client):
    r = client.put("/api/settings", content="[1, 2]", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_put_corrupt_file_is_repaired(client, cfg):
    cfg.write_text("{not json", encoding="utf-8")
    body = client.get("/api/settings").json()
    assert body["config_error"]  # corruption is surfaced, not hidden
    r = client.put("/api/settings", json={"download": {"rate_limit": 50}})
    assert r.status_code == 200, r.text
    raw = json.loads(cfg.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["download"]["rate_limit"] == 50
