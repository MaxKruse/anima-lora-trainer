"""GET /api/health identity payload (0.15).

The desktop shell tells an adopted Anima Studio backend from a foreign
listener by this payload, so it stays cheap and secret-free: identity strings
plus the pid, no torch/about imports.
"""

import json
import os

from app.backend import config, main


def test_health_reports_service_identity():
    body = main.health()

    assert body["ok"] is True
    assert body["service"] == "anima-studio"
    assert body["pid"] == os.getpid()
    assert body["project_root"] == str(config.PROJECT_ROOT)
    assert body["datasets_dir"] == str(config.DATASETS_DIR)
    assert body["jobs_dir"] == str(config.JOBS_DIR)


def test_health_version_prefers_env(monkeypatch):
    monkeypatch.setenv("ANIMA_APP_VERSION", "9.9.9")

    assert main.health()["version"] == "9.9.9"


def test_health_version_defaults_to_dev(monkeypatch):
    monkeypatch.delenv("ANIMA_APP_VERSION", raising=False)

    assert main.health()["version"] == "dev"


def test_health_data_dir_reflects_env(monkeypatch, tmp_path):
    data = tmp_path / "data"
    monkeypatch.setenv("ANIMA_DATA_DIR", str(data))

    assert main.health()["data_dir"] == str(data)


def test_health_data_dir_is_none_when_unset(monkeypatch):
    monkeypatch.delenv("ANIMA_DATA_DIR", raising=False)

    assert main.health()["data_dir"] is None


def test_health_payload_is_json_serializable():
    encoded = json.dumps(main.health())

    assert json.loads(encoded)["service"] == "anima-studio"


def test_health_route_over_http(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ANIMA_APP_VERSION", "route-test")
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))

    response = TestClient(main.app).get("/api/health")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True
    assert body["service"] == "anima-studio"
    assert body["version"] == "route-test"
    assert body["pid"] == os.getpid()
    assert body["data_dir"] == str(tmp_path / "data")
