"""GET /api/about: the facts the Settings/About panel shows.

The torch probe is the slow part (several seconds in a real training
env), so the route caches the whole payload and the tests patch the
probes instead of importing torch.
"""

import pytest


@pytest.fixture
def client(monkeypatch):
    from app.backend import about

    monkeypatch.setattr(about, "_torch_info", lambda: {"version": "2.9.0", "cuda": "13.0"})
    monkeypatch.setattr(about, "_git_commit", lambda directory: "abc1234")
    about.reset_cache()
    from fastapi.testclient import TestClient

    from app.backend import main

    yield TestClient(main.app)
    about.reset_cache()


def test_about_route_shape(client, monkeypatch):
    monkeypatch.setenv("ANIMA_APP_VERSION", "0.11.0")
    body = client.get("/api/about").json()
    assert body["app_version"] == "0.11.0"
    assert isinstance(body["engine_commit"], str)
    assert body["python"].count(".") >= 1  # e.g. 3.13.x
    assert body["torch"] == {"version": "2.9.0", "cuda": "13.0"}
    assert body["uv_lock"]  # the repo ships one


def test_app_version_falls_back_to_dev(client, monkeypatch):
    monkeypatch.delenv("ANIMA_APP_VERSION", raising=False)
    body = client.get("/api/about").json()
    assert body["app_version"] == "dev"


def test_torch_probe_degrades_without_torch(monkeypatch):
    from app.backend import about

    def no_torch():
        return None

    monkeypatch.setattr(about, "_torch_info", no_torch)
    about.reset_cache()
    body = about.about()
    assert body["torch"] is None
    about.reset_cache()


def test_about_reports_license_metadata(client):
    from app.backend import config

    licenses = client.get("/api/about").json()["licenses"]
    assert licenses["app"] == "MIT"
    assert licenses["engine"] == "Apache-2.0"
    assert licenses["sidecars"] == "MIT"
    assert licenses["dir"] == str(config.PROJECT_ROOT / "licenses")
    for name in (
        "ANIMA_STUDIO_LICENSE.txt",
        "SD_SCRIPTS_LICENSE.txt",
        "SIDECARS_LICENSE.txt",
    ):
        assert name in licenses["files"]


def test_about_licenses_tolerates_missing_directory(monkeypatch, tmp_path):
    from app.backend import about

    monkeypatch.setattr(about.config, "PROJECT_ROOT", tmp_path)
    about.reset_cache()
    try:
        licenses = about.about()["licenses"]
    finally:
        about.reset_cache()
    assert licenses == {
        "app": "MIT",
        "engine": "Apache-2.0",
        "sidecars": "MIT",
        "dir": str(tmp_path / "licenses"),
        "files": [],
    }


def test_engine_commit_prefers_sd_scripts(monkeypatch, tmp_path):
    from app.backend import about

    calls = []

    def fake_git(directory):
        calls.append(directory)
        return "abc1234" if directory.name == "sd-scripts" else None

    monkeypatch.setattr(about, "_git_commit", fake_git)
    monkeypatch.setattr(about.config, "PROJECT_ROOT", tmp_path)
    about.reset_cache()
    body = about.about()
    assert body["engine_commit"] == "abc1234"
    assert calls[0].name == "sd-scripts"  # sd-scripts revision first
    about.reset_cache()