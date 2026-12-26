"""Optional sidecar capabilities (0.14): GET /api/capabilities reports which
Rust sidecars are present, and download/prep answer 503 (not 500) when a
required sidecar is not included in the build."""

import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.backend import config
from app.backend import datasets as ds_mod
from app.backend import jobs as jm
from app.backend import settings as settings_store

TEST_API_KEY = "0123456789abcdef0123456789abcdef"


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setattr(config, "DATASETS_DIR", datasets)
    monkeypatch.setattr(ds_mod, "DATASETS_DIR", datasets)
    monkeypatch.setattr(config, "BIN_DIR", bin_dir)
    monkeypatch.setattr(jm, "_JOBS", {})
    monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
    from app.backend import main

    return SimpleNamespace(
        client=TestClient(main.app), datasets=datasets, bin_dir=bin_dir
    )


def _sidecar_name(tool: str) -> str:
    return f"{tool}.exe" if os.name == "nt" else tool


def _install_sidecar(bin_dir, tool: str) -> None:
    (bin_dir / _sidecar_name(tool)).write_bytes(b"stub")


def _save_credentials() -> None:
    settings_store.save(
        {
            "download": {
                "rule34_api_key": TEST_API_KEY,
                "rule34_user_id": "12345",
            }
        }
    )


def _fake_start(calls: list):
    def start(kind, label, cmd, **kwargs):
        calls.append((kind, label, cmd, kwargs))
        return SimpleNamespace(id=f"{kind}-test", on_finish=None)

    return start


# ── Capabilities route ────────────────────────────────────────────────────


def test_capabilities_reports_both_sidecars_present(studio):
    _install_sidecar(studio.bin_dir, "rust34-downloader")
    _install_sidecar(studio.bin_dir, "rust-image-resizer")

    r = studio.client.get("/api/capabilities")

    assert r.status_code == 200, r.text
    assert r.json() == {
        "sidecars": {"download": True, "enhance": True},
        "missing": [],
        "sidecars_dir": str(studio.bin_dir),
    }


def test_capabilities_reports_both_sidecars_missing(studio):
    r = studio.client.get("/api/capabilities")

    assert r.status_code == 200, r.text
    assert r.json() == {
        "sidecars": {"download": False, "enhance": False},
        "missing": ["download", "enhance"],
        "sidecars_dir": str(studio.bin_dir),
    }


def test_capabilities_reports_partial_install(studio):
    _install_sidecar(studio.bin_dir, "rust-image-resizer")

    r = studio.client.get("/api/capabilities")

    assert r.status_code == 200, r.text
    assert r.json()["sidecars"] == {"download": False, "enhance": True}
    assert r.json()["missing"] == ["download"]


# ── Download route ────────────────────────────────────────────────────────


@pytest.mark.parametrize("dryrun", [False, True])
def test_download_missing_sidecar_is_503_without_spawning_a_job(studio, dryrun):
    r = studio.client.post(
        "/api/download",
        json={"dataset": "newds", "query": "abc", "dryrun": dryrun},
    )

    assert r.status_code == 503, r.text
    detail = r.json()["detail"]
    assert "not included in this build" in detail
    assert "prep" in detail.lower()
    assert "training" in detail.lower()
    assert "release build" in detail.lower()
    assert jm._JOBS == {}


def test_download_with_sidecar_starts_the_downloader_job(studio, monkeypatch):
    _install_sidecar(studio.bin_dir, "rust34-downloader")
    _save_credentials()
    calls: list = []
    monkeypatch.setattr(jm, "start_sidecar", _fake_start(calls))

    r = studio.client.post(
        "/api/download",
        json={"dataset": "newds", "query": "abc", "dryrun": True},
    )

    assert r.status_code == 200, r.text
    assert r.json() == {"job_id": "download-test"}
    assert len(calls) == 1
    kind, _label, cmd, _kwargs = calls[0]
    assert kind == "download"
    assert cmd[0] == str(studio.bin_dir / _sidecar_name("rust34-downloader"))
    assert cmd[cmd.index("-p") + 1] == "60"
    assert TEST_API_KEY not in " ".join(cmd)
    assert _kwargs["extra_env"] == {
        "RULE34_API_KEY": TEST_API_KEY,
        "RULE34_USER_ID": "12345",
    }


def test_download_to_existing_dataset_uses_settings_defaults(studio, monkeypatch):
    _install_sidecar(studio.bin_dir, "rust34-downloader")
    settings_store.save(
        {
            "download": {
                "rule34_api_key": TEST_API_KEY,
                "rule34_user_id": "12345",
                "rate_limit": 30,
                "max_files": 42,
            }
        }
    )
    existing = studio.datasets / "existing"
    (existing / "img").mkdir(parents=True)
    calls: list = []
    monkeypatch.setattr(jm, "start_sidecar", _fake_start(calls))

    r = studio.client.post(
        "/api/download",
        json={"dataset": "existing", "query": "abc", "dryrun": True},
    )

    assert r.status_code == 200, r.text
    cmd = calls[0][2]
    assert cmd[cmd.index("-o") + 1] == str(existing / "downloads")
    assert cmd[cmd.index("-p") + 1] == "30"
    assert cmd[cmd.index("--max-pid") + 1] == "42"


def test_download_without_credentials_is_400_with_help(studio, monkeypatch):
    _install_sidecar(studio.bin_dir, "rust34-downloader")
    calls: list = []
    monkeypatch.setattr(jm, "start_sidecar", _fake_start(calls))

    r = studio.client.post(
        "/api/download",
        json={"dataset": "newds", "query": "abc", "dryrun": True},
    )

    assert r.status_code == 400, r.text
    detail = r.json()["detail"]
    assert "Rule34 API credentials are not configured" in detail
    assert "Settings > Download defaults" in detail
    assert "https://rule34.xxx/index.php?page=account&s=options" in detail
    assert "Account > Options > API Access Credentials" in detail
    assert calls == []


def test_download_cancel_does_not_start_the_prep_chain(studio, monkeypatch):
    """A cancelled download sidecar must not run the post-download prep
    chain: on_finish only advances on completed jobs (0.15)."""
    from app.backend.routers import download as download_routes
    from app.backend.schemas import DownloadRequest

    _save_credentials()
    job = SimpleNamespace(id="download-test", on_finish=None)
    chains: list = []
    monkeypatch.setattr(
        download_routes, "_sidecar", lambda component: "fake-downloader"
    )
    monkeypatch.setattr(
        download_routes.jm, "start_sidecar", lambda *a, **k: job
    )
    monkeypatch.setattr(
        download_routes, "_start_prep_chain", lambda *a, **k: chains.append((a, k))
    )

    result = download_routes.download_start(
        DownloadRequest(dataset="newds", query="abc")
    )

    assert result == {"job_id": "download-test"}
    assert job.on_finish is not None
    job.on_finish(SimpleNamespace(status="cancelled", error=None))
    assert chains == []
    job.on_finish(SimpleNamespace(status="completed", error=None))
    assert len(chains) == 1


# ── Prep route ────────────────────────────────────────────────────────────


def test_prep_enhance_missing_sidecar_is_503_without_spawning_a_job(studio):
    (studio.datasets / "sample" / "img").mkdir(parents=True)

    r = studio.client.post(
        "/api/prep", json={"dataset": "sample", "stages": ["enhance"]}
    )

    assert r.status_code == 503, r.text
    detail = r.json()["detail"]
    assert "not included in this build" in detail
    assert "release build" in detail.lower()
    assert jm._JOBS == {}


def test_prep_enhance_with_sidecar_starts_the_resizer_job(studio, monkeypatch):
    _install_sidecar(studio.bin_dir, "rust-image-resizer")
    (studio.datasets / "sample" / "img").mkdir(parents=True)
    calls: list = []
    monkeypatch.setattr(jm, "start_sidecar", _fake_start(calls))

    r = studio.client.post(
        "/api/prep", json={"dataset": "sample", "stages": ["enhance"]}
    )

    assert r.status_code == 200, r.text
    assert r.json()["job_id"] == "prep-test"
    assert len(calls) == 1
    cmd = calls[0][2]
    assert cmd[0] == str(studio.bin_dir / _sidecar_name("rust-image-resizer"))
    assert cmd[cmd.index("--codec") + 1] == "jpeg"


def test_prep_other_stage_works_without_sidecars(studio, monkeypatch):
    img = studio.datasets / "sample" / "img"
    img.mkdir(parents=True)
    (img / "one.jpg").write_bytes(b"image")
    calls: list = []
    monkeypatch.setattr(jm, "start_sidecar", _fake_start(calls))

    r = studio.client.post(
        "/api/prep",
        json={
            "dataset": "sample",
            "stages": ["dedupe"],
            "dedupe_target": "img",
            "dedupe_apply": False,
        },
    )

    assert r.status_code == 200, r.text
    assert len(calls) == 1
    assert calls[0][2][1].endswith("dedupe_images.py")
