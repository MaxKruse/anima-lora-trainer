"""First-run preflight checks (app.backend.preflight).

Each check reports ok / warning / blocking with one clear next action.
The training gate blocks only on conditions that would actually make
training fail (models, environment, disk) - a missing GPU is a warning,
not a gate. OS-dependent probes are module-level indirections the tests
patch, so every check runs hermetically.
"""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.backend import config, preflight, settings

GB = 1024**3

MODEL_FILES = (
    "diffusion_model/anima-base-v1.0.safetensors",
    "text_encoder/qwen_3_06b_base.safetensors",
    "vae/qwen_image_vae.safetensors",
)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """A throwaway world with every check green by default; each test
    flips exactly one thing."""
    models = tmp_path / "models"
    for rel in MODEL_FILES:
        target = models / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"model-bytes")
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    venv = tmp_path / "venv"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "Scripts" / "python.exe").write_bytes(b"")
    (venv / "bin").mkdir()
    (venv / "bin" / "python").write_bytes(b"")
    (tmp_path / "uv.lock").write_bytes(b"lock-bytes")
    (venv / ".anima-sync-stamp").write_text(
        hashlib.sha256(b"lock-bytes").hexdigest(), encoding="utf-8"
    )

    monkeypatch.setenv("ANIMA_MODELS_DIR", str(models))
    monkeypatch.setenv("ANIMA_DATASETS_DIR", str(datasets))
    monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(venv))
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "DATASETS_DIR", datasets)
    monkeypatch.setattr(
        preflight, "_run_nvidia_smi", lambda: (0, "NVIDIA GeForce RTX 5090, 572.61\n")
    )
    monkeypatch.setattr(
        preflight, "_disk_usage", lambda path: SimpleNamespace(total=500 * GB, free=100 * GB)
    )
    monkeypatch.setattr(preflight, "_read_webview2_version", lambda: "120.0.2345.67")
    uv_bin = tmp_path / "bin"
    uv_bin.mkdir()
    (uv_bin / "uv.exe").write_bytes(b"")
    monkeypatch.setenv("PATH", str(uv_bin))
    bin_dir = tmp_path / "bin"
    exe = "rust34-downloader.exe" if os.name == "nt" else "rust34-downloader"
    (bin_dir / exe).write_bytes(b"stub")
    monkeypatch.setattr(config, "BIN_DIR", bin_dir)
    settings.save(
        {
            "download": {
                "rule34_api_key": "0123456789abcdef0123456789abcdef",
                "rule34_user_id": "12345",
            }
        }
    )
    return SimpleNamespace(
        root=tmp_path, models=models, datasets=datasets, venv=venv,
        lock=tmp_path / "uv.lock", bin_dir=bin_dir,
    )


def check_by_id(checks, check_id):
    return next(c for c in checks if c.id == check_id)


class TestGpu:
    def test_gpu_ok(self, isolated):
        check = preflight.gpu_check()
        assert check.status == preflight.OK
        assert "RTX 5090" in check.detail
        assert "572.61" in check.detail

    def test_gpu_missing_is_a_warning(self, isolated, monkeypatch):
        monkeypatch.setattr(preflight, "_run_nvidia_smi", lambda: None)
        check = preflight.gpu_check()
        assert check.status == preflight.WARNING

    def test_gpu_error_output_is_a_warning(self, isolated, monkeypatch):
        monkeypatch.setattr(preflight, "_run_nvidia_smi", lambda: (1, ""))
        assert preflight.gpu_check().status == preflight.WARNING


class TestDisk:
    def test_disk_ok(self, isolated):
        assert preflight.disk_check().status == preflight.OK

    def test_disk_low_is_a_warning(self, isolated, monkeypatch):
        monkeypatch.setattr(
            preflight, "_disk_usage", lambda path: SimpleNamespace(total=500 * GB, free=10 * GB)
        )
        assert preflight.disk_check().status == preflight.WARNING

    def test_disk_critical_is_blocking(self, isolated, monkeypatch):
        monkeypatch.setattr(
            preflight, "_disk_usage", lambda path: SimpleNamespace(total=500 * GB, free=2 * GB)
        )
        check = preflight.disk_check()
        assert check.status == preflight.BLOCKING


class TestUv:
    def test_uv_found_on_path(self, isolated):
        check = preflight.uv_check()
        assert check.status == preflight.OK
        assert "uv.exe" in check.detail

    def test_uv_missing_is_blocking(self, isolated, monkeypatch, tmp_path):
        monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
        monkeypatch.setattr(Path, "home", lambda: tmp_path / "no-home")
        check = preflight.uv_check()
        assert check.status == preflight.BLOCKING
        assert check.action == "install-uv"

    def test_find_uv_in_matches_only_uv_binaries(self, tmp_path):
        (tmp_path / "other.exe").write_bytes(b"")
        assert preflight._find_uv_in([tmp_path]) is None
        (tmp_path / "uv.exe").write_bytes(b"")
        assert preflight._find_uv_in([tmp_path]) == tmp_path / "uv.exe"


class TestWebview2:
    def test_webview2_present(self, isolated):
        check = preflight.webview2_check()
        assert check.status == preflight.OK
        assert "120.0.2345.67" in check.detail

    def test_webview2_missing_is_a_warning(self, isolated, monkeypatch):
        monkeypatch.setattr(preflight, "_read_webview2_version", lambda: None)
        assert preflight.webview2_check().status == preflight.WARNING

    def test_webview2_skipped_on_other_platforms(self, isolated, monkeypatch):
        monkeypatch.setattr(preflight.sys, "platform", "linux")
        check = preflight.webview2_check()
        assert check.status == preflight.OK


class TestEnv:
    def test_env_ok_with_matching_stamp(self, isolated):
        assert preflight.env_check().status == preflight.OK

    def test_env_missing_venv_is_blocking(self, isolated, monkeypatch):
        monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(isolated.root / "no-venv"))
        assert preflight.env_check().status == preflight.BLOCKING

    def test_env_venv_without_python_is_blocking(self, isolated, monkeypatch):
        bare = isolated.root / "bare-venv"
        bare.mkdir()
        monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(bare))
        assert preflight.env_check().status == preflight.BLOCKING

    def test_env_stale_stamp_is_a_warning(self, isolated):
        (isolated.venv / ".anima-sync-stamp").write_text("stale", encoding="utf-8")
        check = preflight.env_check()
        assert check.status == preflight.WARNING
        assert "uv.lock" in check.detail

    def test_env_dev_venv_without_stamp_is_ok(self, isolated, monkeypatch):
        """A dev checkout keeps a plain .venv under the project root with
        no stamp file: the venv itself is the readiness signal."""
        monkeypatch.delenv("UV_PROJECT_ENVIRONMENT")
        dev_venv = isolated.root / ".venv"
        (dev_venv / "Scripts").mkdir(parents=True)
        (dev_venv / "Scripts" / "python.exe").write_bytes(b"")
        assert preflight.env_check().status == preflight.OK


class TestModels:
    def test_models_ok(self, isolated):
        assert preflight.models_check().status == preflight.OK

    def test_models_missing_is_blocking(self, isolated):
        (isolated.models / MODEL_FILES[0]).unlink()
        check = preflight.models_check()
        assert check.status == preflight.BLOCKING
        assert check.action == "download-models"
        assert "anima-base-v1.0.safetensors" in check.detail

    def test_models_zero_byte_file_is_blocking(self, isolated):
        (isolated.models / MODEL_FILES[2]).write_bytes(b"")
        check = preflight.models_check()
        assert check.status == preflight.BLOCKING
        assert "qwen_image_vae.safetensors" in check.detail


class TestDatasetsDir:
    def test_datasets_ok(self, isolated):
        assert preflight.datasets_check().status == preflight.OK

    def test_datasets_missing_folder_is_created(self, isolated, monkeypatch, tmp_path):
        fresh = tmp_path / "fresh-datasets"
        monkeypatch.setattr(config, "DATASETS_DIR", fresh)
        check = preflight.datasets_check()
        assert check.status == preflight.OK
        assert fresh.is_dir()


class TestRule34:
    def test_credentials_ok(self, isolated):
        check = preflight.rule34_check()
        assert check.status == preflight.OK
        assert "configured" in check.detail
        assert check.action is None

    def test_missing_credentials_warn_with_setup_action(self, isolated):
        settings.save(
            {"download": {"rule34_api_key": None, "rule34_user_id": None}}
        )
        check = preflight.rule34_check()
        assert check.status == preflight.WARNING
        assert check.action == "rule34-credentials"
        assert "Account > Options > API Access Credentials" in check.detail
        assert "Settings > Download defaults" in check.detail

    def test_missing_credentials_do_not_block_training(self, isolated):
        settings.save(
            {"download": {"rule34_api_key": None, "rule34_user_id": None}}
        )
        view = preflight.view()
        check = next(c for c in view["checks"] if c["id"] == "rule34")
        assert check["status"] == preflight.WARNING
        assert view["train_ready"] is True
        assert view["train_blockers"] == []

    def test_missing_download_sidecar_needs_no_key(self, isolated):
        settings.save(
            {"download": {"rule34_api_key": None, "rule34_user_id": None}}
        )
        (isolated.bin_dir / "rust34-downloader.exe").unlink(missing_ok=True)
        (isolated.bin_dir / "rust34-downloader").unlink(missing_ok=True)
        check = preflight.rule34_check()
        assert check.status == preflight.OK
        assert "not included in this build" in check.detail


class TestGateAndView:
    def test_run_checks_order_and_ids(self, isolated):
        checks = preflight.run_checks()
        assert [c.id for c in checks] == [
            "gpu", "disk", "uv", "webview2", "env", "models", "datasets",
            "rule34",
        ]
        assert all(c.status == preflight.OK for c in checks)

    def test_gate_blocks_on_missing_models(self, isolated):
        (isolated.models / MODEL_FILES[1]).unlink()
        view = preflight.view()
        assert view["train_ready"] is False
        assert [b["id"] for b in view["train_blockers"]] == ["models"]

    def test_gate_ignores_warnings(self, isolated, monkeypatch):
        monkeypatch.setattr(preflight, "_run_nvidia_smi", lambda: None)
        monkeypatch.setattr(
            preflight, "_disk_usage", lambda path: SimpleNamespace(total=500 * GB, free=10 * GB)
        )
        view = preflight.view()
        assert view["train_ready"] is True
        assert view["train_blockers"] == []
        assert view["ready"] is True  # warnings do not make the app un-ready

    def test_gate_blocks_on_missing_env(self, isolated, monkeypatch):
        monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(isolated.root / "no-venv"))
        view = preflight.view()
        assert view["train_ready"] is False
        assert any(b["id"] == "env" for b in view["train_blockers"])

    def test_train_gate_blockers_skips_the_non_gate_probes(self, isolated, monkeypatch):
        """The gate runs only disk/env/models: a broken GPU probe (which
        the gate never asks about) must not slow down or block a start."""
        def boom():
            raise AssertionError("gpu probe must not run for the gate")

        monkeypatch.setattr(preflight, "_run_nvidia_smi", boom)
        assert preflight.train_gate_blockers() == []
        (isolated.models / MODEL_FILES[0]).unlink()
        assert [b.id for b in preflight.train_gate_blockers()] == ["models"]

    def test_view_shape(self, isolated):
        view = preflight.view()
        assert set(view) == {"checks", "ready", "train_ready", "train_blockers"}
        for check in view["checks"]:
            assert set(check) == {"id", "label", "status", "detail", "action", "action_label"}


def test_preflight_route(isolated):
    from fastapi.testclient import TestClient

    from app.backend import main

    client = TestClient(main.app)
    r = client.get("/api/preflight")
    assert r.status_code == 200, r.text
    body = r.json()
    assert [c["id"] for c in body["checks"]] == [
        "gpu", "disk", "uv", "webview2", "env", "models", "datasets",
        "rule34",
    ]
    assert body["train_ready"] is True
    assert body["ready"] is True


def test_nvidia_smi_runner_returns_none_on_spawn_failure(monkeypatch):
    """The probe must never raise: a machine without nvidia-smi on PATH
    (or a hung driver) is a warning, not a 500."""

    def boom(*args, **kwargs):
        raise OSError("no nvidia-smi here")

    monkeypatch.setattr(preflight.subprocess, "run", boom)
    assert preflight._run_nvidia_smi() is None


def test_nvidia_smi_runner_times_out(monkeypatch):
    def hang(*args, **kwargs):
        raise preflight.subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=10)

    monkeypatch.setattr(preflight.subprocess, "run", hang)
    assert preflight._run_nvidia_smi() is None
