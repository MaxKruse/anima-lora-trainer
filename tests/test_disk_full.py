"""Disk-full hardening (0.15): classification, downloader partials, job tails."""

import hashlib
from types import SimpleNamespace

import pytest
from conftest import STUB_TRAIN, TERMINAL, wait_for

from app.backend import base_models, jobs as jm
from app.backend import model_download as md

CONTENT = b"anima-weights-payload"


def _meta():
    return {"size": len(CONTENT), "sha256": hashlib.sha256(CONTENT).hexdigest()}


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setenv("ANIMA_MODELS_DIR", str(root))
    return root


@pytest.fixture
def http(monkeypatch):
    served: dict[str, tuple[bytes, int]] = {}

    class FakeResponse:
        def __init__(self, data: bytes, status: int):
            self._data = data
            self.status = status
            self.pos = 0

        def read(self, n=-1):
            chunk = self._data[self.pos : self.pos + n] if n != -1 else self._data[self.pos :]
            self.pos += len(chunk)
            return chunk

        def close(self):
            pass

    def open_request(request):
        data, status = served[request.full_url]
        return FakeResponse(data, status)

    monkeypatch.setattr(md, "http_open", open_request)
    return SimpleNamespace(served=served)


@pytest.fixture
def enospc_on_write(monkeypatch):
    """Make the downloader's part-file write fail like a full disk after 4 bytes."""
    real_open = open

    class FailingHandle:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

        def write(self, data):
            self._handle.write(data[:4])
            self._handle.flush()
            raise OSError(28, "No space left on device")

        def __getattr__(self, name):
            return getattr(self._handle, name)

    def failing_open(path, mode="r", *args, **kwargs):
        return FailingHandle(real_open(path, mode, *args, **kwargs))

    monkeypatch.setattr(md, "open", failing_open, raising=False)


class TestClassifyDiskFull:
    def test_message_mentions_freeing_space_and_resume(self):
        try:
            raise OSError(28, "No space left on device")
        except OSError as exc:
            message = base_models.classify_error(exc)
        assert "disk full" in message.lower()
        assert "free space" in message.lower()
        assert "partial" in message.lower()
        assert "resume" in message.lower()

    def test_winerror_112(self):
        exc = OSError("cannot write file")
        exc.winerror = 112
        assert "disk full" in base_models.classify_error(exc).lower()

    @pytest.mark.parametrize(
        "message",
        [
            "There is not enough space on the disk",
            "Disk quota exceeded",
            "ERROR_DISK_FULL",
            "write failed: disk full",
        ],
    )
    def test_text_shapes(self, message):
        assert "disk full" in base_models.classify_error(OSError(message)).lower()


class TestDownloadEnospc:
    def test_mid_write_keeps_partial_and_no_target(
        self, models_dir, http, enospc_on_write
    ):
        spec = base_models.by_key("vae")
        http.served[base_models.resolve_url(spec)] = (CONTENT, 200)
        with pytest.raises(OSError) as excinfo:
            md.download_file(spec, models_dir, _meta(), None, out=lambda s: None)
        assert excinfo.value.errno == 28
        target = models_dir / "vae" / "qwen_image_vae.safetensors"
        part = target.with_name(target.name + ".part")
        assert not target.exists()
        assert part.read_bytes() == CONTENT[:4]

    def test_keeps_existing_mismatched_target(
        self, models_dir, http, enospc_on_write
    ):
        spec = base_models.by_key("vae")
        target = models_dir / "vae" / "qwen_image_vae.safetensors"
        target.parent.mkdir()
        target.write_bytes(b"old-target")
        http.served[base_models.resolve_url(spec)] = (CONTENT, 200)
        with pytest.raises(OSError):
            md.download_file(spec, models_dir, _meta(), None, out=lambda s: None)
        assert target.read_bytes() == b"old-target"
        part = target.with_name(target.name + ".part")
        assert part.read_bytes() == CONTENT[:4]

    def test_main_prints_disk_full_and_keeps_partial(
        self, models_dir, http, monkeypatch, capsys, enospc_on_write
    ):
        spec = base_models.by_key("vae")
        http.served[base_models.resolve_url(spec)] = (CONTENT, 200)
        listing = {"vae": _meta()}
        monkeypatch.setattr(base_models, "hub_listing", lambda force=False: (listing, None))

        rc = md.main(["--keys", "vae"])

        assert rc == 1
        err = capsys.readouterr().err.lower()
        assert "disk full" in err
        assert "free space" in err
        assert "partial" in err and "resume" in err
        target = models_dir / "vae" / "qwen_image_vae.safetensors"
        part = target.with_name(target.name + ".part")
        assert not target.exists()
        assert part.read_bytes() == CONTENT[:4]


@pytest.fixture()
def job_env(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "train.py").write_text(STUB_TRAIN, encoding="utf-8")
    datasets = tmp_path / "datasets"
    stub_ds = datasets / "stub"
    (stub_ds / "img").mkdir(parents=True)
    (stub_ds / "out").mkdir()
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    monkeypatch.setattr(jm, "PROJECT_ROOT", root)
    monkeypatch.setattr(jm, "DATASETS_DIR", datasets)
    monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(jm, "_JOBS", {})
    return {"stub_ds": stub_ds, "jobs_dir": jobs_dir}


def test_training_disk_full_surfaces_error_tail(job_env, monkeypatch):
    monkeypatch.setenv("STUB_DISK_FULL", "1")
    job = jm.start_training(
        "stub", "character", "Stub-Anima",
        ["--type", "character", "--dataset", str(job_env["stub_ds"]),
         "--name", "Stub-Anima"],
    )

    assert wait_for(lambda: job.status in TERMINAL, 15)
    assert job.status == "failed"
    assert job.exit_code == 1
    assert job.error and "There is not enough space on the disk" in job.error
