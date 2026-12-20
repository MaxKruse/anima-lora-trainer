"""Base model manager: registry, hub metadata, resumable downloader, routes.

The downloader's HTTP layer is a module-level indirection (`http_open`),
so every test runs without network. The hub API has its own indirection
(`http_get_json`) plus a cache reset helper.
"""

import hashlib
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.backend import base_models, jobs as jm
from app.backend import model_download as md
from scripts.constants import MODEL_PATHS

CONTENT = b"anima-weights-payload"
CONTENT_SHA = hashlib.sha256(CONTENT).hexdigest()


def url_for(spec) -> str:
    return base_models.resolve_url(spec)


def meta_for(content=CONTENT):
    return {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setenv("ANIMA_MODELS_DIR", str(root))
    return root


@pytest.fixture
def http(monkeypatch):
    """Fake urlopen: serves canned bytes per URL and records requests."""
    served: dict[str, tuple[bytes, int]] = {}
    requests: list = []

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
        requests.append(request)
        data, status = served[request.full_url]
        return FakeResponse(data, status)

    monkeypatch.setattr(md, "http_open", open_request)
    return SimpleNamespace(served=served, requests=requests)


@pytest.fixture(autouse=True)
def clean_hub_cache():
    base_models.reset_hub_cache()
    yield
    base_models.reset_hub_cache()


# ── Registry ─────────────────────────────────────────────────────────────


class TestRegistry:
    def test_all_missing(self, models_dir):
        files = base_models.registry()
        assert [f["key"] for f in files] == ["diffusion_model", "text_encoder", "vae"]
        assert all(f["state"] == "missing" for f in files)
        assert all(f["size_bytes"] == 0 for f in files)

    def test_present_and_incomplete(self, models_dir):
        (models_dir / "vae").mkdir()
        (models_dir / "vae" / "qwen_image_vae.safetensors").write_bytes(b"x")
        (models_dir / "diffusion_model").mkdir()
        (models_dir / "diffusion_model" / "anima-base-v1.0.safetensors").write_bytes(b"")
        states = {f["key"]: f["state"] for f in base_models.registry()}
        assert states == {
            "diffusion_model": "incomplete",
            "text_encoder": "missing",
            "vae": "present",
        }

    def test_paths_follow_the_local_layout(self, models_dir):
        for entry in base_models.registry():
            assert entry["path"] == str(models_dir / Path(MODEL_PATHS[entry["key"]]).relative_to("models"))


# ── Hub metadata ─────────────────────────────────────────────────────────


class TestHubListing:
    def test_parses_size_and_lfs_oid(self, monkeypatch):
        def fake_json(url, timeout):
            directory = url.rstrip("/").rsplit("/", 1)[-1]
            return [
                {
                    "path": f"split_files/{directory}/qwen_image_vae.safetensors",
                    "size": 253806246,
                    "lfs": {"oid": "a70580f0", "size": 253806246},
                }
            ]

        monkeypatch.setattr(base_models, "http_get_json", fake_json)
        listing, error = base_models.hub_listing()
        assert error is None
        assert listing["vae"] == {"size": 253806246, "sha256": "a70580f0"}

    def test_offline_reports_an_error(self, monkeypatch):
        def boom(url, timeout):
            raise urllib.error.URLError("dns failure")

        monkeypatch.setattr(base_models, "http_get_json", boom)
        listing, error = base_models.hub_listing()
        assert listing == {}
        assert error is not None
        assert "network" in error.lower()

    def test_listing_is_cached(self, monkeypatch):
        calls = []

        def fake_json(url, timeout):
            calls.append(url)
            return []

        monkeypatch.setattr(base_models, "http_get_json", fake_json)
        base_models.hub_listing()
        base_models.hub_listing()
        assert len(calls) == len(base_models.MODELS)  # one pass, then cached


# ── Downloader ───────────────────────────────────────────────────────────


class TestDownloadFile:
    def test_fresh_download_verifies_and_renames(self, models_dir, http):
        spec = base_models.by_key("vae")
        http.served[url_for(spec)] = (CONTENT, 200)
        result = md.download_file(spec, models_dir, meta_for(), None, out=lambda s: None)
        assert result == "downloaded"
        assert (models_dir / "vae" / "qwen_image_vae.safetensors").read_bytes() == CONTENT
        assert not list(models_dir.rglob("*.part"))

    def test_existing_complete_file_is_skipped(self, models_dir, http):
        spec = base_models.by_key("vae")
        target = models_dir / "vae" / "qwen_image_vae.safetensors"
        target.parent.mkdir()
        target.write_bytes(CONTENT)
        result = md.download_file(spec, models_dir, meta_for(), None, out=lambda s: None)
        assert result == "skipped"
        assert http.requests == []  # no network round trip

    def test_resume_sends_range_and_appends(self, models_dir, http):
        spec = base_models.by_key("vae")
        part = models_dir / "vae" / "qwen_image_vae.safetensors.part"
        part.parent.mkdir()
        part.write_bytes(CONTENT[:4])
        # The server answers 206 with only the remaining bytes.
        http.served[url_for(spec)] = (CONTENT[4:], 206)
        md.download_file(spec, models_dir, meta_for(), None, out=lambda s: None)
        assert (models_dir / "vae" / "qwen_image_vae.safetensors").read_bytes() == CONTENT
        assert http.requests[0].get_header("Range") == "bytes=4-"

    def test_server_ignoring_range_restarts_from_zero(self, models_dir, http):
        spec = base_models.by_key("vae")
        part = models_dir / "vae" / "qwen_image_vae.safetensors.part"
        part.parent.mkdir()
        part.write_bytes(b"stale-prefix")
        http.served[url_for(spec)] = (CONTENT, 200)
        md.download_file(spec, models_dir, meta_for(), None, out=lambda s: None)
        assert (models_dir / "vae" / "qwen_image_vae.safetensors").read_bytes() == CONTENT

    def test_checksum_mismatch_raises_and_removes_partial(self, models_dir, http):
        spec = base_models.by_key("vae")
        # Same length as the expected payload: only the hash can catch it.
        http.served[url_for(spec)] = (b"X" * len(CONTENT), 200)
        wrong = {"size": len(CONTENT), "sha256": CONTENT_SHA}
        with pytest.raises(md.VerifyError):
            md.download_file(spec, models_dir, wrong, None, out=lambda s: None)
        assert not (models_dir / "vae" / "qwen_image_vae.safetensors").exists()
        assert not list(models_dir.rglob("*.part"))

    def test_size_mismatch_raises(self, models_dir, http):
        spec = base_models.by_key("vae")
        http.served[url_for(spec)] = (CONTENT, 200)
        wrong = {"size": len(CONTENT) + 10, "sha256": None}
        with pytest.raises(md.VerifyError):
            md.download_file(spec, models_dir, wrong, None, out=lambda s: None)

    def test_cancel_before_start_keeps_nothing(self, models_dir, http, tmp_path):
        spec = base_models.by_key("vae")
        cancel = tmp_path / "job.cancel"
        cancel.touch()
        http.served[url_for(spec)] = (CONTENT, 200)
        with pytest.raises(md.Cancelled):
            md.download_file(spec, models_dir, meta_for(), cancel, out=lambda s: None)
        assert http.requests == []
        assert not (models_dir / "vae" / "qwen_image_vae.safetensors").exists()
        assert not list(models_dir.rglob("*.part"))

    def test_cancel_mid_stream_removes_the_partial(self, models_dir, http, tmp_path):
        """Explicit cancel removes the partial; only errors keep it for resume."""
        spec = base_models.by_key("vae")
        cancel = tmp_path / "job.cancel"
        http.served[url_for(spec)] = (CONTENT, 200)

        class CancelAfterFirstRead:
            def __init__(self, data):
                self._data = data
                self.pos = 0
                self.status = 200

            def read(self, n=-1):
                cancel.touch()  # the job manager writes the cancel file
                chunk = self._data[self.pos : self.pos + n]
                self.pos += len(chunk)
                return chunk

            def close(self):
                pass

        monkey = pytest.MonkeyPatch()
        monkey.setattr(md, "http_open", lambda request: CancelAfterFirstRead(CONTENT))
        try:
            with pytest.raises(md.Cancelled):
                md.download_file(spec, models_dir, meta_for(), cancel, out=lambda s: None)
        finally:
            monkey.undo()
        part = models_dir / "vae" / "qwen_image_vae.safetensors.part"
        target = models_dir / "vae" / "qwen_image_vae.safetensors"
        assert not part.exists()
        assert not target.exists()

    def test_network_error_mid_stream_keeps_the_partial(
        self, models_dir, monkeypatch
    ):
        """A network failure is resumable: the .part file stays on disk."""
        spec = base_models.by_key("vae")

        class FailsAfterFirstRead:
            status = 200

            def __init__(self):
                self.calls = 0

            def read(self, n=-1):
                if self.calls == 0:
                    self.calls += 1
                    return CONTENT[:4]
                raise urllib.error.URLError("connection reset")

            def close(self):
                pass

        monkeypatch.setattr(md, "http_open", lambda request: FailsAfterFirstRead())
        with pytest.raises(urllib.error.URLError):
            md.download_file(spec, models_dir, meta_for(), None, out=lambda s: None)
        part = models_dir / "vae" / "qwen_image_vae.safetensors.part"
        assert part.read_bytes() == CONTENT[:4]
        assert not (models_dir / "vae" / "qwen_image_vae.safetensors").exists()

    def test_creates_missing_directories(self, models_dir, http):
        spec = base_models.by_key("text_encoder")
        http.served[url_for(spec)] = (CONTENT, 200)
        md.download_file(spec, models_dir, meta_for(), None, out=lambda s: None)
        assert (models_dir / "text_encoder" / "qwen_3_06b_base.safetensors").is_file()

class TestDownloadMain:
    def test_cancel_removes_the_partial_and_prints_a_clear_message(
        self, models_dir, http, monkeypatch, tmp_path, capsys
    ):
        from app.backend import config

        jobs = tmp_path / "jobs"
        jobs.mkdir()
        cancel_file = jobs / "models-cancel.cancel"
        monkeypatch.setattr(config, "JOBS_DIR", jobs)
        monkeypatch.setenv("ANIMA_STUDIO_JOB_ID", "models-cancel")
        spec = base_models.by_key("vae")
        http.served[url_for(spec)] = (CONTENT, 200)
        monkeypatch.setattr(
            base_models, "hub_listing", lambda force=False: ({"vae": meta_for()}, None)
        )

        class CancelAfterFirstRead:
            status = 200

            def __init__(self):
                self.pos = 0

            def read(self, n=-1):
                cancel_file.touch()
                chunk = CONTENT[self.pos : self.pos + n]
                self.pos += len(chunk)
                return chunk

            def close(self):
                pass

        monkeypatch.setattr(md, "http_open", lambda request: CancelAfterFirstRead())

        rc = md.main(["--keys", "vae"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "cancel requested" in out
        assert "partial download removed" in out
        assert not list(models_dir.rglob("*.part"))
        assert not (models_dir / "vae" / "qwen_image_vae.safetensors").exists()

    def test_cancel_keeps_completed_files_and_drops_only_the_current_partial(
        self, models_dir, http, monkeypatch, tmp_path, capsys
    ):
        from app.backend import config

        jobs = tmp_path / "jobs"
        jobs.mkdir()
        cancel_file = jobs / "models-cancel.cancel"
        monkeypatch.setattr(config, "JOBS_DIR", jobs)
        monkeypatch.setenv("ANIMA_STUDIO_JOB_ID", "models-cancel")
        vae = base_models.by_key("vae")
        text = base_models.by_key("text_encoder")
        http.served[url_for(vae)] = (CONTENT, 200)
        listing = {"vae": meta_for(), "text_encoder": meta_for()}
        monkeypatch.setattr(
            base_models, "hub_listing", lambda force=False: (listing, None)
        )

        class FakeResponse:
            def __init__(self, data, trigger_cancel=False):
                self._data = data
                self._trigger = trigger_cancel
                self.status = 200
                self.pos = 0

            def read(self, n=-1):
                if self._trigger:
                    cancel_file.touch()
                chunk = self._data[self.pos : self.pos + n]
                self.pos += len(chunk)
                return chunk

            def close(self):
                pass

        def open_request(request):
            trigger = request.full_url == base_models.resolve_url(text)
            return FakeResponse(CONTENT, trigger_cancel=trigger)

        monkeypatch.setattr(md, "http_open", open_request)

        rc = md.main(["--keys", "vae,text_encoder"])

        assert rc == 0
        assert "partial download removed" in capsys.readouterr().out
        assert (models_dir / "vae" / "qwen_image_vae.safetensors").read_bytes() == CONTENT
        assert not (models_dir / "text_encoder" / "qwen_3_06b_base.safetensors").exists()
        assert not list(models_dir.rglob("*.part"))

    def test_all_missing_downloads_everything(self, models_dir, http, monkeypatch, capsys):
        for spec in base_models.MODELS:
            http.served[url_for(spec)] = (CONTENT, 200)
        listing = {spec.key: meta_for() for spec in base_models.MODELS}
        monkeypatch.setattr(base_models, "hub_listing", lambda force=False: (listing, None))
        rc = md.main(["--all-missing"])
        assert rc == 0
        for spec in base_models.MODELS:
            assert (models_dir / Path(MODEL_PATHS[spec.key]).relative_to("models")).read_bytes() == CONTENT

    def test_unknown_key_is_a_usage_error(self, models_dir, capsys):
        assert md.main(["--keys", "bogus"]) == 2
        assert "bogus" in capsys.readouterr().err

    def test_network_error_is_classified(self, models_dir, monkeypatch, capsys):
        def boom(request):
            raise urllib.error.URLError("name or service not known")

        monkeypatch.setattr(md, "http_open", boom)
        monkeypatch.setattr(
            base_models, "hub_listing", lambda force=False: ({}, None)
        )
        rc = md.main(["--keys", "vae"])
        assert rc == 1
        assert "network" in capsys.readouterr().err.lower()

    def test_verify_failure_retries_once_then_fails(self, models_dir, http, monkeypatch, capsys):
        spec = base_models.by_key("vae")
        http.served[url_for(spec)] = (b"X" * len(CONTENT), 200)
        listing = {"vae": {"size": len(CONTENT), "sha256": CONTENT_SHA}}
        monkeypatch.setattr(base_models, "hub_listing", lambda force=False: (listing, None))
        rc = md.main(["--keys", "vae"])
        assert rc == 1
        assert "checksum" in capsys.readouterr().err.lower()

    def test_present_models_need_no_download(self, models_dir, http, monkeypatch, capsys):
        target = models_dir / "vae" / "qwen_image_vae.safetensors"
        target.parent.mkdir()
        target.write_bytes(CONTENT)
        monkeypatch.setattr(
            base_models, "hub_listing", lambda force=False: ({"vae": meta_for()}, None)
        )
        rc = md.main(["--keys", "vae"])
        assert rc == 0
        assert "skipped" in capsys.readouterr().out
        assert http.requests == []

class TestClassifyError:
    def test_http_404_mentions_the_repo(self):
        message = base_models.classify_error(
            urllib.error.HTTPError("u", 404, "Not Found", {}, None)
        )
        assert "circlestone-labs/Anima" in message

    def test_http_403_mentions_access(self):
        message = base_models.classify_error(
            urllib.error.HTTPError("u", 403, "Forbidden", {}, None)
        )
        assert "access" in message.lower()

    def test_url_error_mentions_network(self):
        assert "network" in base_models.classify_error(
            urllib.error.URLError("boom")
        ).lower()

    def test_disk_full(self, tmp_path):
        try:
            raise OSError(28, "No space left on device")
        except OSError as exc:
            assert "disk" in base_models.classify_error(exc).lower()

# ── Routes ───────────────────────────────────────────────────────────────


@pytest.fixture
def client(models_dir, monkeypatch):
    from fastapi.testclient import TestClient

    from app.backend import main

    return TestClient(main.app)


class TestModelsRoutes:
    def test_registry_route(self, client, models_dir):
        r = client.get("/api/models")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["models_dir"] == str(models_dir)
        assert [f["key"] for f in body["files"]] == ["diffusion_model", "text_encoder", "vae"]
        assert body["downloading"] is False

    def test_hub_route(self, client, monkeypatch):
        monkeypatch.setattr(
            base_models,
            "hub_listing",
            lambda force=False: ({"vae": {"size": 253806246, "sha256": "abc"}}, None),
        )
        body = client.get("/api/models/hub").json()
        assert body["reachable"] is True
        vae = next(f for f in body["files"] if f["key"] == "vae")
        assert vae["size"] == 253806246
        assert vae["sha256"] == "abc"

    def test_download_route_starts_job(self, client, models_dir, monkeypatch):
        started = {}

        def fake_start(keys):
            started["keys"] = keys
            return SimpleNamespace(id="models-test123")

        monkeypatch.setattr("app.backend.routers.models_api._start_download_job", fake_start)
        # Keep the disk preflight off the network: metadata known, space plenty.
        monkeypatch.setattr(
            base_models,
            "hub_listing",
            lambda force=False: ({"vae": {"size": 1024, "sha256": None}}, None),
        )
        monkeypatch.setattr(base_models, "free_bytes", lambda path: 100 * 1024**3)
        r = client.post("/api/models/download", json={"keys": ["vae"]})
        assert r.status_code == 200, r.text
        assert r.json() == {"job_id": "models-test123"}
        assert started["keys"] == ["vae"]

    def test_download_route_rejects_unknown_keys(self, client):
        r = client.post("/api/models/download", json={"keys": ["bogus"]})
        assert r.status_code == 400
        assert "bogus" in r.json()["detail"]

    def test_download_route_all_present_is_409(self, client, models_dir, monkeypatch):
        for spec in base_models.MODELS:
            target = models_dir / Path(MODEL_PATHS[spec.key]).relative_to("models")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
        monkeypatch.setattr(
            "app.backend.routers.models_api._start_download_job",
            lambda keys: pytest.fail("no job should start"),
        )
        r = client.post("/api/models/download", json={})
        assert r.status_code == 409

    def test_download_route_disk_preflight(self, client, models_dir, monkeypatch):
        listing = {spec.key: {"size": 10 * 1024**3, "sha256": None} for spec in base_models.MODELS}
        monkeypatch.setattr(base_models, "hub_listing", lambda force=False: (listing, None))
        monkeypatch.setattr(base_models, "free_bytes", lambda path: 1024**3)
        r = client.post("/api/models/download", json={"keys": ["vae"]})
        assert r.status_code == 400
        assert "disk" in r.json()["detail"].lower()

    def test_download_route_409_while_a_download_runs(self, client, models_dir, monkeypatch):
        from app.backend.job_runtime import Job

        job = Job(
            id="models-running",
            kind="models",
            label="download base models",
            dataset="",
            training_type="",
            lora_names=[],
            command=[],
            status="running",
        )
        jm._JOBS[job.id] = job
        try:
            r = client.post("/api/models/download", json={"keys": ["vae"]})
            assert r.status_code == 409
        finally:
            jm._JOBS.pop(job.id, None)

    def test_download_route_spawn_failure_is_a_500_and_job_fails(
        self, client, models_dir, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(jm, "JOBS_DIR", tmp_path / "jobs")
        monkeypatch.setattr(
            base_models,
            "hub_listing",
            lambda force=False: ({"vae": {"size": 1024, "sha256": None}}, None),
        )
        monkeypatch.setattr(base_models, "free_bytes", lambda path: 100 * 1024**3)

        def fail_popen(*args, **kwargs):
            raise OSError("no such executable")

        monkeypatch.setattr(jm.subprocess, "Popen", fail_popen)
        before = {job.id for job in jm.list_jobs()}

        r = client.post("/api/models/download", json={"keys": ["vae"]})

        assert r.status_code == 500, r.text
        assert "failed to start job: no such executable" in r.json()["detail"]
        added = [
            job
            for job in jm.list_jobs()
            if job.id not in before and job.kind == "models"
        ]
        assert len(added) == 1
        assert added[0].status == "failed"
        assert added[0].finished_at is not None
        for job in added:
            jm._JOBS.pop(job.id, None)

    def test_cancel_route_writes_the_models_cancel_file(
        self, client, tmp_path, monkeypatch
    ):
        from app.backend import config as backend_config
        from app.backend.job_runtime import Job

        jobs_dir = tmp_path / "jobs"
        jobs_dir.mkdir()
        monkeypatch.setattr(backend_config, "JOBS_DIR", jobs_dir)
        monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
        job = Job(
            id="models-route-cancel",
            kind="models",
            label="download base models",
            dataset="",
            training_type="",
            lora_names=[],
            command=[],
            status="running",
        )
        jm._JOBS[job.id] = job
        try:
            r = client.post(f"/api/jobs/{job.id}/cancel")

            assert r.status_code == 200, r.text
            assert r.json() == {"cancelled": True}
            assert (jobs_dir / f"{job.id}.cancel").exists()
        finally:
            jm._JOBS.pop(job.id, None)


class TestCancelContract:
    def test_models_job_cancel_writes_the_job_cancel_file(self, tmp_path, monkeypatch):
        """cancel_job touches jobs/<job-id>.cancel for models jobs - the
        downloader polls exactly that file (ADR 0002)."""
        from app.backend import config as backend_config
        from app.backend.job_runtime import Job

        jobs_dir = tmp_path / "jobs"
        jobs_dir.mkdir()
        monkeypatch.setattr(backend_config, "JOBS_DIR", jobs_dir)
        monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
        job = Job(
            id="models-abc123",
            kind="models",
            label="download base models",
            dataset="",
            training_type="",
            lora_names=[],
            command=[],
            status="running",
        )
        jm._JOBS[job.id] = job
        try:
            assert jm.cancel_job(job.id) is True
            assert (jobs_dir / "models-abc123.cancel").exists()
        finally:
            jm._JOBS.pop(job.id, None)
