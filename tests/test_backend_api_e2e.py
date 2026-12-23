"""End-to-end: the real FastAPI app over HTTP, with a stubbed train.py.

Drives the lifecycle the Jobs page and the desktop shell depend on:
POST /api/train -> running -> completed, the one-GPU 409 gate, the SSE
stream ending with `done`, the job going quiet after completion, and the
disk scan never claiming an interrupted run is still running (the desktop
shell minimizes instead of closing while any job reports running).

The app object is built at import time, so the tmp-repo fixture is
module-scoped; each test uses its own dataset name.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import STUB_TRAIN, TERMINAL, wait_for
from fastapi.testclient import TestClient

from scripts.dataset_fingerprint import dataset_fingerprint


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """Real backend pointed at a throwaway repo, restored after the module."""
    root = tmp_path_factory.mktemp("studio-repo")
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "train.py").write_text(STUB_TRAIN, encoding="utf-8")
    datasets = root / "datasets"
    datasets.mkdir()
    jobs_dir = root / "jobs"
    jobs_dir.mkdir()

    import app.backend.jobs as jm
    from app.backend import config
    from app.backend import datasets as ds
    from app.backend import preflight

    originals = {
        "jm": {n: getattr(jm, n) for n in ("PROJECT_ROOT", "DATASETS_DIR", "JOBS_DIR", "_JOBS")},
        # scan_dataset/list_images root at the datasets module's own binding.
        "ds": {"DATASETS_DIR": ds.DATASETS_DIR},
        # routers resolve config.DATASETS_DIR/PROJECT_ROOT per request.
        "config": {
            "DATASETS_DIR": config.DATASETS_DIR,
            "PROJECT_ROOT": config.PROJECT_ROOT,
        },
    }
    jm.PROJECT_ROOT = root
    jm.DATASETS_DIR = datasets
    jm.JOBS_DIR = jobs_dir
    jm._JOBS = {}
    ds.DATASETS_DIR = datasets
    config.DATASETS_DIR = datasets
    config.PROJECT_ROOT = root
    # The training readiness gate (models + env + disk) passes by default
    # so the lifecycle tests exercise the job path, not the gate: stub
    # base models, a venv python, and a neutral disk probe.
    models = root / "models"
    for rel in (
        "models/diffusion_model/anima-base-v1.0.safetensors",
        "models/text_encoder/qwen_3_06b_base.safetensors",
        "models/vae/qwen_image_vae.safetensors",
    ):
        target = root / rel  # rel already carries the models/ prefix
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub-model")
    venv_scripts = root / ".venv" / "Scripts"
    venv_scripts.mkdir(parents=True, exist_ok=True)
    (venv_scripts / "python.exe").write_bytes(b"")
    originals["preflight_disk_usage"] = preflight._disk_usage
    preflight._disk_usage = lambda path: SimpleNamespace(
        total=500 * 1024**3, free=100 * 1024**3
    )
    old_models_env = os.environ.get("ANIMA_MODELS_DIR")
    os.environ["ANIMA_MODELS_DIR"] = str(models)
    old_config_env = os.environ.get("ANIMA_CONFIG")
    os.environ["ANIMA_CONFIG"] = str(root / "config.json")
    # First import of main runs scan_disk_jobs() - against the tmp tree.
    from app.backend import main

    try:
        with TestClient(main.app) as client:
            yield SimpleNamespace(
                client=client, root=root, datasets=datasets, jobs_dir=jobs_dir,
                jm=jm, main=main,
            )
    finally:
        for name, value in originals["jm"].items():
            setattr(jm, name, value)
        for name, value in originals["ds"].items():
            setattr(ds, name, value)
        for name, value in originals["config"].items():
            setattr(config, name, value)
        preflight._disk_usage = originals["preflight_disk_usage"]
        if old_models_env is None:
            os.environ.pop("ANIMA_MODELS_DIR", None)
        else:
            os.environ["ANIMA_MODELS_DIR"] = old_models_env
        if old_config_env is None:
            os.environ.pop("ANIMA_CONFIG", None)
        else:
            os.environ["ANIMA_CONFIG"] = old_config_env


def make_dataset(studio, name: str) -> Path:
    """A dataset that passes the /api/train validation gate."""
    ds = studio.datasets / name
    (ds / "img").mkdir(parents=True)
    (ds / "out").mkdir()
    marker = {
        "dataset": (ds / "img").resolve().as_posix(),
        "validated_at": "e2e-test",
        "fingerprint": dataset_fingerprint(ds / "img"),
    }
    (ds / "out" / ".validation.json").write_text(json.dumps(marker), encoding="utf-8")
    return ds


def train(studio, dataset: str) -> str:
    r = studio.client.post(
        "/api/train",
        json={"dataset": dataset, "type": "character", "name": f"{dataset}-Anima"},
    )
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


def get_job(studio, job_id: str) -> dict | None:
    """Job snapshot from the /api/jobs list: the single-job route is gone,
    and the list entries carry event_count for SSE resume. Log lines are
    not part of list snapshots; the SSE stream replays them."""
    r = studio.client.get("/api/jobs")
    assert r.status_code == 200, r.text
    return next((j for j in r.json() if j["id"] == job_id), None)


def wait_terminal(studio, job_id: str, timeout: float = 20.0) -> dict:
    assert wait_for(
        lambda: (get_job(studio, job_id) or {}).get("status") in TERMINAL, timeout
    ), f"job {job_id} never reached a terminal state"
    return get_job(studio, job_id)


def test_train_lifecycle(studio, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2ea")
    job_id = train(studio, "e2ea")

    view = wait_terminal(studio, job_id)
    assert view["status"] == "completed", view.get("error")
    assert view["exit_code"] == 0
    assert view["finished_at"] is not None
    assert "log_tail" not in view
    completed_runs = [r for r in view["runs"] if r["status"] == "completed"]
    assert completed_runs and completed_runs[0]["total"] == 20
    job = studio.jm.get_job(job_id)
    assert any("stub: training started" in line for line in job.tail_lines())

    listed = studio.client.get("/api/jobs").json()
    assert any(j["id"] == job_id for j in listed)


def test_one_gpu_gate(studio, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "3")
    make_dataset(studio, "e2eb")
    make_dataset(studio, "e2ec")
    job_id = train(studio, "e2eb")
    assert wait_for(
        lambda: (get_job(studio, job_id) or {}).get("status") == "running", 10
    )

    r = studio.client.post(
        "/api/train", json={"dataset": "e2ec", "type": "character"}
    )
    assert r.status_code == 409, r.text  # one GPU: a train job is in flight

    wait_terminal(studio, job_id)
    second = train(studio, "e2ec")  # gate opens once the first job finished
    wait_terminal(studio, second)


def test_single_job_route_gone(studio, monkeypatch):
    """The single-job GET /api/jobs/<id> is deleted: clients seed from the
    /api/jobs list and follow the SSE stream. A job that exists must still
    404 there - the route is gone, not the job."""
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2e-noroute")
    job_id = train(studio, "e2e-noroute")
    assert get_job(studio, job_id) is not None  # listed...
    assert studio.client.get(f"/api/jobs/{job_id}").status_code == 404  # not here
    assert get_job(studio, job_id) is not None  # ...still listed
    wait_terminal(studio, job_id)  # leave no live job for the next test


def test_job_list_carries_event_count(studio, monkeypatch):
    """The list entries expose the SSE sequence number, and the stream's
    ?after= resumes from it: a finished job reconnected past its last event
    gets straight to the terminal done event, nothing replayed."""
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2e-evcount")
    job_id = train(studio, "e2e-evcount")
    wait_terminal(studio, job_id)
    listed = {j["id"]: j for j in studio.client.get("/api/jobs").json()}
    count = listed[job_id]["event_count"]
    assert isinstance(count, int) and count > 0

    with studio.client.stream(
        "GET", f"/api/jobs/{job_id}/stream", params={"after": count}
    ) as r:
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]
    events = [json.loads(ln[len("data: "):]) for ln in lines]
    assert len(events) == 1 and events[0]["type"] == "done"
    assert events[0]["status"] == "completed"


def test_sse_stream_ends_with_done(studio, monkeypatch):
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2ed")
    job_id = train(studio, "e2ed")

    events = []
    saw_event_id = False
    with studio.client.stream("GET", f"/api/jobs/{job_id}/stream") as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("id: "):
                saw_event_id = True
                continue
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[len("data: "):])
            events.append(ev)
            if ev["type"] == "done":
                break
    assert events, "stream produced no events"
    assert events[-1]["type"] == "done"
    assert events[-1]["status"] == "completed"
    assert any(e["type"] == "log" for e in events)
    assert saw_event_id


def test_sse_last_event_id_resumes_without_replay(studio, monkeypatch):
    """Browser EventSource reconnects with the Last-Event-ID header. The
    server must resume after it instead of resending events from a stale
    ?after= cursor, which duplicated log lines on every reconnect."""
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2e-lastid")
    job_id = train(studio, "e2e-lastid")
    wait_terminal(studio, job_id)
    listed = {j["id"]: j for j in studio.client.get("/api/jobs").json()}
    count = listed[job_id]["event_count"]

    with studio.client.stream(
        "GET",
        f"/api/jobs/{job_id}/stream",
        headers={"Last-Event-ID": str(count)},
    ) as r:
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]
    events = [json.loads(ln[len("data: "):]) for ln in lines]

    assert [e["type"] for e in events] == ["done"]
    assert events[0]["status"] == "completed"


def test_job_goes_quiet_after_completion(studio, monkeypatch):
    """Regression: completed jobs used to keep a poller thread emitting
    status snapshots at 1 Hz for the rest of the backend's life."""
    monkeypatch.setenv("STUB_SLEEP", "0")
    make_dataset(studio, "e2ee")
    job_id = train(studio, "e2ee")
    wait_terminal(studio, job_id)

    job = studio.jm.get_job(job_id)
    seq = job.event_count()
    assert not wait_for(lambda: job.event_count() > seq, timeout=0.5)
    time.sleep(2.5)  # >2 poll ticks
    assert job.event_count() == seq
    assert not any(
        t.name == f"job-{job_id}-poll" and t.is_alive()
        for t in threading.enumerate()
    )


def test_interrupted_run_does_not_block_close(studio):
    """Regression: a manifest left at "running" (app killed mid-training)
    used to re-surface as a running job, which makes the desktop shell
    minimize instead of closing - forever."""
    ds = make_dataset(studio, "e2ef")
    work = ds / "out" / ".work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "job_manifest.json").write_text(json.dumps({
        "jobId": "E2ef-Anima", "status": "running",
        "params": {"training_type": "character"},
        "phase": 1, "phase_count": 2,
        "current_step": 300, "total_steps": 1000, "avg_loss": None,
    }), encoding="utf-8")

    studio.jm.scan_disk_jobs()
    jobs = studio.client.get("/api/jobs").json()
    disk = [j for j in jobs if j["disk_job"]]
    assert len(disk) == 1
    assert disk[0]["status"] == "failed"
    assert "interrupted" in disk[0]["error"]
    # The desktop shell's close gate reads exactly this: no job may report
    # starting/running, or the window can never be closed.
    assert not any(j["status"] in ("starting", "running") for j in jobs)


# ===========================================================================
# Dataset name guard (path traversal)
# ===========================================================================

class TestDatasetNameGuard:
    """/api/datasets/<name> must not let a crafted name escape the datasets
    root. Percent-encoded dots/colons arrive decoded as '.'/'..'/'C:' and
    the guard 400s them (a literal '/' never matches the route at all)."""

    def test_dot_names_rejected_on_every_endpoint(self, studio):
        for url in ("/api/datasets/%2E", "/api/datasets/%2E%2E"):
            assert studio.client.get(url).status_code == 400, url
            assert studio.client.get(f"{url}/images").status_code == 400, url
            assert studio.client.get(
                f"{url}/file", params={"p": "x"}
            ).status_code == 400, url
            assert studio.client.get(
                f"{url}/caption", params={"p": "x"}
            ).status_code == 400, url
            assert studio.client.post(f"{url}/validate", json={}).status_code == 400, url
            assert studio.client.post(f"{url}/open").status_code == 400, url

    def test_separator_and_drive_names_rejected(self, studio):
        for url in ("/api/datasets/a%5Cb", "/api/datasets/C%3A", "/api/datasets/c%3Ax"):
            assert studio.client.get(url).status_code == 400, url

    def test_defaults_query_uses_the_same_name_guard(self, studio):
        r = studio.client.get("/api/defaults", params={"dataset": "../outside"})

        assert r.status_code == 400, r.text
        assert r.json()["detail"] == "invalid dataset name"

    def test_train_body_uses_the_same_name_guard(self, studio):
        r = studio.client.post(
            "/api/train",
            json={"dataset": "../missing", "type": "character"},
        )

        assert r.status_code == 400, r.text
        assert r.json()["detail"] == "invalid dataset name"

    def test_prep_body_uses_the_same_name_guard(self, studio):
        r = studio.client.post(
            "/api/prep",
            json={"dataset": "../missing", "stages": []},
        )

        assert r.status_code == 400, r.text
        assert r.json()["detail"] == "invalid dataset name"


def test_caption_save_and_delete(studio):
    dataset = studio.datasets / "captioned"
    img = dataset / "img"
    img.mkdir(parents=True)
    image = img / "one.jpg"
    image.write_bytes(b"image")

    response = studio.client.post(
        "/api/datasets/captioned/caption",
        params={"p": "img/one.jpg"},
        json={"caption": "1girl, solo"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["caption"] == "1girl, solo"
    assert (img / "one.txt").read_text() == "1girl, solo"

    response = studio.client.post(
        "/api/datasets/captioned/caption",
        params={"p": "img/one.jpg"},
        json={"caption": ""},
    )
    assert response.status_code == 200, response.text
    assert response.json()["caption"] is None
    assert not (img / "one.txt").exists()


def test_dataset_file_route_serves_images_and_rejects_bad_paths(studio):
    dataset = studio.datasets / "file-ds"
    img = dataset / "img"
    img.mkdir(parents=True)
    (img / "one.jpg").write_bytes(b"image-bytes")

    ok = studio.client.get(
        "/api/datasets/file-ds/file", params={"p": "img/one.jpg"}
    )
    assert ok.status_code == 200, ok.text
    assert ok.content == b"image-bytes"
    assert ok.headers["cache-control"] == "no-cache"

    traversal = studio.client.get(
        "/api/datasets/file-ds/file", params={"p": "../outside"}
    )
    assert traversal.status_code == 400
    missing = studio.client.get(
        "/api/datasets/file-ds/file", params={"p": "img/missing.jpg"}
    )
    assert missing.status_code == 400


def test_dataset_open_route_opens_the_folder_without_a_file_manager(
    studio, monkeypatch
):
    from app.backend.routers import datasets_api

    dataset = studio.datasets / "open-ds"
    (dataset / "img").mkdir(parents=True)
    opened: list[Path] = []
    monkeypatch.setattr(datasets_api, "open_path", opened.append)

    root = studio.client.post("/api/datasets/open-ds/open")
    assert root.status_code == 200, root.text
    assert root.json() == {"opened": "open-ds"}
    sub = studio.client.post(
        "/api/datasets/open-ds/open", params={"p": "img"}
    )
    assert sub.status_code == 200, sub.text
    assert sub.json() == {"opened": str(Path("open-ds") / "img")}
    assert [path.resolve() for path in opened] == [
        dataset.resolve(),
        (dataset / "img").resolve(),
    ]

    outside = studio.client.post(
        "/api/datasets/open-ds/open", params={"p": "../other"}
    )
    assert outside.status_code == 400
    missing = studio.client.post(
        "/api/datasets/open-ds/open", params={"p": "nope"}
    )
    assert missing.status_code == 404
    assert studio.client.post("/api/datasets/unknown/open").status_code == 404
    assert len(opened) == 2


def test_job_cancel_route_cancels_running_and_conflicts_otherwise(
    studio, monkeypatch
):
    monkeypatch.setattr(studio.jm, "_GRACE_AFTER_CANCEL", 0)
    job = studio.jm.start_sidecar(
        "prep",
        "cancel probe",
        [sys.executable, "-c", "import time; time.sleep(10)"],
    )
    assert wait_for(lambda: job.status == "running", 10), job.status

    cancelled = studio.client.post(f"/api/jobs/{job.id}/cancel")
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json() == {"cancelled": True}
    assert wait_for(lambda: job.status in TERMINAL, 15), job.status
    assert job.status == "cancelled"

    again = studio.client.post(f"/api/jobs/{job.id}/cancel")
    assert again.status_code == 409, again.text
    assert studio.client.post("/api/jobs/unknown-job/cancel").status_code == 409


def test_validate_rejects_nonpositive_batch_size(studio):
    r = studio.client.post(
        "/api/datasets/validate-guard/validate",
        json={"batch_size": 0},
    )

    assert r.status_code == 422, r.text


def test_validate_forwards_batch_size(studio):
    ds = make_dataset(studio, "e2e-validate-bs")
    (ds / "img" / "one.jpg").write_bytes(b"image")
    (ds / "img" / "one.txt").write_text("1girl", encoding="utf-8")

    r = studio.client.post(
        "/api/datasets/e2e-validate-bs/validate",
        json={"training_type": "character", "batch_size": 8},
    )

    assert r.status_code == 200, r.text
    assert r.json()["validation"]["params"]["batch_size"] == 8


def test_validate_marker_uses_settings_default_steps(studio, tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
    ds = make_dataset(studio, "e2e-validate-steps")
    (ds / "img" / "one.jpg").write_bytes(b"image")
    (ds / "img" / "one.txt").write_text("1girl", encoding="utf-8")
    saved = studio.client.put(
        "/api/settings", json={"training": {"default_steps_character": 1200}}
    )
    assert saved.status_code == 200, saved.text

    r = studio.client.post(
        "/api/datasets/e2e-validate-steps/validate",
        json={"training_type": "character", "batch_size": 2},
    )

    assert r.status_code == 200, r.text
    marker = json.loads(
        (ds / "out" / ".validation.json").read_text(encoding="utf-8")
    )
    assert marker["params"]["max_steps"] == 2000


def test_non_eager_prep_preflight_failure_is_visible(studio):
    from app.backend.routers import prep as prep_routes
    from app.backend.schemas import PrepRequest

    dataset = studio.datasets / "broken-prep"
    dataset.mkdir()
    request = PrepRequest(dataset="broken-prep", stages=["cluster"])

    job = prep_routes._start_prep_chain(request, dataset, eager=False)

    assert job is not None
    assert job.status == "failed"
    assert "extract stage first" in job.error
    assert job.view()["chain"]["stages"] == ["cluster"]


def test_dataset_status_exposes_scratch_index(studio):
    """The UI gates the cluster prep stage on .scratch/index.csv - the same
    file the backend preflight requires - so the status payload must expose
    it instead of the client guessing."""
    ds = make_dataset(studio, "e2e-scratch")
    status = studio.client.get("/api/datasets/e2e-scratch").json()
    assert status["scratch_index"] is False
    (ds / ".scratch").mkdir()
    (ds / ".scratch" / "index.csv").write_text("header", encoding="utf-8")
    status = studio.client.get("/api/datasets/e2e-scratch").json()
    assert status["scratch_index"] is True


# ===========================================================================
# /api/defaults: fixed Automagic3 single-run plans
# ===========================================================================

class TestDefaults:
    def test_character_default_is_one_automagic3_run(self, studio):
        r = studio.client.get("/api/defaults", params={"type": "character"})
        assert r.status_code == 200
        body = r.json()
        assert body["optimizer"] == "Automagic3"
        assert body["max_steps"] == 1000
        assert len(body["phases"]) == 1
        assert body["phases"][0]["steps"] == 1000

    def test_style_and_concept_defaults(self, studio):
        style = studio.client.get("/api/defaults", params={"type": "style"}).json()
        concept = studio.client.get("/api/defaults", params={"type": "concept"}).json()
        assert style["max_steps"] == 1600
        assert style["network_dim"] == 16
        assert concept["max_steps"] == 1000
        assert concept["network_dim"] == 4
        assert concept["learning_rate"] == 0.0002
        assert len(concept["phases"]) == 1

    def test_settings_default_steps_override_type_budgets(
        self, studio, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
        r = studio.client.put(
            "/api/settings", json={"training": {"default_steps_style": 2000}}
        )
        assert r.status_code == 200, r.text
        style = studio.client.get("/api/defaults", params={"type": "style"}).json()
        assert style["max_steps"] == 2000
        scaled = studio.client.get(
            "/api/defaults", params={"type": "style", "batch_size": 2}
        ).json()
        assert scaled["max_steps"] == 2000
        character = studio.client.get(
            "/api/defaults", params={"type": "character"}
        ).json()
        assert character["max_steps"] == 1000

    def test_defaults_honour_custom_steps_and_lr(self, studio):
        r = studio.client.get(
            "/api/defaults",
            params={"type": "character", "batch_size": 4, "max_steps": 400,
                    "learning_rate": 0.0001},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["max_steps"] == 400
        assert body["learning_rate"] == 0.0001
        assert len(body["phases"]) == 1
        assert body["phases"][0]["steps"] == 400
        assert body["phases"][0]["learning_rate"] == 0.0001
        assert body["phases"][0]["scheduler"] == "constant"

    @pytest.mark.parametrize(
        "params",
        [
            {"batch_size": 0},
            {"batch_size": -1},
            {"max_steps": 0},
            {"max_steps": -10},
            {"learning_rate": 0},
            {"learning_rate": -0.0001},
        ],
    )
    def test_defaults_reject_nonpositive_numbers(self, studio, params):
        r = studio.client.get("/api/defaults", params={"type": "character", **params})

        assert r.status_code == 400, r.text

    @pytest.mark.parametrize("learning_rate", [0.000001, 0.0011])
    def test_defaults_reject_out_of_range_learning_rate(self, studio, learning_rate):
        r = studio.client.get(
            "/api/defaults",
            params={"type": "character", "learning_rate": learning_rate},
        )

        assert r.status_code == 400, r.text


# ===========================================================================
# Stage plans (sequential continuation stages)
# ===========================================================================

class TestTrainStagePlan:
    """POST /api/train with sequential per-stage step/LR overrides."""

    def test_stages_carry_stage_plan_arg(self, studio):
        make_dataset(studio, "e2e-plan")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan",
                "type": "character",
                "stages": [
                    {"max_steps": 400, "learning_rate": 0.0002},
                    {"max_steps": 800},
                ],
            },
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        assert "--stage-plan" in cmd
        plan = json.loads(cmd[cmd.index("--stage-plan") + 1])
        assert plan["stages"] == [
            {"max_steps": 400, "learning_rate": 0.0002},
            {"max_steps": 800},
        ]
        assert "--run-plan" not in cmd
        assert "--optimizer" not in cmd
        assert "--scheduler" not in cmd
        assert "--max-steps" not in cmd
        wait_terminal(studio, job_id)

    def test_plan_conflicts_with_flat_fields(self, studio):
        make_dataset(studio, "e2e-plan-conf")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan-conf",
                "type": "character",
                "max_steps": 800,
                "stages": [{}],
            },
        )
        assert r.status_code == 400

    def test_stages_carry_optimizer_and_scheduler_fields(self, studio):
        make_dataset(studio, "e2e-plan-opt")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan-opt",
                "type": "character",
                "stages": [
                    {
                        "max_steps": 400,
                        "optimizer": "adamw",
                        "scheduler": "cosine",
                        "lr_warmup_steps": 0.1,
                        "lr_decay_steps": 200,
                        "lr_scheduler_num_cycles": 2,
                        "lr_scheduler_power": 1.5,
                        "lr_scheduler_timescale": 50,
                        "lr_scheduler_min_lr_ratio": 0.05,
                    },
                    {"max_steps": 600, "optimizer": "automagic3"},
                ],
            },
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        plan = json.loads(cmd[cmd.index("--stage-plan") + 1])
        assert plan["stages"][0] == {
            "max_steps": 400,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "lr_warmup_steps": 0.1,
            "lr_decay_steps": 200,
            "lr_scheduler_num_cycles": 2,
            "lr_scheduler_power": 1.5,
            "lr_scheduler_timescale": 50,
            "lr_scheduler_min_lr_ratio": 0.05,
        }
        assert plan["stages"][1] == {
            "max_steps": 600,
            "optimizer": "automagic3",
        }
        wait_terminal(studio, job_id)

    def test_unknown_stage_optimizer_or_scheduler_rejected(self, studio):
        make_dataset(studio, "e2e-plan-badopt")
        for stage in (
            {"optimizer": "prodigy"},
            {"optimizer": "autolithium"},
            {"scheduler": "reduce_lr_on_plateau"},
            {"scheduler": "constant", "lr_warmup_steps": 10},
            {"lr_scheduler_min_lr_ratio": 1.5},
        ):
            r = studio.client.post(
                "/api/train",
                json={
                    "dataset": "e2e-plan-badopt",
                    "type": "character",
                    "stages": [stage],
                },
            )
            assert r.status_code == 422, (stage, r.text)

    def test_concept_stages_use_the_compact_default(self, studio):
        make_dataset(studio, "e2e-plan-cs")
        r = studio.client.post(
            "/api/train",
            json={"dataset": "e2e-plan-cs", "type": "concept", "stages": [{}]},
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        plan = json.loads(cmd[cmd.index("--stage-plan") + 1])
        assert plan["stages"] == [{"max_steps": 1000}]
        wait_terminal(studio, job_id)

    def test_train_uses_settings_default_steps(self, studio, tmp_path, monkeypatch):
        monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
        make_dataset(studio, "e2e-settings-steps")
        studio.client.put(
            "/api/settings", json={"training": {"default_steps_character": 1234}}
        )
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-settings-steps",
                "type": "character",
                "batch_size": 2,
            },
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        assert cmd[cmd.index("--max-steps") + 1] == "2000"
        wait_terminal(studio, job_id)

    def test_stage_plan_fills_settings_default_steps(self, studio, tmp_path, monkeypatch):
        monkeypatch.setenv("ANIMA_CONFIG", str(tmp_path / "config.json"))
        make_dataset(studio, "e2e-settings-plan")
        studio.client.put(
            "/api/settings", json={"training": {"default_steps_concept": 1500}}
        )
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-settings-plan",
                "type": "concept",
                "stages": [{"learning_rate": 0.0001}, {"max_steps": 400}],
            },
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        plan = json.loads(cmd[cmd.index("--stage-plan") + 1])
        assert plan["stages"][0] == {"max_steps": 1500, "learning_rate": 0.0001}
        assert plan["stages"][1] == {"max_steps": 400}
        wait_terminal(studio, job_id)

    @pytest.mark.parametrize("field,value", [("strategy", "constant"), ("phases", [{"steps": 400}]), ("optimizer_args", ["a=1"])])
    def test_removed_stage_fields_are_rejected(self, studio, field, value):
        dataset = f"e2e-plan-ca-{field}"
        make_dataset(studio, dataset)
        r = studio.client.post(
            "/api/train",
            json={"dataset": dataset, "type": "concept", "stages": [{field: value}]},
        )
        assert r.status_code == 422

    def test_removed_runs_field_is_rejected(self, studio):
        make_dataset(studio, "e2e-plan-dup")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan-dup",
                "type": "character",
                "runs": [{"label": "A"}, {"label": "A"}],
            },
        )
        assert r.status_code == 422

    def test_stage_label_is_rejected(self, studio):
        make_dataset(studio, "e2e-plan-badlbl")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-plan-badlbl",
                "type": "character",
                "stages": [{"label": "A"}],
            },
        )
        assert r.status_code == 422

    def test_bad_names_rejected(self, studio):
        """The LoRA name becomes the output file stem and the cancel-file
        name, so path separators and Windows-illegal chars must fail at the
        API (422) - not after hours of GPU time."""
        make_dataset(studio, "e2e-plan-badname")
        for bad in ["../evil", "a/b", "na:me", "x" * 65, "bad name!"]:
            r = studio.client.post(
                "/api/train",
                json={
                    "dataset": "e2e-plan-badname",
                    "type": "character",
                    "name": bad,
                },
            )
            assert r.status_code == 422, (bad, r.text)

    def test_non_finite_lr_rejected(self, studio):
        """NaN/inf would poison the LR schedule (and reach the CLI as
        'nan'): both the flat lr and per-run learning_rate are rejected."""
        make_dataset(studio, "e2e-plan-nanlr")
        bodies = [
            {"dataset": "e2e-plan-nanlr", "type": "character", "lr": float("nan")},
            {"dataset": "e2e-plan-nanlr", "type": "character", "lr": float("inf")},
            {"dataset": "e2e-plan-nanlr", "type": "character",
             "stages": [{"learning_rate": float("nan")}]},
        ]
        for body in bodies:
            # json.dumps (unlike the client's json= serializer) allows the
            # NaN/Infinity literals this test needs on the wire.
            r = studio.client.post(
                "/api/train",
                content=json.dumps(body),
                headers={"content-type": "application/json"},
            )
            assert r.status_code == 422, r.text

    @pytest.mark.parametrize(
        "fields",
        [
            {"lr": 0},
            {"lr": -0.0001},
            {"alpha": 0},
            {"alpha": -1},
            {"batch_size": 0},
            {"max_steps": 0},
            {"network_dim": 0},
            {"repeats": -1},
            {"stages": [{"max_steps": 0}]},
            {"stages": [{"learning_rate": 0}]},
            {"stages": [{"learning_rate": -0.0001}]},
        ],
    )
    def test_nonpositive_train_numbers_rejected(self, studio, fields):
        r = studio.client.post(
            "/api/train",
            json={"dataset": "not-reached", "type": "character", **fields},
        )

        assert r.status_code == 422, r.text

    @pytest.mark.parametrize(
        "fields",
        [
            {"lr": 0.000001},
            {"lr": 0.0011},
            {"stages": [{"learning_rate": 0.000001}]},
            {"stages": [{"learning_rate": 0.0011}]},
        ],
    )
    def test_out_of_range_learning_rate_rejected(self, studio, fields):
        r = studio.client.post(
            "/api/train",
            json={"dataset": "not-reached", "type": "character", **fields},
        )

        assert r.status_code == 422, r.text


# ===========================================================================
# Optimizer selection (plan level, flat and run-plan paths)
# ===========================================================================

class TestTrainOptimizer:
    """POST /api/train `optimizer` maps onto scripts/train.py --optimizer."""

    def test_automagic5_reaches_the_cli(self, studio):
        make_dataset(studio, "e2e-opt-am5")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-opt-am5",
                "type": "character",
                "optimizer": "automagic5",
            },
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        assert cmd[cmd.index("--optimizer") + 1] == "automagic5"
        wait_terminal(studio, job_id)

    def test_explicit_automagic3_is_passed_through(self, studio):
        make_dataset(studio, "e2e-opt-am3")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-opt-am3",
                "type": "character",
                "optimizer": "automagic3",
            },
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        assert cmd[cmd.index("--optimizer") + 1] == "automagic3"
        wait_terminal(studio, job_id)

    def test_autolithium_optimizer_rejected(self, studio):
        make_dataset(studio, "e2e-opt-autolithium")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-opt-autolithium",
                "type": "character",
                "optimizer": "autolithium",
            },
        )
        assert r.status_code == 422, r.text

    def test_omitted_when_unset(self, studio):
        """No optimizer in the request keeps the CLI at its own default."""
        make_dataset(studio, "e2e-opt-default")
        r = studio.client.post(
            "/api/train",
            json={"dataset": "e2e-opt-default", "type": "character"},
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        assert "--optimizer" not in studio.jm._JOBS[job_id].command
        wait_terminal(studio, job_id)

    def test_stage_plan_keeps_the_optimizer(self, studio):
        """The optimizer is plan level: a stages[] plan still receives it."""
        make_dataset(studio, "e2e-opt-plan")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-opt-plan",
                "type": "character",
                "optimizer": "automagic5",
                "stages": [{}, {}],
            },
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        cmd = studio.jm._JOBS[job_id].command
        assert "--stage-plan" in cmd
        assert cmd[cmd.index("--optimizer") + 1] == "automagic5"
        wait_terminal(studio, job_id)

    def test_unknown_optimizer_rejected(self, studio):
        make_dataset(studio, "e2e-opt-bad")
        r = studio.client.post(
            "/api/train",
            json={
                "dataset": "e2e-opt-bad",
                "type": "character",
                "optimizer": "lion",
            },
        )
        assert r.status_code == 422, r.text


# ===========================================================================
# Cancel-file contract (stage plans)
# ===========================================================================

def test_stage_plan_lora_names_and_cancel_cleanup(studio):
    """A staged job's cancel name is the base LoRA name (all stages run in
    one process under that name), and a stale cancel file for it is cleared
    before the spawn."""
    make_dataset(studio, "e2e-cancelplan")
    name = "e2e-cancelplan-Anima"
    (studio.jobs_dir / f"{name}.cancel").write_text("", encoding="utf-8")
    (studio.jobs_dir / "unrelated.cancel").write_text("", encoding="utf-8")

    r = studio.client.post(
        "/api/train",
        json={
            "dataset": "e2e-cancelplan",
            "type": "character",
            "name": name,
            "stages": [{"max_steps": 100}, {"max_steps": 100}],
        },
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    job = studio.jm.get_job(job_id)
    assert job.lora_names == [name]
    assert not (studio.jobs_dir / f"{name}.cancel").exists()
    # Only this job's names are cleared; anything else in the jobs dir stays.
    assert (studio.jobs_dir / "unrelated.cancel").exists()
    wait_terminal(studio, job_id)


# ===========================================================================
# Training readiness gate (models + environment + disk)
# ===========================================================================


def test_train_blocked_when_models_missing(studio, monkeypatch):
    """A missing base model is a setup problem: the gate must answer 400
    with the setup action before any job starts, instead of surfacing as a
    failure buried in the job log."""
    empty_models = studio.root / "empty-models"
    empty_models.mkdir()
    monkeypatch.setenv("ANIMA_MODELS_DIR", str(empty_models))
    make_dataset(studio, "e2e-gate-models")
    before = len(studio.client.get("/api/jobs").json())
    r = studio.client.post(
        "/api/train", json={"dataset": "e2e-gate-models", "type": "character"}
    )
    assert r.status_code == 400, r.text
    detail = r.json()["detail"]
    assert "not ready to train" in detail
    assert "Base models" in detail
    # No job was created for the rejected request.
    assert len(studio.client.get("/api/jobs").json()) == before


def test_train_blocked_when_env_missing(studio, monkeypatch):
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(studio.root / "no-venv"))
    make_dataset(studio, "e2e-gate-env")
    r = studio.client.post(
        "/api/train", json={"dataset": "e2e-gate-env", "type": "character"}
    )
    assert r.status_code == 400, r.text
    assert "Python environment" in r.json()["detail"]


def test_train_gate_passes_with_stub_models(studio):
    """The fixture's stub models + venv let the normal lifecycle proceed -
    the gate only blocks on genuine blocking conditions."""
    make_dataset(studio, "e2e-gate-ok")
    job_id = train(studio, "e2e-gate-ok")
    wait_terminal(studio, job_id)
