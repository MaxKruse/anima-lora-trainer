"""Job-manager lifecycle tests.

Covers what the Jobs page (and the desktop shell's close gate) depends on:
manifest-driven completion, exit-code fallback, cooperative cancel, the
manifest poller going quiet after finalize, and the disk scan re-surfacing
interrupted runs without claiming they are still running.

Training is stubbed (conftest.STUB_TRAIN): a throwaway repo root with a
minimal scripts/train.py that writes the same job_manifest.json the real
one does. No GPU needed.
"""

import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from conftest import STUB_TRAIN, TERMINAL, wait_for

from app.backend import job_records
from app.backend import jobs as jm


@pytest.fixture()
def job_env(tmp_path, monkeypatch):
    """Throwaway repo root + datasets tree + isolated in-memory job registry."""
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
    return {"root": root, "datasets": datasets, "stub_ds": stub_ds, "jobs_dir": jobs_dir}


def _wait_terminal(job, timeout=15.0):
    assert wait_for(lambda: job.status in TERMINAL, timeout), (
        f"job {job.id} stuck in {job.status!r}"
    )
    return job


def _start(job_env, monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    return jm.start_training(
        "stub", "character", "Stub-Anima",
        ["--type", "character", "--dataset", str(job_env["stub_ds"]),
         "--name", "Stub-Anima"],
    )


def _write_manifest(ds_root: Path, status: str, name: str = "X-Anima") -> Path:
    work = ds_root / "out" / ".work"
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "job_manifest.json"
    manifest.write_text(
        json.dumps({
            "jobId": name, "status": status,
            "params": {"training_type": "character"},
            "phase": 1, "phase_count": 2,
            "current_step": 300, "total_steps": 1000, "avg_loss": None,
        }),
        encoding="utf-8",
    )
    return manifest


def test_training_completes_via_manifest(job_env, monkeypatch):
    job = _start(job_env, monkeypatch)
    _wait_terminal(job)
    assert job.status == "completed", job.error
    assert job.exit_code == 0
    assert job.runs and job.runs[0]["status"] == "completed"
    assert job.runs[0]["total"] == 20
    assert "stub: training started" in job.tail_lines()
    assert job.finished_at is not None


def test_training_child_receives_the_resolved_models_dir(job_env, monkeypatch, tmp_path):
    """scripts/train.py only knows ANIMA_MODELS_DIR, so the backend must
    hand the setting-resolved models dir to training children at spawn
    (docs/adr/0003)."""
    monkeypatch.delenv("ANIMA_MODELS_DIR", raising=False)
    monkeypatch.delenv("ANIMA_DATA_DIR", raising=False)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"models_dir": "rel-models"}), encoding="utf-8")
    monkeypatch.setenv("ANIMA_CONFIG", str(config_path))
    env_out = tmp_path / "child-env.txt"
    monkeypatch.setenv("STUB_ENV_OUT", str(env_out))
    (job_env["root"] / "scripts" / "train.py").write_text(
        "import os, pathlib\n"
        "pathlib.Path(os.environ['STUB_ENV_OUT']).write_text("
        "os.environ.get('ANIMA_MODELS_DIR', ''), encoding='utf-8')\n",
        encoding="utf-8",
    )

    job = _start(job_env, monkeypatch)
    _wait_terminal(job)

    assert env_out.read_text(encoding="utf-8") == str(tmp_path / "rel-models")


def test_training_failure_surfaces_error_tail(job_env, monkeypatch):
    job = _start(job_env, monkeypatch, STUB_FAIL=1)
    _wait_terminal(job)
    assert job.status == "failed"
    assert job.exit_code == 1
    assert job.error and "stub: boom" in job.error


def test_cancel_writes_file_and_kills_tree(job_env, monkeypatch):
    monkeypatch.setattr(jm, "_GRACE_AFTER_CANCEL", 0)
    job = _start(job_env, monkeypatch, STUB_SLEEP=6)
    assert wait_for(lambda: job.status == "running", 10), job.status
    assert jm.cancel_job(job.id) is True
    assert (job_env["jobs_dir"] / "Stub-Anima.cancel").exists()
    _wait_terminal(job)
    assert job.status == "cancelled"
    assert job._process.poll() is not None  # tree killed, not just signalled


def test_sidecar_extra_env_reaches_child_without_being_persisted(job_env):
    env_check = job_env["root"] / "env-check.txt"
    cmd = [
        sys.executable,
        "-c",
        "import os, pathlib, sys; "
        "pathlib.Path(sys.argv[1]).write_text("
        "os.environ.get('RULE34_API_KEY', '') + '|' + os.environ.get('RULE34_USER_ID', '')); "
        "sys.exit(0 if os.environ.get('RULE34_API_KEY') and os.environ.get('RULE34_USER_ID') else 1)",
        str(env_check),
    ]
    job = jm.start_sidecar(
        "download",
        "download probe",
        cmd,
        extra_env={"RULE34_API_KEY": "secret-key-value", "RULE34_USER_ID": "42"},
    )
    _wait_terminal(job)
    assert job.status == "completed", job.error
    record_path = job_env["jobs_dir"] / f"{job.id}.json"

    def final_record():
        try:
            return json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    assert wait_for(
        lambda: (final_record() or {}).get("status") == "completed", 10
    ), final_record()
    record = final_record()
    assert env_check.read_text(encoding="utf-8") == "secret-key-value|42"
    assert "secret-key-value" not in json.dumps(record)
    assert "secret-key-value" not in " ".join(record["command"])


def test_poller_stops_after_finalize(job_env, monkeypatch):
    """Regression: the manifest poller used to run forever, emitting status
    snapshots at 1 Hz for the rest of the backend's life."""
    job = _start(job_env, monkeypatch)
    _wait_terminal(job)
    seq = job.event_count()
    assert not wait_for(lambda: job.event_count() > seq, timeout=0.5)
    time.sleep(2.5)  # >2 poll ticks: the poller must have exited by now
    assert job.event_count() == seq
    assert not any(
        t.name == f"job-{job.id}-poll" and t.is_alive()
        for t in threading.enumerate()
    )


def test_sidecar_status_from_exit_code(job_env, monkeypatch):
    ok = jm.start_sidecar("prep", "prep ok", [sys.executable, "-c", "print('sidecar ok')"])
    _wait_terminal(ok)
    assert ok.status == "completed"
    assert "sidecar ok" in ok.tail_lines()

    bad = jm.start_sidecar("prep", "prep bad", [sys.executable, "-c", "raise SystemExit(3)"])
    _wait_terminal(bad)
    assert bad.status == "failed"
    assert bad.exit_code == 3


def test_models_job_progress_updates_view_and_record(job_env):
    line = "[models] VAE 1.0 MB/10.0 MB (512 KB/s, 10%)"
    cmd = [
        sys.executable,
        "-c",
        f"import time; print({line!r}, flush=True); time.sleep(0.4)",
    ]
    job = jm.start_sidecar("models", "download base models", cmd)
    assert wait_for(lambda: job.progress is not None, 10), "progress not parsed"
    progress = job.view(include_loss=False)["progress"]
    assert progress == {
        "label": "VAE",
        "done_bytes": 1024**2,
        "total_bytes": 10 * 1024**2,
        "speed_bytes_per_s": float(512 * 1024),
        "percent": 10,
    }
    events = job.events_after(0)
    assert any(
        event.get("type") == "status"
        and (event.get("view") or {}).get("progress") == progress
        for event in events
    )
    _wait_terminal(job)
    assert job.status == "completed"
    record_path = job_env["jobs_dir"] / f"{job.id}.json"

    def final_record():
        # The terminal snapshot is published before the final record write;
        # wait for the record itself so load_records cannot see the spawn copy.
        try:
            return json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    assert wait_for(
        lambda: (final_record() or {}).get("status") == "completed", 10
    ), final_record()
    jobs, _ = job_records.load_records(job_env["jobs_dir"])
    persisted = next(j for j in jobs if j.id == job.id)
    assert persisted.progress == progress


def test_non_models_job_does_not_parse_progress(job_env):
    line = "[models] VAE 1.0 MB/10.0 MB (512 KB/s, 10%)"
    cmd = [sys.executable, "-c", f"print({line!r}, flush=True)"]
    job = jm.start_sidecar("prep", "prep probe", cmd)
    _wait_terminal(job)
    assert job.status == "completed"
    assert job.progress is None
    assert job.view()["progress"] is None


def test_disk_scan_completed_manifest_not_surfaced(job_env):
    _write_manifest(job_env["stub_ds"], "completed")
    jm.scan_disk_jobs()
    assert jm.list_jobs() == []


def test_disk_scan_running_manifest_is_not_running(job_env):
    """Regression: an interrupted run left the manifest at "running"; the
    disk job used to claim status "running" forever, which blocks window
    close (the desktop shell minimizes while any job reports running) and
    keeps SSE streams open. It must surface as interrupted/failed instead."""
    _write_manifest(job_env["stub_ds"], "running")
    jm.scan_disk_jobs()
    jobs = jm.list_jobs()
    assert len(jobs) == 1
    job = jobs[0]
    assert job.disk_job is True
    assert job.status == "failed"
    assert job.error and "interrupted" in job.error
    assert job.finished_at is not None  # terminal snapshot: SSE ends at once
    assert job.runs and job.runs[0]["status"] == "failed"
    # The desktop shell's close gate: no job may report starting/running.
    assert not any(j.status in ("starting", "running") for j in jobs)


def test_disk_scan_failed_and_cancelled_pass_through(job_env):
    for i, status in enumerate(("failed", "cancelled")):
        ds = job_env["datasets"] / f"ds{i}"
        (ds / "img").mkdir(parents=True)
        (ds / "out").mkdir()
        _write_manifest(ds, status, name=f"Ds{i}-Anima")
    jm.scan_disk_jobs()
    jobs = {j.dataset: j for j in jm.list_jobs()}
    assert jobs["ds0"].status == "failed"
    assert jobs["ds0"].error is None  # real failure, not an interruption guess
    assert jobs["ds1"].status == "cancelled"


def test_collect_runs_only_includes_current_studio_job(job_env):
    dataset = job_env["stub_ds"]
    job = jm.Job(
        id="current", kind="train", label="Current", dataset="stub",
        training_type="character", lora_names=["X-Anima"], command=[],
    )
    for name, studio_job_id in (("X-Anima", "current"), ("Old-Anima", "old")):
        work = dataset / "out" / ".work" / name
        work.mkdir(parents=True, exist_ok=True)
        (work / "job_manifest.json").write_text(json.dumps({
            "jobId": name, "studio_job_id": studio_job_id, "status": "running",
            "phase": 0, "phase_count": 1, "current_step": 5,
            "total_steps": 20, "avg_loss": None,
        }))

    jm._collect_runs(job)

    assert [run["name"] for run in job.runs] == ["X-Anima"]


def test_view_exposes_event_count(job_env):
    """SSE clients resume dropped streams with ?after=<event_count>, so the
    job snapshot must carry the counter the stream keys on."""
    job = jm.Job(
        id="j-view2", kind="train", label="Stub-Anima", dataset="stub",
        training_type="character", lora_names=["Stub-Anima"],
        command=["stub"],
    )
    assert job.view()["event_count"] == 0
    job.emit("log", line="hello")
    job.emit("status", view=job.view())
    assert job.view()["event_count"] == job.event_count() == 2


def test_view_omits_log_lines(job_env):
    """Job snapshots travel every 2s in the list poll: log lines live in the
    SSE event ring, not in every snapshot."""
    job = jm.Job(
        id="j-nologs", kind="train", label="Stub-Anima", dataset="stub",
        training_type="character", lora_names=["Stub-Anima"], command=["stub"],
    )
    job.add_line("hello")
    assert "log_tail" not in job.view()


def test_view_exposes_saved_request(job_env):
    request = {"dataset": "stub", "type": "character", "batch_size": 2, "runs": []}
    job = jm.Job(
        id="j-request", kind="train", label="Stub-Anima", dataset="stub",
        training_type="character", lora_names=["Stub-Anima"], command=["stub"],
        request=request,
    )
    assert job.view()["request"] == request


def test_finalize_publishes_terminal_status_before_finished_at(job_env):
    """Readers key on finished_at != None to decide a job is over (the SSE
    loop yields done then). Every snapshot they can observe must already
    carry the terminal status."""
    job = jm.Job(
        id="j-finalize-order", kind="sidecar", label="probe", dataset="stub",
        training_type="", lora_names=[], command=[],
    )
    job._process = types.SimpleNamespace(wait=lambda timeout=5: 0, poll=lambda: 0)
    seen = []
    original_emit = job.emit

    def emit(event_type, **data):
        if event_type == "status":
            view = data.get("view") or {}
            if view.get("status") in TERMINAL:
                seen.append((job.status, job.finished_at))
        original_emit(event_type, **data)

    job.emit = emit
    jm._finalize(job, False)

    assert seen == [("completed", None)]
    assert job.finished_at is not None


def test_finalize_waits_for_output_reader(job_env):
    """A fast failure must not report a generic exit code because the
    stdout reader has not drained the pipe yet."""
    job = jm.Job(
        id="j-reader-join", kind="sidecar", label="probe", dataset="stub",
        training_type="", lora_names=[], command=[],
    )
    job._process = types.SimpleNamespace(wait=lambda timeout=5: 0, poll=lambda: 0)

    def late_output():
        time.sleep(0.1)
        job.add_line("late proof")

    reader = threading.Thread(target=late_output, name="late-reader")
    job._reader_thread = reader
    reader.start()

    jm._finalize(job, False)

    assert "late proof" in job.tail_lines()


def test_train_lora_names_cover_plan_labels(job_env):
    """Cancel files cover the base output and each independent run."""
    # Run plan: explicit labels, one auto-assigned (B), charset-safe custom.
    plan = json.dumps({"runs": [{"label": "A"}, {}, {"label": "C_1"}]})
    names = jm._train_lora_names("character", "X-Anima", ["--run-plan", plan])
    assert names == ["X-Anima", "X-Anima-A", "X-Anima-B", "X-Anima-C_1"]
    # The base name comes from the spawned args (--name), not the parameter.
    assert jm._train_lora_names("character", "Param", ["--name", "Arg"]) == ["Arg"]
    # Concept is one compact run, not a strategy sweep.
    assert jm._train_lora_names("concept", "X-Anima", []) == ["X-Anima"]


def test_reserve_release_pair(job_env):
    """The one-GPU gate must be check-and-claim in one step: a second
    reservation before release is exactly the concurrent-POST race."""
    assert jm.reserve_train_slot() is True
    assert jm.reserve_train_slot() is False
    jm.release_train_slot()
    assert jm.reserve_train_slot() is True
    jm.release_train_slot()


def test_reserve_blocked_by_live_train_job(job_env, monkeypatch):
    """A train job started outside the reservation still holds the GPU:
    reserve must answer False while one is in flight (the sequential 409)."""
    job = _start(job_env, monkeypatch, STUB_SLEEP=2)
    assert jm.reserve_train_slot() is False
    _wait_terminal(job)
    assert jm.reserve_train_slot() is True
    jm.release_train_slot()


def test_startup_sweep_removes_dead_artifacts_only(job_env):
    """job-*.json was an old per-job manifest scheme nothing writes anymore;
    the startup sweep removes it but never touches cancel files or other
    names in the jobs dir."""
    jobs_dir = job_env["jobs_dir"]
    (jobs_dir / "job-old1.json").write_text("{}", encoding="utf-8")
    (jobs_dir / "job-old2.json").write_text("{}", encoding="utf-8")
    (jobs_dir / "Stub-Anima.cancel").touch()
    (jobs_dir / "notes.txt").write_text("keep me", encoding="utf-8")
    jm.sweep_stale_artifacts()
    assert not list(jobs_dir.glob("job-*.json"))
    assert (jobs_dir / "Stub-Anima.cancel").exists()
    assert (jobs_dir / "notes.txt").exists()


# ===========================================================================
# Spawn failures never leave a job starting or running
# ===========================================================================


def _spawn_fails(monkeypatch):
    def fail_popen(*args, **kwargs):
        raise OSError("no such executable")

    monkeypatch.setattr(jm.subprocess, "Popen", fail_popen)


def _assert_terminal_failed(job, jobs_dir: Path):
    assert job.status == "failed"
    assert job.finished_at is not None
    assert job.error and "failed to start job: no such executable" in job.error
    assert job._process is None
    record = json.loads((jobs_dir / f"{job.id}.json").read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert record["finished_at"] is not None
    assert "failed to start job: no such executable" in record["error"]
    assert not any(
        t.name in {f"job-{job.id}-watch", f"job-{job.id}-stream", f"job-{job.id}-poll"}
        for t in threading.enumerate()
    )


def test_spawn_failure_marks_train_job_failed(job_env, monkeypatch):
    _spawn_fails(monkeypatch)
    with pytest.raises(RuntimeError) as exc:
        jm.start_training(
            "stub", "character", "Stub-Anima",
            ["--type", "character", "--dataset", str(job_env["stub_ds"])],
        )
    assert "failed to start job: no such executable" in str(exc.value)
    jobs = list(jm._JOBS.values())
    assert len(jobs) == 1
    _assert_terminal_failed(jobs[0], job_env["jobs_dir"])


def test_spawn_failure_marks_sidecar_job_failed(job_env, monkeypatch):
    _spawn_fails(monkeypatch)
    with pytest.raises(RuntimeError):
        jm.start_sidecar("prep", "prep probe", [sys.executable, "-c", "pass"])
    jobs = list(jm._JOBS.values())
    assert len(jobs) == 1
    _assert_terminal_failed(jobs[0], job_env["jobs_dir"])


def test_spawn_failure_marks_prep_chain_failed_without_advancing(
    job_env, monkeypatch
):
    from app.backend.routers.prep import _start_prep_chain
    from app.backend.schemas import PrepRequest

    ds = job_env["datasets"] / "prep-spawn"
    (ds / "downloads").mkdir(parents=True)
    _spawn_fails(monkeypatch)
    req = PrepRequest(dataset="prep-spawn", stages=["extract", "cluster"])

    first = _start_prep_chain(req, ds, eager=False)

    jobs = jm.chain_jobs(first.chain_id)
    assert jobs, "the failed chain must still be visible"
    assert all(j.status == "failed" for j in jobs)
    assert all(j.finished_at is not None for j in jobs)
    assert all(j.chain_index == 0 for j in jobs)
    assert all(j.chain_error and "failed to start job" in j.chain_error for j in jobs)
    assert first.status == "failed"
    assert "failed to start job" in first.error


# ===========================================================================
# Cancel contract (0.15): every job kind gets a cancel file, per-kind grace
# ===========================================================================


def _running_job(kind: str, job_id: str, command: list[str] | None = None) -> jm.Job:
    return jm.Job(
        id=job_id,
        kind=kind,
        label=job_id,
        dataset="stub",
        training_type="",
        lora_names=[],
        command=command or [],
        status="running",
    )


@pytest.mark.parametrize("kind", ["prep", "download", "models"])
def test_cancel_writes_job_id_cancel_file_for_sidecars(job_env, kind):
    job = _running_job(kind, f"{kind}-abc123")
    jm._JOBS[job.id] = job
    assert jm.cancel_job(job.id) is True
    assert list(job_env["jobs_dir"].glob("*.cancel")) == [
        job_env["jobs_dir"] / f"{job.id}.cancel"
    ]


def test_cancel_writes_job_id_cancel_file_for_live_prep_sidecar(job_env, monkeypatch):
    monkeypatch.setattr(jm, "_GRACE_AFTER_CANCEL", 0)
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    job = jm.start_sidecar("prep", "prep probe", cmd)
    assert wait_for(lambda: job.status == "running", 10), job.status
    assert jm.cancel_job(job.id) is True
    assert (job_env["jobs_dir"] / f"{job.id}.cancel").exists()
    _wait_terminal(job)
    assert job.status == "cancelled"


def test_cancel_writes_job_id_cancel_file_for_live_download_sidecar(
    job_env, monkeypatch
):
    monkeypatch.setattr(jm, "_GRACE_AFTER_CANCEL", 0)
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    job = jm.start_sidecar("download", "download probe", cmd)
    assert wait_for(lambda: job.status == "running", 10), job.status
    assert jm.cancel_job(job.id) is True
    assert (job_env["jobs_dir"] / f"{job.id}.cancel").exists()
    _wait_terminal(job)
    assert job.status == "cancelled"


def test_cancel_returns_false_for_terminal_and_disk_jobs(job_env):
    terminal = _running_job("prep", "prep-done")
    terminal.status = "completed"
    disk = _running_job("train", "train-disk")
    disk.disk_job = True
    jm._JOBS[terminal.id] = terminal
    jm._JOBS[disk.id] = disk
    assert jm.cancel_job(terminal.id) is False
    assert jm.cancel_job(disk.id) is False
    assert jm.cancel_job("missing-job") is False
    assert not list(job_env["jobs_dir"].glob("*.cancel"))


def test_cancel_grace_for_cooperative_python_jobs(job_env, monkeypatch):
    monkeypatch.setattr(jm, "_GRACE_AFTER_CANCEL", 20)
    py = sys.executable
    train = _running_job("train", "train-1", [py, "scripts/train.py"])
    prep = _running_job("prep", "prep-1", [py, "scripts/unique_frames.py"])
    models = _running_job("models", "models-1", [py, "-m", "app.backend.model_download"])
    download = _running_job("download", "download-1", [r"C:\bin\rust34-downloader.exe"])
    enhance = _running_job("prep", "prep-2", [r"C:\bin\rust-image-resizer.exe"])
    assert jm.cancel_grace_for(train) == 20
    assert jm.cancel_grace_for(prep) == 20
    assert jm.cancel_grace_for(models) == 20
    assert jm.cancel_grace_for(download) == 2
    assert jm.cancel_grace_for(enhance) == 2


def test_cancel_grace_never_exceeds_the_global_grace(job_env, monkeypatch):
    monkeypatch.setattr(jm, "_GRACE_AFTER_CANCEL", 1)
    sidecar = _running_job("download", "download-2", [r"C:\bin\rust34-downloader.exe"])
    assert jm.cancel_grace_for(sidecar) == 1
    monkeypatch.setattr(jm, "_GRACE_AFTER_CANCEL", 0)
    assert jm.cancel_grace_for(sidecar) == 0


def test_cancelled_prep_stage_stops_the_chain(job_env, monkeypatch):
    from app.backend.routers import prep as prep_routes
    from app.backend.schemas import PrepRequest

    ds = job_env["datasets"] / "prep-cancel"
    (ds / "downloads").mkdir(parents=True)
    req = PrepRequest(dataset="prep-cancel", stages=["extract", "cluster"])
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    monkeypatch.setattr(prep_routes, "_stage_command", lambda _req, _ds, _stage: cmd)
    monkeypatch.setattr(jm, "_GRACE_AFTER_CANCEL", 0)

    first = prep_routes._start_prep_chain(req, ds)
    assert wait_for(lambda: first.status == "running", 10), first.status
    assert jm.cancel_job(first.id) is True
    _wait_terminal(first)

    jobs = jm.chain_jobs(first.chain_id)
    assert first.status == "cancelled"
    assert len(jobs) == 1  # the next stage never started
    assert jobs[0].chain_error and "cancelled" in jobs[0].chain_error


def test_unexpected_watcher_error_finalizes_job_failed(job_env, monkeypatch):
    def exploding_finalize(job, cancelled):
        raise RuntimeError("watcher boom")

    monkeypatch.setattr(jm, "_finalize", exploding_finalize)
    cmd = [sys.executable, "-c", "import time; time.sleep(0.2); print('hi')"]
    job = jm.start_sidecar("prep", "probe", cmd)
    assert wait_for(lambda: job.status in TERMINAL, 10), job.status
    assert job.status == "failed"
    assert job.error and "watcher boom" in job.error
    assert job.finished_at is not None
    record_path = job_env["jobs_dir"] / f"{job.id}.json"

    def read_record():
        # The terminal snapshot is published before the record is rewritten;
        # on Windows the replace can briefly hold the file open.
        try:
            return json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    assert wait_for(
        lambda: (read_record() or {}).get("status") == "failed", 10
    ), read_record()
    record = read_record()
    assert record["status"] == "failed"
    assert record["finished_at"] is not None
    assert "watcher boom" in record["error"]


# ===========================================================================
# Live LR curve
# ===========================================================================

class TestLiveLrSeries:
    """_refresh_loss also collects the per-step LR curve.

    The Jobs page shows it next to the loss curve - for self-adapting
    optimizers (Automagic3) the LR trace is the primary feedback.
    """

    def _job_with_events(self, tmp_path):
        from test_training_chart import _write_events

        job = jm.Job(
            id="j-lr", kind="train", label="Stub-Anima", dataset="stub",
            training_type="character", lora_names=["Stub-Anima"],
            command=["stub"],
        )
        work = tmp_path / "work"
        _write_events(
            work / ".tb_logs" / "phase1" / "20260101-000000",
            loss_points=[(1, 0.9), (2, 0.8)],
            lr_points=[(1, 1e-4), (2, 2e-4)],
        )
        job.runs = [{
            "name": "Stub-Anima", "status": "running", "phase": 0,
            "phase_count": 1, "step": 2, "total": 10, "avg_loss": None,
            "updated": time.time(), "work_dir": str(work),
        }]
        return job

    def test_refresh_loss_collects_lr(self, job_env, tmp_path):
        job = self._job_with_events(tmp_path)
        jm._refresh_loss(job)
        assert job.loss == [(1, pytest.approx(0.9)), (2, pytest.approx(0.8))]
        assert job.lr == [(1, pytest.approx(1e-4)), (2, pytest.approx(2e-4))]

    def test_view_includes_lr(self, job_env):
        job = jm.Job(
            id="j-view", kind="train", label="Stub-Anima", dataset="stub",
            training_type="character", lora_names=["Stub-Anima"],
            command=["stub"],
        )
        job.lr = [(1, 1e-4), (2, 2e-4)]
        assert job.view()["lr"] == [(1, 1e-4), (2, 2e-4)]
        # Same convention as the loss curve: key present, empty when excluded.
        assert job.view(include_loss=False)["lr"] == []

    def test_refresh_loss_reuses_parsed_curve_until_events_change(
        self, job_env, tmp_path, monkeypatch
    ):
        import scripts.training_chart as tc

        job = self._job_with_events(tmp_path)
        calls = []
        real_parse = tc.parse_tensorboard_events

        def counting_parse(path):
            calls.append(path)
            return real_parse(path)

        monkeypatch.setattr(tc, "parse_tensorboard_events", counting_parse)

        jm._refresh_loss(job)
        jm._refresh_loss(job)

        assert len(calls) == 1
        assert job.loss == [(1, pytest.approx(0.9)), (2, pytest.approx(0.8))]
