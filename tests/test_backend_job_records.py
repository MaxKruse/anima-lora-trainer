"""Job record persistence (0.13): the job history survives backend restarts.

Every job the backend starts writes a record under the jobs dir
(metadata, status transitions, final runs/curves, error tail, log file).
At startup the records seed the Jobs list; records left non-terminal mean
the process died with the backend and surface as interrupted. Retention
caps record count and jobs-dir size, oldest first, never live jobs.
"""

import json

import pytest

from app.backend import job_records
from app.backend.job_runtime import Job


def _job(**overrides) -> Job:
    defaults = dict(
        id="train-abc123",
        kind="train",
        label="Sample (character)",
        dataset="sample",
        training_type="character",
        lora_names=["Sample-Anima"],
        command=["python", "train.py"],
    )
    defaults.update(overrides)
    return Job(**defaults)


def test_write_record_round_trips(tmp_path):
    job = _job()
    job.note_transition("running")
    job.note_transition("completed")
    job.status = "completed"
    job.finished_at = 2.0
    job.runs = [
        {"name": "Sample-Anima", "status": "completed", "step": 800, "total": 800}
    ]
    job.loss = [(0, 0.5), (800, 0.01)]
    job.exit_code = 0
    job.chain_id = "prep-1"
    job.chain_stages = ["dedupe"]
    job.chain_index = 0
    path = job_records.write_record(job, tmp_path, log_file="logs/train-abc123.log")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["id"] == "train-abc123"
    assert data["status"] == "completed"
    # The initial transition is implicit when the job never noted it.
    assert [t[0] for t in data["transitions"]] == [
        "starting",
        "running",
        "completed",
    ]
    assert data["loss"] == [[0, 0.5], [800, 0.01]]
    assert data["log_file"] == "logs/train-abc123.log"
    assert data["chain"]["id"] == "prep-1"


def test_record_round_trips_training_request(tmp_path):
    request = {
        "dataset": "sample",
        "type": "character",
        "name": "Sample-Anima",
        "batch_size": 2,
        "runs": [],
    }
    job = _job(request=request)
    job.status = "failed"
    job.finished_at = 2.0
    path = job_records.write_record(job, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["request"] == request
    jobs, _ = job_records.load_records(tmp_path)
    assert jobs[0].request == request


def test_load_records_tolerates_missing_or_invalid_request(tmp_path):
    for i, mode in enumerate(("absent", "not-a-dict")):
        job = _job(id=f"train-req-{i}", label=f"L{i}")
        job.status = "completed"
        job.finished_at = 2.0
        path = job_records.write_record(job, tmp_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if mode == "absent":
            data.pop("request", None)
        else:
            data["request"] = "not a dict"
        path.write_text(json.dumps(data), encoding="utf-8")
    jobs, _ = job_records.load_records(tmp_path)
    assert {j.id: j.request for j in jobs} == {
        "train-req-0": None,
        "train-req-1": None,
    }


def test_legacy_record_without_schema_version_loads(tmp_path):
    job = _job(id="train-legacy", label="Legacy (character)")
    job.status = "completed"
    job.finished_at = 2.0
    path = job_records.write_record(job, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("schema_version")
    data["future_field"] = {"kept": True}
    path.write_text(json.dumps(data), encoding="utf-8")

    jobs, _ = job_records.load_records(tmp_path)

    assert [j.id for j in jobs] == ["train-legacy"]
    assert jobs[0].status == "completed"
    assert jobs[0].finished_at == 2.0


def test_interrupted_rewrite_versions_a_legacy_record_and_keeps_unknown_fields(
    tmp_path,
):
    stuck = _job(id="train-legacy", label="Legacy (character)")
    stuck.note_transition("running")
    path = job_records.write_record(stuck, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("schema_version")
    data["future_field"] = {"kept": True}
    path.write_text(json.dumps(data), encoding="utf-8")

    job_records.load_records(tmp_path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["future_field"] == {"kept": True}
    assert raw["status"] == "failed"


def test_interrupted_rewrite_keeps_an_existing_schema_version(tmp_path):
    stuck = _job(id="train-stuck", label="Stuck (character)")
    stuck.note_transition("running")
    path = job_records.write_record(stuck, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = 1
    data["future_field"] = "kept"
    path.write_text(json.dumps(data), encoding="utf-8")

    job_records.load_records(tmp_path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["future_field"] == "kept"


def test_record_round_trips_job_progress(tmp_path):
    progress = {
        "label": "Diffusion model",
        "done_bytes": 1024**2,
        "total_bytes": 10 * 1024**2,
        "speed_bytes_per_s": 524288.0,
        "percent": 10,
    }
    job = _job(kind="models", lora_names=[], progress=progress)
    job.status = "running"
    path = job_records.write_record(job, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["progress"] == progress
    jobs, _ = job_records.load_records(tmp_path)
    assert jobs[0].progress == progress
    assert jobs[0].view()["progress"] == progress


def test_load_records_tolerates_missing_or_invalid_progress(tmp_path):
    for i, mode in enumerate(("absent", "not-a-dict")):
        job = _job(id=f"models-prog-{i}", kind="models", label=f"L{i}")
        job.status = "completed"
        job.finished_at = 2.0
        path = job_records.write_record(job, tmp_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if mode == "absent":
            data.pop("progress", None)
        else:
            data["progress"] = "not a dict"
        path.write_text(json.dumps(data), encoding="utf-8")
    jobs, _ = job_records.load_records(tmp_path)
    assert {j.id: j.progress for j in jobs} == {
        "models-prog-0": None,
        "models-prog-1": None,
    }


def test_load_records_restore_jobs_and_mark_interrupted(tmp_path):
    done = _job()
    done.status = "completed"
    done.finished_at = 2.0
    done.note_transition("completed")
    job_records.write_record(done, tmp_path)
    stuck = _job(id="train-deadbeef", label="Stuck (character)")
    stuck.note_transition("running")  # left non-terminal: the backend died
    job_records.write_record(stuck, tmp_path)
    (tmp_path / "notes.txt").write_text("not a record", encoding="utf-8")
    (tmp_path / "train-bad.json").write_text("{oops", encoding="utf-8")

    jobs, coverage = job_records.load_records(tmp_path)
    by_id = {j.id: j for j in jobs}
    assert set(by_id) == {"train-abc123", "train-deadbeef"}
    restored = by_id["train-abc123"]
    assert restored.status == "completed"
    assert restored.disk_job is True
    assert restored.runs == []
    interrupted = by_id["train-deadbeef"]
    assert interrupted.status == "failed"
    assert "interrupted" in interrupted.error
    assert interrupted.label.endswith("(interrupted)")
    assert interrupted.finished_at is not None
    assert coverage.ids == {"train-abc123", "train-deadbeef"}
    assert ("sample", "Sample-Anima") in coverage.pairs


def test_load_records_rewrites_interrupted_record_as_terminal(tmp_path):
    """A record left non-terminal by a dead backend is rewritten as the
    interrupted failed job on load, preserving its request and log_file: the
    disk state agrees with the surface state and a later restart keeps the
    same terminal timestamp instead of re-detecting the interruption."""
    request = {"dataset": "sample", "type": "character", "stages": []}
    stuck = _job(id="train-killed", label="Killed (character)", request=request)
    stuck.note_transition("running")
    path = job_records.write_record(
        stuck, tmp_path, log_file="logs/train-killed.log"
    )

    jobs, _ = job_records.load_records(tmp_path)
    interrupted = next(j for j in jobs if j.id == "train-killed")
    assert interrupted.status == "failed"
    assert "interrupted" in interrupted.error

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["status"] == "failed"
    assert raw["finished_at"] == interrupted.finished_at
    assert "interrupted" in raw["error"]
    assert raw["label"] == "Killed (character) (interrupted)"
    assert raw["transitions"][-1][0] == "interrupted"
    assert raw["request"] == request
    assert raw["log_file"] == "logs/train-killed.log"

    # A second load sees a terminal record: no new timestamp, no rewrite.
    again, _ = job_records.load_records(tmp_path)
    reinterrupted = next(j for j in again if j.id == "train-killed")
    assert reinterrupted.finished_at == interrupted.finished_at
    assert reinterrupted.error == interrupted.error
    assert json.loads(path.read_text(encoding="utf-8")) == raw


def test_coverage_covers_download_datasets(tmp_path):
    dl = _job(id="download-1", kind="download", dataset="sample", lora_names=[])
    dl.status = "failed"
    dl.finished_at = 2.0
    job_records.write_record(dl, tmp_path)
    _, coverage = job_records.load_records(tmp_path)
    assert "sample" in coverage.downloads


def test_retention_evicts_oldest_first_and_never_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(job_records, "MAX_JOB_RECORDS", 3)
    for i in range(5):
        job = _job(id=f"train-{i}", label=f"L{i}")
        job.started_at = float(i)
        job.status = "completed"
        job.finished_at = float(i) + 1
        job_records.write_record(job, tmp_path)
    removed = job_records.enforce_retention(tmp_path, keep_ids=frozenset({"train-4"}))
    assert removed == 2  # 5 records, cap 3, one kept id: train-0/1 go
    remaining = sorted(p.stem for p in tmp_path.glob("*.json"))
    assert remaining == ["train-2", "train-3", "train-4"]


def test_retention_removes_the_log_with_its_record(tmp_path, monkeypatch):
    monkeypatch.setattr(job_records, "MAX_JOB_RECORDS", 1)
    monkeypatch.setattr(job_records, "MAX_JOBS_BYTES", 10**9)
    old = _job(id="train-old", label="old")
    old.started_at = 1.0
    job_records.write_record(old, tmp_path, log_file="logs/train-old.log")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "train-old.log").write_text("x" * 100, encoding="utf-8")
    new = _job(id="train-new", label="new")
    new.started_at = 2.0
    job_records.write_record(new, tmp_path)
    assert job_records.enforce_retention(tmp_path) == 1
    assert not (tmp_path / "logs" / "train-old.log").exists()
    assert (tmp_path / "train-new.json").is_file()


def test_retention_caps_total_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(job_records, "MAX_JOB_RECORDS", 100)
    monkeypatch.setattr(job_records, "MAX_JOBS_BYTES", 1200)
    for i in range(4):
        job = _job(id=f"train-{i}", label=f"L{i}")
        job.started_at = float(i)
        job_records.write_record(job, tmp_path, log_file=f"logs/train-{i}.log")
    logs = tmp_path / "logs"
    logs.mkdir()
    for i in range(4):
        (logs / f"train-{i}.log").write_text("y" * 150, encoding="utf-8")
    job_records.enforce_retention(tmp_path)
    total = sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())
    assert total <= 1200
    # Oldest went first; the newest survives.
    assert not (tmp_path / "train-0.json").exists()
    assert (tmp_path / "train-3.json").is_file()


def test_retention_tolerates_a_missing_dir(tmp_path):
    assert job_records.enforce_retention(tmp_path / "nope") == 0


# ── Startup integration ───────────────────────────────────────────────────


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    """jobs.py pointed at throwaway dirs with an empty registry."""
    import app.backend.jobs as jm

    jobs_dir = tmp_path / "jobs"
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    jobs_dir.mkdir()
    monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(jm, "DATASETS_DIR", datasets)
    monkeypatch.setattr(jm, "_JOBS", {})
    return jm, jobs_dir, datasets


def test_load_persisted_jobs_seeds_the_registry(studio):
    jm, jobs_dir, _ = studio
    job = _job()
    job.status = "completed"
    job.finished_at = 2.0
    job_records.write_record(job, jobs_dir)
    jm.load_persisted_jobs()
    assert "train-abc123" in jm._JOBS
    assert jm._JOBS["train-abc123"].disk_job is True
    # A second call must not duplicate the entries.
    jm.load_persisted_jobs()
    assert len(jm._JOBS) == 1


def test_manifest_scan_skips_runs_a_record_covers(studio):
    jm, jobs_dir, datasets = studio
    job = _job()
    job.status = "completed"
    job.finished_at = 2.0
    job_records.write_record(job, jobs_dir)
    # A manifest the record already describes must not surface twice...
    work = datasets / "sample" / "out" / ".work"
    work.mkdir(parents=True)
    (work / "job_manifest.json").write_text(
        json.dumps(
            {
                "jobId": "Sample-Anima",
                "status": "running",
                "studio_job_id": "train-abc123",
                "params": {"training_type": "character"},
            }
        ),
        encoding="utf-8",
    )
    # ...while an uncovered one (a CLI run) still does.
    other = datasets / "other" / "out" / ".work"
    other.mkdir(parents=True)
    (other / "job_manifest.json").write_text(
        json.dumps(
            {
                "jobId": "Other-Anima",
                "status": "running",
                "params": {"training_type": "character"},
            }
        ),
        encoding="utf-8",
    )
    jm.load_persisted_jobs()
    ids = set(jm._JOBS)
    assert ids == {"train-abc123", next(i for i in ids if i.startswith("disk-"))}
    disk = [jm._JOBS[i] for i in ids if i.startswith("disk-")][0]
    assert disk.lora_names == ["Other-Anima"]
