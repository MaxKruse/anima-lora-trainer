"""Per-job log files (0.13): every streamed line is tee'd to a
size-capped file under <jobs>/logs/, and the log endpoint serves the
readable tail for live and disk-rebuilt jobs alike - the Jobs page can
show what a finished (or interrupted) job printed after a restart.
"""

import json
import sys

import pytest
from conftest import wait_for
from fastapi.testclient import TestClient

from app.backend import job_records
from app.backend.job_logs import JobLogWriter
from app.backend.job_runtime import Job


def test_writer_appends_lines(tmp_path):
    path = tmp_path / "logs" / "j.log"
    w = JobLogWriter(path)
    w.write("first")
    w.write("second")
    w.close()
    assert path.read_text(encoding="utf-8") == "first\nsecond\n"


def test_writer_caps_and_keeps_the_tail(tmp_path):
    path = tmp_path / "logs" / "j.log"
    w = JobLogWriter(path, cap=200)
    for i in range(100):
        w.write(f"line-{i:04d}")
    w.close()
    data = path.read_text(encoding="utf-8")
    assert data.startswith("[... earlier output truncated ...]")
    assert "line-0099" in data
    assert "line-0000" not in data
    assert len(data.encode("utf-8")) <= 260  # cap + one trailing line


def test_writer_survives_an_unopenable_path(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    w = JobLogWriter(blocker / "j.log")  # parent is a file: cannot mkdir
    w.write("line")  # must not raise
    w.close()


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    """jobs.py + config pointed at throwaway dirs, empty registry, real app."""
    import app.backend.config as config
    import app.backend.jobs as jm
    from app.backend import main

    jobs_dir = tmp_path / "jobs"
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    jobs_dir.mkdir()
    monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(config, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(jm, "DATASETS_DIR", datasets)
    monkeypatch.setattr(config, "DATASETS_DIR", datasets)
    monkeypatch.setattr(jm, "_JOBS", {})
    return jm, jobs_dir, TestClient(main.app)


def _terminal_record(jobs_dir, job_id="train-abc"):
    job = Job(
        id=job_id,
        kind="train",
        label="Sample (character)",
        dataset="sample",
        training_type="character",
        lora_names=[],
        command=[],
    )
    job.status = "completed"
    job.finished_at = 2.0
    job_records.write_record(job, jobs_dir, log_file=f"logs/{job_id}.log")


def test_log_route_serves_disk_job_logs(studio):
    jm, jobs_dir, client = studio
    _terminal_record(jobs_dir)
    logs_dir = jobs_dir / "logs"
    logs_dir.mkdir()
    (logs_dir / "train-abc.log").write_text(
        "old line\nnew line\n", encoding="utf-8"
    )
    jm.load_persisted_jobs()
    r = client.get("/api/jobs/train-abc/log")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["lines"] == ["old line", "new line"]
    assert body["source"] == "file"


def test_log_route_serves_the_live_ring(studio):
    jm, _, client = studio
    job = Job(
        id="train-live", kind="train", label="L", dataset="",
        training_type="", lora_names=[], command=[],
    )
    job.add_line("hello")
    jm._JOBS[job.id] = job
    body = client.get("/api/jobs/train-live/log").json()
    assert body["lines"] == ["hello"]
    assert body["source"] == "memory"


def test_log_route_unknown_job_404(studio):
    _, _, client = studio
    assert client.get("/api/jobs/nope/log").status_code == 404


def test_log_route_tolerates_a_missing_log_file(studio):
    jm, jobs_dir, client = studio
    _terminal_record(jobs_dir)  # record written, log file never created
    jm.load_persisted_jobs()
    body = client.get("/api/jobs/train-abc/log").json()
    assert body["lines"] == []
    assert body["missing"] is True


def test_spawned_job_tees_output_to_its_log_and_record(tmp_path, monkeypatch):
    import app.backend.jobs as jm

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(jm, "_JOBS", {})
    job = jm.start_sidecar(
        "prep", "logtee", [sys.executable, "-c", "print('hello-log')"]
    )
    record_path = jobs_dir / f"{job.id}.json"

    def record_status():
        try:
            return json.loads(record_path.read_text(encoding="utf-8")).get(
                "status"
            )
        except (OSError, ValueError):
            return None

    assert wait_for(lambda: record_status() == "completed", timeout=15)
    log_file = jobs_dir / "logs" / f"{job.id}.log"
    assert wait_for(
        lambda: log_file.is_file()
        and "hello-log" in log_file.read_text(encoding="utf-8"),
        timeout=5,
    )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["log_file"] == f"logs/{job.id}.log"
    assert record["status"] == "completed"
