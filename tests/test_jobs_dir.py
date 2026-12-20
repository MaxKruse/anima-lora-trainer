"""Job artifact directory resolution (0.12 data safety).

The backend (app.backend.config.JOBS_DIR) and the trainer (scripts/
train.py) must agree on where cancel files live: ANIMA_DATA_DIR/jobs
when the desktop shell hands over the data root - installed builds must
never write into their install dir - else the repo's jobs/ for dev.
"""

from scripts import train


def test_train_jobs_dir_follows_the_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
    assert train._jobs_dir() == tmp_path / "data" / "jobs"
    monkeypatch.delenv("ANIMA_DATA_DIR", raising=False)
    assert train._jobs_dir() == train._project_root / "jobs"


def test_cancel_creates_a_missing_jobs_dir(tmp_path, monkeypatch):
    """The data-root jobs dir may not exist yet on a fresh install;
    cancel must create it instead of silently dropping the request."""
    import app.backend.jobs as jm
    from app.backend.job_runtime import Job

    jobs_dir = tmp_path / "fresh" / "jobs"
    monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
    job = Job(
        id="train-1",
        kind="train",
        label="x",
        dataset="d",
        training_type="",
        lora_names=["Stub-Anima"],
        command=[],
    )
    jm._JOBS[job.id] = job
    try:
        assert jm.cancel_job(job.id) is True
        assert (jobs_dir / "Stub-Anima.cancel").exists()
    finally:
        jm._JOBS.pop(job.id, None)