"""Cooperative cancel helper shared by prep and model-download scripts (0.15).

The jobs dir rule mirrors scripts/train.py and app/backend/config.JOBS_DIR:
ANIMA_DATA_DIR/jobs when the app hands over the data root, else the repo's
jobs/. The job manager sets ANIMA_STUDIO_JOB_ID; manual CLI runs have no job
id and never cancel.
"""

import pytest

from scripts import cancel


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    monkeypatch.delenv("ANIMA_STUDIO_JOB_ID", raising=False)
    monkeypatch.delenv("ANIMA_DATA_DIR", raising=False)


def test_no_job_id_never_cancels(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path))
    (tmp_path / "jobs").mkdir()
    assert cancel.cancel_path() is None
    assert cancel.cancel_requested() is False
    cancel.raise_if_cancelled()  # must not raise


def test_job_id_without_cancel_file_is_not_cancelled(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANIMA_STUDIO_JOB_ID", "prep-abc123")
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    assert cancel.cancel_path() == jobs / "prep-abc123.cancel"
    assert cancel.cancel_requested() is False
    cancel.raise_if_cancelled()


def test_cancel_file_raises_cancelled(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANIMA_STUDIO_JOB_ID", "prep-abc123")
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "prep-abc123.cancel").touch()
    assert cancel.cancel_requested() is True
    with pytest.raises(cancel.Cancelled):
        cancel.raise_if_cancelled()


def test_jobs_dir_falls_back_to_repo_jobs(monkeypatch):
    assert cancel.jobs_dir() == cancel.PROJECT_ROOT / "jobs"


def test_jobs_dir_follows_anima_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
    assert cancel.jobs_dir() == tmp_path / "data" / "jobs"


def test_cancel_path_uses_job_id_in_the_resolved_jobs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANIMA_STUDIO_JOB_ID", "unique_frames-1")
    assert cancel.cancel_path() == tmp_path / "data" / "jobs" / "unique_frames-1.cancel"
