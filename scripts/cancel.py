"""Cooperative cancel check shared by prep and model-download scripts.

The jobs dir follows the same rule as scripts/train.py and
app/backend/config.JOBS_DIR: ANIMA_DATA_DIR/jobs when the app hands over the
data root (installed builds never write into their install dir), else the
repo's jobs/ for dev. The job manager sets ANIMA_STUDIO_JOB_ID and writes
<job-id>.cancel on cancel; a manual CLI run has no job id and never cancels.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Cancelled(Exception):
    """A cancel request is pending; the caller cleans up and exits."""


def jobs_dir() -> Path:
    """Cancel-file directory; must match scripts/train.py `_jobs_dir`."""
    data = os.environ.get("ANIMA_DATA_DIR")
    if data:
        return Path(data) / "jobs"
    return PROJECT_ROOT / "jobs"


def cancel_path() -> Path | None:
    """This job's cancel file, or None for a manual CLI run."""
    job_id = os.environ.get("ANIMA_STUDIO_JOB_ID")
    if not job_id:
        return None
    return jobs_dir() / f"{job_id}.cancel"


def cancel_requested() -> bool:
    path = cancel_path()
    return path is not None and path.exists()


def raise_if_cancelled() -> None:
    if cancel_requested():
        raise Cancelled()
