"""Base model routes: registry, hub metadata and the download job.

GET /api/models is local-state only (fast, works offline); the expected
sizes/hashes come from GET /api/models/hub (hub API, cached). POST
/api/models/download starts the resumable downloader as a job after a
disk-space preflight (ADR 0002/0003).
"""

import sys

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from app.backend import base_models, config
from app.backend import jobs as jm
from app.backend.job_errors import JobSpawnError
from app.backend.job_runtime import Job

router = APIRouter()

# Slack on top of the expected bytes: the .part file plus a safety buffer.
_DISK_MARGIN_BYTES = 1024**3


class ModelDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # None (absent) = download every missing file. Keys are validated
    # manually so unknown ones answer 400 with their names.
    keys: list[str] | None = None


def _missing_keys() -> list[str]:
    return [
        entry["key"]
        for entry in base_models.registry()
        if entry["state"] != "present"
    ]


@router.get("/models")
def models_registry() -> dict:
    return {
        "models_dir": str(config.models_dir()),
        "files": base_models.registry(),
        "downloading": jm.active_kind_job("models") is not None,
    }


@router.get("/models/hub")
def models_hub() -> dict:
    listing, error = base_models.hub_listing()
    return {
        "repo": base_models.HF_REPO,
        "reachable": error is None,
        "error": error,
        "files": [
            {
                "key": spec.key,
                "label": spec.label,
                "size": (listing.get(spec.key) or {}).get("size"),
                "sha256": (listing.get(spec.key) or {}).get("sha256"),
            }
            for spec in base_models.MODELS
        ],
    }


@router.post("/models/download")
def models_download(req: ModelDownloadRequest) -> dict:
    if req.keys is None:
        keys = _missing_keys()
        if not keys:
            raise HTTPException(409, "all base models are already present")
    else:
        known = {spec.key for spec in base_models.MODELS}
        unknown = [key for key in req.keys if key not in known]
        if unknown:
            raise HTTPException(400, f"unknown model key(s): {', '.join(unknown)}")
        keys = list(dict.fromkeys(req.keys))  # dedupe, keep order
    if jm.active_kind_job("models") is not None:
        raise HTTPException(409, "a base model download is already running")
    # Disk preflight before the job starts: refuse when the expected bytes
    # do not fit (with margin). Offline hub metadata means no size
    # estimate - the downloader reports its own errors then.
    listing, _error = base_models.hub_listing()
    expected = sum((listing.get(key) or {}).get("size") or 0 for key in keys)
    if expected:
        try:
            free = base_models.free_bytes(config.models_dir())
        except OSError as exc:
            raise HTTPException(500, f"cannot check free disk space: {exc}")
        if free < expected + _DISK_MARGIN_BYTES:
            raise HTTPException(
                400,
                f"not enough disk space: ~{base_models.human_bytes(expected)} needed "
                f"(+1 GB margin), {base_models.human_bytes(free)} free",
            )
    try:
        job = _start_download_job(keys)
    except JobSpawnError as exc:
        raise HTTPException(500, str(exc)) from exc
    return {"job_id": job.id}


def _start_download_job(keys: list[str]) -> Job:
    cmd = [sys.executable, "-m", "app.backend.model_download", "--keys", ",".join(keys)]
    return jm.start_sidecar("models", "download base models", cmd)
