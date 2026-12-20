"""Diagnostics export route (0.13).

POST /api/diagnostics/export builds the support bundle (facts, redacted
config, recent backend logs, newest job records + log tails) under the
data dir and answers with its path - a support request without a
terminal. The bundle never contains datasets, images, captions or
model weights.
"""

from fastapi import APIRouter

from app.backend import diagnostics

router = APIRouter()


@router.post("/diagnostics/export")
def diagnostics_export() -> dict:
    path = diagnostics.build_bundle()
    return {"path": str(path), "bytes": path.stat().st_size}