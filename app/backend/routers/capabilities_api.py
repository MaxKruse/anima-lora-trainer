"""Capabilities route: which optional sidecar components this build ships."""

from fastapi import APIRouter

from app.backend import capabilities as caps

router = APIRouter()


@router.get("/capabilities")
def get_capabilities() -> dict:
    return caps.capabilities()
