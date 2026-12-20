"""Settings routes: read and update the app's config.json.

The backend is the single writer of the settings file (docs/adr/0001-
config-ownership.md); the desktop shell reads it read-only at startup.
PUT validates strictly and answers 400s with clear messages; keys whose
change only takes effect after an app restart are flagged in the reply.
"""

from fastapi import APIRouter, HTTPException, Request

from app.backend import about as about_info
from app.backend import config, preflight, update_check
from app.backend import settings as store
from app.backend.platform_open import open_url
from app.backend.schemas import OpenUrlRequest

router = APIRouter()


@router.get("/preflight")
def get_preflight() -> dict:
    """First-run/setup status: one ok/warning/blocking entry per check
    plus the training gate (models + environment + disk readiness)."""
    return preflight.view()


@router.get("/about")
def get_about() -> dict:
    """App version, engine commit, Python and torch/CUDA facts."""
    return about_info.about()


@router.get("/update-check")
def get_update_check() -> dict:
    """Latest public GitHub release vs the running app version (cached)."""
    return update_check.check_update()


@router.post("/open-url")
def post_open_url(body: OpenUrlRequest) -> dict:
    """Open an allowlisted release page in the default browser."""
    try:
        open_url(body.url)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"opened": body.url}


def _view() -> dict:
    effective = store.effective()
    path = store.config_path()
    issues = store.problems()
    return {
        "schema_version": effective["schema_version"],
        "settings": {
            key: effective[key]
            for key in ("dataset_dir", "models_dir", "download", "training", "ui")
        },
        "resolved": {
            # What the backend actually uses right now: the datasets root
            # is fixed at startup; the models dir re-resolves per call.
            "dataset_dir": str(config.DATASETS_DIR),
            "models_dir": str(config.models_dir()),
        },
        "config_path": str(path) if path is not None else None,
        "config_exists": path is not None and path.is_file(),
        "config_error": issues[0] if issues else None,
    }


@router.get("/settings")
def get_settings() -> dict:
    return _view()


@router.put("/settings")
async def put_settings(request: Request) -> dict:
    try:
        payload = await request.json()
    except ValueError:
        raise HTTPException(400, "request body must be a JSON object")
    before = store.effective()["dataset_dir"]
    try:
        updated = store.save(payload)
    except store.SettingsError as exc:
        raise HTTPException(400, str(exc))
    # Owned directories are created right away so the restart (or the next
    # job) lands on a ready path; failures surface via the preflight checks.
    for key in ("dataset_dir", "models_dir"):
        value = updated.get(key)
        if value:
            try:
                store.resolve_path(value).mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
    restart_required = []
    if "dataset_dir" in payload and (before or None) != (updated["dataset_dir"] or None):
        restart_required.append("dataset_dir")
    return {**_view(), "restart_required": restart_required}