"""Studio backend entry point: serves the built frontend + JSON API.

Run from the project root:
    uv run --with fastapi --with uvicorn -m app.backend.main
(after `uv sync` the --with is no longer needed).
"""

import math
import os
import sys

from fastapi import APIRouter, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.backend import config
from app.backend import jobs as jm
from app.backend.config import FRONTEND_DIST, HOST, PORT
from app.backend.routers import (
    capabilities_api,
    datasets_api,
    diagnostics_api,
    download,
    jobs_api,
    models_api,
    prep,
    presets_api,
    settings_api,
    training,
)
from app.backend.stdio import force_utf8_stdio
from app.backend.web_static import StudioStaticFiles

# The desktop app launches without a console: piped stdio would fall back to
# the locale codepage and crash on the CLI layer's glyphs (validate 500).
# Force UTF-8 before anything prints; job children inherit the env fix.
force_utf8_stdio()

router = APIRouter()


@router.get("/health")
def health() -> dict:
    """Cheap identity payload for the desktop shell's port probe (0.15).

    Deliberately no torch/about imports: health is polled frequently, and
    the shell decides adoption vs. port conflict from these identity fields.
    """
    return {
        "ok": True,
        "service": "anima-studio",
        "version": os.environ.get("ANIMA_APP_VERSION") or "dev",
        "pid": os.getpid(),
        "project_root": str(config.PROJECT_ROOT),
        "data_dir": os.environ.get("ANIMA_DATA_DIR") or None,
        "datasets_dir": str(config.DATASETS_DIR),
        "jobs_dir": str(config.JOBS_DIR),
    }


app = FastAPI(title="Anima Studio")


@app.exception_handler(RequestValidationError)
def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """422 in the standard detail shape, but non-finite floats echoed as
    strings: NaN/inf are not JSON-serializable and Starlette renders
    responses with allow_nan=False, so the default handler would crash the
    response (500) instead of answering 422 for e.g. lr=NaN."""
    detail = jsonable_encoder(exc.errors())
    for err in detail:
        if isinstance(err.get("input"), float) and not math.isfinite(err["input"]):
            err["input"] = repr(err["input"])
    return JSONResponse(status_code=422, content={"detail": detail})


# Surface runs interrupted by a previous backend restart (read-only
# entries): persisted job records first (0.13), then the manifest scan
# for runs the records do not cover.
# Job artifacts (cancel files, records, per-job logs) live under the data
# root when the shell hands it over, else the repo's jobs/ (config.JOBS_DIR).
config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
jm.load_persisted_jobs()
# Clear dead job-*.json artifacts of the old manifest scheme; .cancel files
# and everything else in the jobs dir survive.
jm.sweep_stale_artifacts()
# Only the app's own origins may call the API: Tauri's WebView2 serves the
# frontend from http://tauri.localhost, plus the backend's own port for dev.
# Any other origin gets no CORS headers, so state-changing endpoints are
# same-origin only now (the browser blocks cross-site requests outright).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://tauri.localhost",
        "http://localhost:10200",
        "http://127.0.0.1:10200",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)
for area in (
    router,
    capabilities_api.router,
    datasets_api.router,
    training.router,
    prep.router,
    download.router,
    jobs_api.router,
    settings_api.router,
    models_api.router,
    presets_api.router,
    diagnostics_api.router,
):
    app.include_router(area, prefix="/api")

if FRONTEND_DIST.is_dir():
    app.mount(
        "/", StudioStaticFiles(directory=FRONTEND_DIST, html=True), name="static"
    )
else:

    @app.get("/")
    def placeholder() -> dict:
        return {
            "error": "frontend not built yet",
            "hint": "cd app/web && bun install && bun run build",
        }


def main() -> None:
    import uvicorn

    print(f"[studio] datasets dir: {config.DATASETS_DIR}", file=sys.stderr)
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
