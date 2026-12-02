"""Studio backend entry point: serves the built frontend + JSON API.

Run from the project root:
    uv run --with fastapi --with uvicorn -m app.backend.main
(after `uv sync` the --with is no longer needed).
"""

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.backend import datasets as ds
from app.backend.config import DATASETS_DIR, FRONTEND_DIST, HOST, PORT

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    return {"ok": True}


@router.get("/datasets")
def datasets_list() -> list[dict]:
    return ds.list_datasets()


@router.get("/datasets/{name}")
def dataset_detail(name: str) -> dict:
    if not (DATASETS_DIR / name).is_dir():
        raise HTTPException(status_code=404, detail="dataset not found")
    return ds.scan_dataset(name)


app = FastAPI(title="Anima Studio")
# Tauri's webview can load the backend from a non-http origin; keep dev
# flexible. Same-origin in normal operation.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
app.include_router(router)

if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="static")
else:

    @app.get("/")
    def placeholder() -> dict:
        return {
            "error": "frontend not built yet",
            "hint": "cd app/web && bun install && bun run build",
        }


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
