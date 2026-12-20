"""Dataset inspection, caption, validation and folder-open routes."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.backend import config
from app.backend import dataset_delete
from app.backend import datasets as ds
from app.backend import storage
from app.backend.paths import check_dataset_name, dataset_dir
from app.backend.platform_open import open_path
from app.backend.schemas import (
    CaptionRequest,
    CleanupRequest,
    DeleteDatasetRequest,
    ValidateRequest,
)

router = APIRouter()


@router.get("/datasets")
def datasets_list() -> list[dict]:
    return ds.list_datasets()


@router.get("/datasets/{name}")
def dataset_detail(name: str) -> dict:
    dataset_dir(name)
    return ds.scan_dataset(name)


@router.get("/datasets/{name}/images")
def dataset_images(name: str) -> dict:
    dataset_dir(name)
    return {"images": ds.list_images(name)}


@router.get("/datasets/{name}/file")
def dataset_file(name: str, p: str) -> FileResponse:
    check_dataset_name(name)
    path = ds.safe_dataset_path(name, p)
    if path is None:
        raise HTTPException(status_code=400, detail="bad or missing path")
    # FileResponse stats the file: etag + last-modified, so in-place
    # replacements (crop sweeps, validation conversions) revalidate.
    return FileResponse(path, headers={"cache-control": "no-cache"})


@router.get("/datasets/{name}/caption")
def dataset_caption(name: str, p: str) -> dict:
    check_dataset_name(name)
    return {"caption": ds.read_caption(name, p)}


@router.post("/datasets/{name}/caption")
def dataset_caption_write(name: str, req: CaptionRequest, p: str) -> dict:
    check_dataset_name(name)
    if ds.safe_dataset_path(name, p) is None:
        raise HTTPException(status_code=404, detail="image not found")
    return {"caption": ds.write_caption(name, p, req.caption)}


@router.post("/datasets/{name}/validate")
def dataset_validate(name: str, req: ValidateRequest) -> dict:
    ds_dir = dataset_dir(name)
    # Lazy import: pulls PIL and the validation helpers only when needed.
    from scripts.validation import validate_dataset as run_validation

    ok, warnings = run_validation(
        str(ds_dir),
        batch_size=req.batch_size,
        training_type=req.training_type,
    )
    return {
        "valid": ok,
        "warnings": warnings,
        "validation": ds.scan_dataset(name)["validation"],
    }


@router.get("/datasets/{name}/storage")
def dataset_storage(name: str) -> dict:
    """Per-area disk usage + drive free space (the cleanup confirmations
    and the storage panel read their counts/bytes from here)."""
    dataset_dir(name)  # 404 guard
    return storage.dataset_storage(name)


@router.get("/datasets/{name}/cleanup-plan")
def dataset_cleanup_plan(name: str, target: str) -> dict:
    """What a cleanup target would remove: counts, bytes, warnings."""
    return storage.cleanup_plan(name, target)


@router.post("/datasets/{name}/cleanup")
def dataset_cleanup(name: str, req: CleanupRequest) -> dict:
    """Run a cleanup action; 409 while a job references the dataset or a
    run is unfinished, 404 when there is nothing to clean."""
    return storage.run_cleanup(name, req.target)


@router.get("/datasets/{name}/delete-plan")
def dataset_delete_plan(name: str) -> dict:
    """What deletion frees and touches: the confirmation data shown
    before the typed-name prompt."""
    return dataset_delete.delete_plan(name)


@router.delete("/datasets/{name}")
def dataset_delete_route(name: str, req: DeleteDatasetRequest) -> dict:
    """Trash-backed dataset delete; 400 unless the typed name matches,
    409 while a job references the dataset."""
    return dataset_delete.delete_dataset(name, req.confirm_name)


@router.post("/datasets/{name}/open")
def dataset_open(name: str, p: str = "") -> dict:
    """Open the dataset root (or a subfolder under it) in the file manager."""
    ds_dir = dataset_dir(name)
    path = ds_dir
    if p:
        candidate = (ds_dir / p).resolve()
        resolved = ds_dir.resolve()
        if candidate != resolved and resolved not in candidate.parents:
            raise HTTPException(400, "path outside the dataset")
        path = candidate
    if not path.is_dir():
        raise HTTPException(404, "folder not found")
    open_path(path)
    return {"opened": str(path.relative_to(config.DATASETS_DIR))}
