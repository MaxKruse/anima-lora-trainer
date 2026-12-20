"""Dataset deletion: typed confirmation, trash-backed move, stale refs.

`DELETE /api/datasets/<name>` refuses while any job references the
dataset, requires the typed name to confirm, and moves the whole folder
into the datasets root's `.trash/` batch (restorable via
`scripts/trash.restore_batch`, docs/adr/0004) instead of unlinking.
Validation markers live inside the dataset and leave with it; the stale
job records and the last-dataset UI hint are dropped explicitly.
"""

from fastapi import HTTPException

from app.backend import config
from app.backend import settings as settings_store
from app.backend import storage
from app.backend.paths import dataset_dir
from scripts.trash import TRASH_DIRNAME, TrashBatch


def _jobs_for(name: str) -> list:
    from app.backend import jobs as jm

    return [j for j in jm.list_jobs() if j.dataset == name]


def _active_jobs(name: str) -> list:
    return [
        j for j in _jobs_for(name) if j.status in ("starting", "running")
    ]


def delete_plan(name: str) -> dict:
    """What deletion will free and what it touches - the confirmation
    data shown before the typed-name prompt."""
    dataset_dir(name)  # 404 guard
    view = storage.dataset_storage(name)
    active = _active_jobs(name)
    return {
        "name": name,
        "bytes": view["total_bytes"],
        "areas": view["areas"],
        "disk_free_bytes": view["disk_free_bytes"],
        "jobs": len(_jobs_for(name)),
        "blocked": "a job is running for this dataset" if active else None,
        "trash_dir": str(config.DATASETS_DIR / TRASH_DIRNAME),
    }


def _clear_last_dataset(name: str) -> None:
    """Best-effort: dev runs have no settings file at all, and a stale UI
    hint is not worth failing a completed delete over."""
    try:
        if settings_store.config_path() is None:
            return
        raw = settings_store.load_raw()
        ui = raw.get("ui")
        if isinstance(ui, dict) and ui.get("last_dataset") == name:
            settings_store.save({"ui": {"last_dataset": None}})
    except Exception:
        pass


def delete_dataset(name: str, confirm_name: str) -> dict:
    ds_dir = dataset_dir(name)  # 404 after the traversal guard
    if confirm_name != name:
        raise HTTPException(400, "typed name does not match the dataset")
    if _active_jobs(name):
        raise HTTPException(409, "a job is running for this dataset - cancel it first")
    batch = TrashBatch(config.DATASETS_DIR / TRASH_DIRNAME)
    batch.add(ds_dir, config.DATASETS_DIR)
    batch.finish()
    from app.backend import jobs as jm

    jobs_removed = jm.remove_jobs_for_dataset(name)
    _clear_last_dataset(name)
    return {
        "deleted": name,
        "trash_dir": str(batch.dir),
        "bytes": batch.bytes,
        "jobs_removed": jobs_removed,
    }