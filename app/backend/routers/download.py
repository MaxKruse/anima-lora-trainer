"""Dataset download route that chains the prep pipeline on success."""

from fastapi import APIRouter, HTTPException

from app.backend import config
from app.backend import jobs as jm
from app.backend import settings as settings_store
from app.backend.job_errors import JobSpawnError
from app.backend.platform_open import open_path
from app.backend.routers.prep import _sidecar, _start_prep_chain
from app.backend.schemas import DownloadRequest, PrepRequest

router = APIRouter()

RULE34_ACCOUNT_OPTIONS_URL = "https://rule34.xxx/index.php?page=account&s=options"


def _rule34_credentials() -> tuple[str, str]:
    download = settings_store.effective()["download"]
    api_key = (download.get("rule34_api_key") or "").strip()
    user_id = (download.get("rule34_user_id") or "").strip()
    if not api_key or not user_id:
        raise HTTPException(
            400,
            "Rule34 API credentials are not configured. Add your own rule34.xxx "
            "API key and user ID in Settings > Download defaults. Get them at "
            f"{RULE34_ACCOUNT_OPTIONS_URL} (Account > Options > API Access "
            "Credentials: check Generate New Key and click Save).",
        )
    return api_key, user_id


@router.post("/download")
def download_start(req: DownloadRequest) -> dict:
    ds_dir = config.DATASETS_DIR / req.dataset
    if ds_dir.exists() and not ds_dir.is_dir():
        raise HTTPException(409, "dataset path is not a folder")
    if jm.active_jobs_for_dataset(req.dataset):
        raise HTTPException(409, "a job is running for this dataset")
    out = ds_dir / "downloads"
    exe = _sidecar("download")
    api_key, user_id = _rule34_credentials()
    download_settings = settings_store.effective()["download"]
    per_minute = (
        req.per_minute
        if req.per_minute is not None
        else int(download_settings["rate_limit"])
    )
    max_files = (
        req.max_files
        if req.max_files is not None
        else int(download_settings["max_files"])
    )
    args = [
        exe, req.query,
        "-o", str(out),
        "-p", str(per_minute),
        "--parallel-downloads", str(req.parallel),
        "--max-page", str(req.max_pages),
        "--max-pid", str(max_files),
    ]
    if req.blocked_tags:
        args += ["--blocked-tags", ",".join(req.blocked_tags)]
    if req.caption_file:
        args.append("--caption-file")
    if req.dryrun:
        args.append("--dryrun")
    try:
        job = jm.start_sidecar(
            "download",
            f"download {req.dataset}",
            args,
            dataset=req.dataset,
            extra_env={"RULE34_API_KEY": api_key, "RULE34_USER_ID": user_id},
        )
    except JobSpawnError as exc:
        raise HTTPException(500, str(exc)) from exc
    if not req.dryrun:
        # Post-download pipeline: frame-extract the media, cluster-drop
        # near-duplicate frames, materialize the unique ones into img/,
        # pixel-dedupe the result, then open the folder.
        prep = PrepRequest(
            dataset=req.dataset,
            stages=["extract", "cluster", "materialize", "dedupe"],
            dedupe_target="img",
            dedupe_apply=True,
        )

        def after_download(j: "jm.Job") -> None:
            if j.status != "completed":
                return
            _start_prep_chain(
                prep,
                ds_dir,
                on_final=lambda: open_path(ds_dir / "img"),
                eager=False,
            )

        job.on_finish = after_download
    return {"job_id": job.id}
