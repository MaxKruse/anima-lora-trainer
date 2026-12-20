"""Prep pipeline stages: command construction, preflight and chaining."""

import sys
import uuid
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.backend import capabilities
from app.backend import config
from app.backend import jobs as jm
from app.backend.paths import dataset_dir
from app.backend.schemas import PrepRequest
from scripts.trash import TRASH_DIRNAME

router = APIRouter()
_PY = sys.executable


def _sidecar(component: str) -> str:
    if not capabilities.sidecar_available(component):
        binary = capabilities.SIDECARS[component]
        raise HTTPException(
            status_code=503,
            detail=(
                f"The {component} component is not included in this build: the "
                f"{binary} sidecar is missing from app/bin/. Other prep stages, "
                "validation and training still work; the release build includes "
                "it when its sidecar sources are available."
            ),
        )
    return str(capabilities.sidecar_path(component))


def _stage_command(req: PrepRequest, ds_dir: Path, stage: str) -> list[str] | None:
    """CLI command for one prep stage; None if the stage is unknown."""
    downloads = ds_dir / "downloads"
    scratch = ds_dir / ".scratch"
    img = ds_dir / "img"
    scripts = config.PROJECT_ROOT / "scripts"
    if stage == "extract":
        return [_PY, str(scripts / "unique_frames.py"), "extract",
                "--src", str(downloads), "--scratch", str(scratch)]
    if stage == "cluster":
        return [_PY, str(scripts / "unique_frames.py"), "cluster",
                "--scratch", str(scratch), "--target", str(req.cluster_target)]
    if stage == "materialize":
        return [_PY, str(scripts / "unique_frames.py"), "materialize",
                "--scratch", str(scratch), "--out", str(img)]
    if stage == "dedupe":
        cmd = [_PY, str(scripts / "dedupe_images.py"), str(ds_dir / req.dedupe_target)]
        if req.dedupe_apply:
            cmd.append("--apply")
        # The app never unlinks duplicates (0.12 data safety): drops go
        # to the dataset .trash batch. Even the dry run gets the flag so
        # its report matches what applying will do.
        cmd += ["--trash", "--trash-dir", str(ds_dir / TRASH_DIRNAME)]
        return cmd
    if stage == "crop":
        return [_PY, str(scripts / "crop_sweep.py"), str(img), "--seed", str(req.seed)]
    if stage == "enhance":
        # JPEG, not the resizer's AVIF default: training wants JPG and an
        # AVIF pass would force a second conversion at validate time.
        return [_sidecar("enhance"), str(img),
                "--codec", "jpeg", "--jpeg-quality", "8"]
    return None


def _stage_preflight_error(
    req: PrepRequest, ds_dir: Path, stage: str, earlier: set[str] = frozenset()
) -> str | None:
    """Why this stage cannot start yet; None if its prerequisites hold.

    `earlier` = stages requested before this one in the same chain: their
    outputs count even though they do not exist on disk yet (the post-download
    chain materialize -> dedupe(img) is the canonical case)."""
    if stage == "extract" and not (ds_dir / "downloads").is_dir():
        return "extract needs a downloads/ folder"
    if stage == "cluster" and not (ds_dir / ".scratch" / "index.csv").is_file() \
            and "extract" not in earlier:
        return "cluster needs the extract stage first"
    if stage == "materialize" and not (ds_dir / ".scratch" / "survivors.csv").is_file() \
            and "cluster" not in earlier:
        return "materialize needs the cluster stage first"
    if stage == "dedupe":
        target = ds_dir / req.dedupe_target
        if not target.is_dir() and not (req.dedupe_target == "img" and "materialize" in earlier):
            return f"dedupe needs {req.dedupe_target}/"
    if stage in ("crop", "enhance") and not (ds_dir / "img").is_dir() \
            and "materialize" not in earlier:
        return f"{stage} needs an img/ folder"
    return None


def _start_prep_chain(
    req: PrepRequest,
    ds_dir: Path,
    on_final: "Callable[[], None] | None" = None,
    eager: bool = True,
) -> "jm.Job":
    """Start a prep chain with visible per-stage and chain-level failures."""
    chain_id = f"prep-{uuid.uuid4().hex[:8]}"
    stages = list(req.stages)
    commands: list[tuple[str, list[str]]] = []
    for i, stage in enumerate(req.stages):
        try:
            cmd = _stage_command(req, ds_dir, stage)
        except HTTPException as e:
            if eager:
                raise
            return jm.start_failed_sidecar(
                "prep", f"prep chain ({req.dataset})", req.dataset,
                str(e.detail), chain_id, stages, i,
            )
        if cmd is None:
            if eager:
                raise HTTPException(400, f"unknown stage: {stage}")
            return jm.start_failed_sidecar(
                "prep", f"prep chain ({req.dataset})", req.dataset,
                f"unknown stage: {stage}", chain_id, stages, i,
            )
        if eager:
            err = _stage_preflight_error(req, ds_dir, stage, set(req.stages[:i]))
            if err:
                raise HTTPException(400, err)
        commands.append((stage, cmd))
    if not commands:
        raise HTTPException(400, "no stages selected")

    def fail(message: str) -> None:
        for job in jm.chain_jobs(chain_id):
            job.chain_error = message
            job.emit("status", view=job.view())

    def failed_stage(idx: int, message: str) -> "jm.Job":
        stage = stages[idx]
        job = jm.start_failed_sidecar(
            "prep", f"prep {stage} ({req.dataset})", req.dataset,
            message, chain_id, stages, idx,
        )
        fail(message)
        return job

    def start_stage(idx: int) -> "jm.Job | None":
        if idx >= len(commands):
            if on_final is not None:
                try:
                    on_final()
                except Exception as e:
                    fail(f"prep finalization failed: {e}")
            return None
        stage, cmd = commands[idx]
        if not eager:
            err = _stage_preflight_error(
                req, ds_dir, stage, {s for s, _ in commands[:idx]}
            )
            if err:
                return failed_stage(idx, f"prep chain stopped: {err}")
        job = jm.start_sidecar(
            "prep", f"prep {stage} ({req.dataset})", cmd, dataset=req.dataset,
            chain_id=chain_id, chain_stages=stages, chain_index=idx,
        )

        def finished(finished_job: "jm.Job") -> None:
            if finished_job.status == "completed":
                try:
                    start_stage(idx + 1)
                except Exception as e:
                    fail(f"prep chain failed: {e}")
            else:
                fail(f"prep {stage} failed: {finished_job.error or 'unknown error'}")

        job.on_finish = finished
        return job

    try:
        return start_stage(0)  # type: ignore[return-value]
    except Exception as e:
        return failed_stage(0, f"prep chain failed: {e}")


@router.post("/prep")
def prep_start(req: PrepRequest) -> dict:
    ds_dir = dataset_dir(req.dataset)
    first = _start_prep_chain(req, ds_dir)  # eager preflight; 400s on invalid setup
    return {"job_id": first.id, "stages": list(req.stages)}
