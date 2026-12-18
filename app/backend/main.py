"""Studio backend entry point: serves the built frontend + JSON API.

Run from the project root:
    uv run --with fastapi --with uvicorn -m app.backend.main
(after `uv sync` the --with is no longer needed).
"""

import json
import math
import os
import re
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.backend import datasets as ds
from app.backend import jobs as jm
from app.backend.config import (
    BIN_DIR,
    DATASETS_DIR,
    FRONTEND_DIST,
    HOST,
    PORT,
    PROJECT_ROOT,
)
from app.backend.stdio import force_utf8_stdio

# The desktop app launches without a console: piped stdio would fall back to
# the locale codepage and crash on the CLI layer's glyphs (validate 500).
# Force UTF-8 before anything prints; job children inherit the env fix.
force_utf8_stdio()


router = APIRouter(prefix="/api")


class ValidateRequest(BaseModel):
    training_type: str = "character"
    batch_size: int = 4
    strategy: str | None = None


class CaptionRequest(BaseModel):
    caption: str


@router.get("/health")
def health() -> dict:
    return {"ok": True}


@router.get("/datasets")
def datasets_list() -> list[dict]:
    return ds.list_datasets()


_DATASET_NAME_DRIVE = re.compile(r"^[A-Za-z]:")


def _check_dataset_name(name: str) -> None:
    """Reject dataset names that could escape DATASETS_DIR (400).

    '.'/'..' climb out of the datasets root; separators and drive-letter
    prefixes point somewhere else entirely. Every /api/datasets/<name>
    route runs this first - the routes are where a browser can steer the
    name (ds.safe_dataset_path roots at DATASETS_DIR / name unchecked).
    """
    if (
        name in (".", "..")
        or "/" in name
        or "\\" in name
        or _DATASET_NAME_DRIVE.match(name)
    ):
        raise HTTPException(400, "invalid dataset name")


@router.get("/datasets/{name}")
def dataset_detail(name: str) -> dict:
    _check_dataset_name(name)
    if not (DATASETS_DIR / name).is_dir():
        raise HTTPException(status_code=404, detail="dataset not found")
    return ds.scan_dataset(name)


@router.get("/datasets/{name}/images")
def dataset_images(name: str) -> dict:
    _check_dataset_name(name)
    if not (DATASETS_DIR / name).is_dir():
        raise HTTPException(status_code=404, detail="dataset not found")
    return {"images": ds.list_images(name)}


@router.get("/datasets/{name}/file")
def dataset_file(name: str, p: str) -> FileResponse:
    _check_dataset_name(name)
    path = ds.safe_dataset_path(name, p)
    if path is None:
        raise HTTPException(status_code=400, detail="bad or missing path")
    # FileResponse stats the file: etag + last-modified, so in-place
    # replacements (crop sweeps, validation conversions) revalidate.
    return FileResponse(path, headers={"cache-control": "no-cache"})


@router.get("/datasets/{name}/caption")
def dataset_caption(name: str, p: str) -> dict:
    _check_dataset_name(name)
    return {"caption": ds.read_caption(name, p)}


@router.post("/datasets/{name}/caption")
def dataset_caption_write(name: str, req: CaptionRequest, p: str) -> dict:
    _check_dataset_name(name)
    if ds.safe_dataset_path(name, p) is None:
        raise HTTPException(status_code=404, detail="image not found")
    return {"caption": ds.write_caption(name, p, req.caption)}


@router.post("/datasets/{name}/validate")
def dataset_validate(name: str, req: ValidateRequest) -> dict:
    _check_dataset_name(name)
    if not (DATASETS_DIR / name).is_dir():
        raise HTTPException(status_code=404, detail="dataset not found")
    # Lazy import: pulls PIL and the validation helpers only when needed.
    from scripts.validation import validate_dataset as run_validation

    ok, warnings = run_validation(
        str(DATASETS_DIR / name),
        batch_size=req.batch_size,
        training_type=req.training_type,
        strategy=req.strategy if req.training_type == "concept" else None,
    )
    return {
        "valid": ok,
        "warnings": warnings,
        "validation": ds.scan_dataset(name)["validation"],
    }


class RunSpec(BaseModel):
    """One A/B/C... run of a plan: per-run overrides on top of the plan."""

    # The label becomes <Name>-<Label> (cancel files, output dirs), so it
    # must stay file-name-safe; the trainer's _parse_run_plan enforces the
    # same charset.
    label: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,16}$")
    optimizer: str | None = None
    scheduler: str | None = None
    max_steps: int | None = None
    learning_rate: float | None = None
    strategy: Literal["constant", "cosine-floor", "cosine-restarts"] | None = None

    @field_validator("learning_rate")
    @classmethod
    def _finite_learning_rate(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("learning_rate must be a finite number")
        return v


class TrainRequest(BaseModel):
    dataset: str
    type: Literal["character", "style", "concept"]
    name: str | None = None
    network_dim: int | None = None
    alpha: float | None = None
    lr: float | None = None
    batch_size: int | None = None
    max_steps: int | None = None
    optimizer: str | None = None
    scheduler: str | None = None
    repeats: int | None = None
    strategy: Literal["constant", "cosine-floor", "cosine-restarts"] | None = None
    rebalance: bool | None = None  # None = default (on); False → --no-rebalance-buckets
    vae_2d: bool | None = None  # None = default (on); False → --no-qwen-image-vae-2d
    compile: bool | None = None  # None = default (off); True → --compile
    no_gradient_checkpointing: bool = False
    no_cache_latents: bool = False
    # A/B/C... comparison runs. When present, each run is trained
    # sequentially (one LoRA per run) and the flat per-run fields
    # (lr/optimizer/scheduler/max_steps/strategy) must be absent.
    runs: list[RunSpec] = []

    @field_validator("lr")
    @classmethod
    def _finite_lr(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("lr must be a finite number")
        return v

    @field_validator("name")
    @classmethod
    def _safe_lora_name(cls, v: str | None) -> str | None:
        # The name becomes the output file stem and the cancel-file name:
        # path separators and Windows-illegal chars must fail here, not
        # after hours of GPU time.
        if v is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", v):
            raise ValueError(
                "name: letters, digits, _ and - only, 1-64 characters"
            )
        return v


_PLAN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Flat fields a run plan owns per run (conflict-checked in _validate_run_plan).
_PLAN_OWNED_FIELDS = ("lr", "max_steps", "optimizer", "scheduler", "strategy")


def _run_labels(req: TrainRequest) -> list[str]:
    """Resolved labels per run (explicit or A, B, C...)."""
    labels = []
    for i, r in enumerate(req.runs):
        label = (r.label or "").strip()
        labels.append(label or (_PLAN_LABELS[i] if i < len(_PLAN_LABELS) else str(i + 1)))
    return labels


def _validate_run_plan(req: TrainRequest) -> None:
    """Reject run-plan combinations the trainer would reject anyway (400s)."""
    from scripts.validation import is_automagic3_optimizer

    bad = [f for f in _PLAN_OWNED_FIELDS if getattr(req, f) is not None]
    if bad:
        raise HTTPException(
            400,
            "the run plan defines " + ", ".join(bad)
            + " per run - do not also set them at plan level",
        )
    labels = _run_labels(req)
    dupes = {label for label in labels if labels.count(label) > 1}
    if dupes:
        raise HTTPException(400, f"duplicate run label(s): {', '.join(sorted(dupes))}")
    for label, r in zip(labels, req.runs):
        if req.type == "concept":
            if r.strategy is None:
                raise HTTPException(
                    400,
                    f"concept run {label!r} needs a strategy "
                    "(constant / cosine-floor / cosine-restarts)",
                )
            if is_automagic3_optimizer(r.optimizer):
                raise HTTPException(
                    400,
                    f"concept run {label!r}: Automagic3 is not supported for "
                    "concept training (strategies own the LR schedule)",
                )
        elif r.strategy is not None:
            raise HTTPException(
                400, f"run {label!r}: strategy is concept-only, but type is {req.type}"
            )


def _run_plan_json(req: TrainRequest) -> str:
    """Serialize the run plan for --run-plan (labels resolved, phases built).

    Each run becomes an explicit phase list. Character/style runs resolve
    their max_steps / learning_rate / scheduler into a one-element phase -
    an A/B comparison run is single-phase - with empty fields falling back
    to the type's auto step budget and defaults. Concept runs carry the
    strategy and let the trainer derive the phase schedule.
    """
    from scripts.constants import CHARACTER_DEFAULTS, STYLE_DEFAULTS
    from scripts.validation import calculate_max_steps

    batch_size = req.batch_size if req.batch_size is not None else 4
    runs = []
    for label, r in zip(_run_labels(req), req.runs):
        d: dict = {"label": label}
        if r.optimizer is not None:
            d["optimizer"] = r.optimizer
        if req.type == "concept":
            # The strategy owns the schedule; the trainer derives the phase.
            d["strategy"] = r.strategy
        else:
            defaults = (
                CHARACTER_DEFAULTS if req.type == "character" else STYLE_DEFAULTS
            )
            steps = (
                r.max_steps
                if r.max_steps is not None
                else calculate_max_steps(batch_size, req.type, None)
            )
            lr = (
                r.learning_rate
                if r.learning_rate is not None
                else defaults["learning_rate"]
            )
            sched = (
                r.scheduler if r.scheduler is not None else defaults["scheduler"]
            )
            d["phases"] = [
                {"steps": steps, "learning_rate": lr, "scheduler": sched}
            ]
        runs.append(d)
    return json.dumps({"runs": runs})


def _build_train_args(req: TrainRequest) -> list[str]:
    """Map API params onto scripts/train.py CLI flags (only non-defaults)."""
    args = ["--type", req.type, "--dataset", str(DATASETS_DIR / req.dataset)]
    if req.name:
        args += ["--name", req.name]
    if req.network_dim is not None:
        args += ["--network-dim", str(req.network_dim)]
    if req.alpha is not None:
        args += ["--alpha", str(req.alpha)]
    if req.batch_size is not None:
        args += ["--bs", str(req.batch_size)]
    if req.repeats is not None:
        args += ["--repeats", str(req.repeats)]
    if req.runs:
        _validate_run_plan(req)
        args += ["--run-plan", _run_plan_json(req)]
    else:
        # Legacy flat single-run form.
        if req.lr is not None:
            args += ["--lr", f"{req.lr}"]
        if req.max_steps is not None:
            args += ["--max-steps", str(req.max_steps)]
        if req.optimizer is not None:
            args += ["--optimizer", req.optimizer]
        if req.scheduler is not None:
            args += ["--scheduler", req.scheduler]
        if req.strategy is not None:
            args += ["--strategy", req.strategy]
    if req.rebalance is False:
        args += ["--no-rebalance-buckets"]
    if req.vae_2d is False:
        args += ["--no-qwen-image-vae-2d"]
    if req.compile is True:
        args += ["--compile"]
    if req.no_gradient_checkpointing:
        args += ["--no-gradient-checkpointing"]
    if req.no_cache_latents:
        args += ["--no-cache-latents"]
    return args


@router.get("/defaults")
def train_defaults(
    type: str = "character",
    dataset: str | None = None,
    batch_size: int = 4,
    strategy: str | None = None,
    optimizer: str | None = None,
    max_steps: int | None = None,
    learning_rate: float | None = None,
    scheduler: str | None = None,
    single_phase: bool = False,
) -> dict:
    """Effective training defaults for one (planned) run.

    Computed with the same functions the training run uses, so the UI shows
    exactly what the run would do. The optional ``optimizer``/``max_steps``/
    ``learning_rate``/``scheduler``/``strategy`` override the type defaults
    the same way a run-plan entry does (the Train page previews each run
    with it); an invalid combination answers 400 instead of 500.
    ``single_phase`` previews a run-plan A/B entry: one phase over the whole
    budget instead of the type's multi-phase plan.
    """
    if type not in ("character", "style", "concept"):
        raise HTTPException(400, "type must be character, style or concept")
    from scripts.constants import (
        CHARACTER_DEFAULTS,
        CONCEPT_DEFAULTS,
        CONCEPT_STRATEGIES,
        STYLE_DEFAULTS,
    )
    from scripts.validation import (
        build_training_phases,
        calculate_concept_steps,
        calculate_max_steps,
        calculate_repeats,
    )

    defaults = {
        "character": CHARACTER_DEFAULTS,
        "style": STYLE_DEFAULTS,
        "concept": CONCEPT_DEFAULTS,
    }[type]

    eff_steps: int | None
    eff_scheduler: str | None
    if type == "concept":
        if strategy is not None and strategy not in CONCEPT_STRATEGIES:
            raise HTTPException(400, f"unknown strategy: {strategy}")
        eff_steps = max_steps if max_steps is not None else (
            calculate_max_steps(batch_size, type, strategy) if strategy else None
        )
        eff_scheduler = None  # the strategy owns the schedule
    else:
        eff_steps = max_steps if max_steps is not None else calculate_max_steps(
            batch_size, type
        )
        eff_scheduler = scheduler or defaults["scheduler"]
    eff_lr = learning_rate if learning_rate is not None else defaults["learning_rate"]
    eff_optimizer = optimizer or defaults["optimizer"]

    phases: list[dict] = []
    if eff_steps is not None:
        if single_phase and type != "concept":
            # Run-plan A/B preview: one phase over the whole budget (one
            # kohya run per plan entry), not the type's multi-phase plan.
            phases = [
                {
                    "steps": eff_steps,
                    "learning_rate": eff_lr,
                    "scheduler": eff_scheduler or "cosine",
                    "init_from_previous": False,
                }
            ]
        else:
            try:
                phases = build_training_phases(
                    type, batch_size, eff_steps, eff_lr,
                    eff_scheduler or "cosine", strategy, eff_optimizer,
                )
            except ValueError as e:
                raise HTTPException(400, str(e))

    repeats: int | None = None
    if dataset and eff_steps is not None:
        num_images = ds.scan_dataset(dataset)["images"]
        if num_images > 0:
            repeats = calculate_repeats(num_images, batch_size, eff_steps)

    resp: dict = {
        "network_dim": defaults["network_dim"],
        "alpha": defaults["network_alpha"],
        "learning_rate": eff_lr,
        "optimizer": eff_optimizer,
        "scheduler": eff_scheduler,
        "max_steps": eff_steps,
        "repeats": repeats,
        "phases": phases,
    }
    if type == "concept":
        resp["concept_budgets"] = {
            s: calculate_concept_steps(s, batch_size) for s in CONCEPT_STRATEGIES
        }
    return resp


@router.post("/train")
def train_start(req: TrainRequest) -> dict:
    ds_dir = DATASETS_DIR / req.dataset
    if not ds_dir.is_dir():
        raise HTTPException(status_code=404, detail="dataset not found")
    from scripts.cli_args import derive_lora_name
    from scripts.validation import check_validation

    if not check_validation(str(ds_dir)):
        raise HTTPException(
            status_code=400,
            detail="dataset not validated - run Validate on the dataset first",
        )
    lora_name = req.name or derive_lora_name(req.dataset, req.type)
    args = _build_train_args(req)  # 400s on invalid plans before the slot is touched
    # Atomic one-GPU gate: check+reserve under one lock, so two concurrent
    # POSTs cannot both pass. The slot is held only across the spawn; from
    # then on the live job itself answers 409.
    if not jm.reserve_train_slot():
        raise HTTPException(
            status_code=409, detail="a training job is already running (one GPU)"
        )
    try:
        job = jm.start_training(req.dataset, req.type, lora_name, args)
    finally:
        # The slot is held only across the spawn (also on failure): from
        # here the live job itself answers 409 via reserve's liveness check.
        jm.release_train_slot()
    return {"job_id": job.id}


class DownloadRequest(BaseModel):
    dataset: str  # new dataset folder name
    query: str  # username, comma-separated queries, or URL file path
    per_minute: int = 2400
    parallel: int = 8
    max_pages: int = 300
    max_files: int = 1000
    blocked_tags: list[str] = ["vore", "gore", "scat"]
    caption_file: bool = False
    dryrun: bool = False


class PrepRequest(BaseModel):
    dataset: str
    stages: list[str]  # ordered: extract, cluster, materialize, dedupe, crop, enhance
    dedupe_target: Literal["downloads", "img"] = "downloads"
    dedupe_apply: bool = True
    cluster_target: int = 500
    seed: int = 42


def _sidecar(name: str) -> str:
    exe = BIN_DIR / (f"{name}.exe" if os.name == "nt" else name)
    if not exe.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"sidecar {name} missing in app/bin - rebuild it from tools/",
        )
    return str(exe)


_PY = sys.executable


def _stage_command(req: PrepRequest, ds_dir: Path, stage: str) -> list[str] | None:
    """CLI command for one prep stage; None if the stage is unknown."""
    downloads = ds_dir / "downloads"
    scratch = ds_dir / ".scratch"
    img = ds_dir / "img"
    scripts = PROJECT_ROOT / "scripts"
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
        return cmd
    if stage == "crop":
        return [_PY, str(scripts / "crop_sweep.py"), str(img), "--seed", str(req.seed)]
    if stage == "enhance":
        # JPEG, not the resizer's AVIF default: training wants JPG and an
        # AVIF pass would force a second conversion at validate time.
        return [_sidecar("rust-image-resizer"), str(img),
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
            job.emit("status", view=job.view(include_logs=False))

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


def _open_path(path: Path) -> None:
    """Open a folder in the platform file manager."""
    if os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@router.post("/prep")
def prep_start(req: PrepRequest) -> dict:
    ds_dir = DATASETS_DIR / req.dataset
    if not ds_dir.is_dir():
        raise HTTPException(404, "dataset not found")
    first = _start_prep_chain(req, ds_dir)  # eager preflight; 400s on invalid setup
    return {"job_id": first.id, "stages": list(req.stages)}


@router.post("/download")
def download_start(req: DownloadRequest) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_\- ]{1,64}", req.dataset):
        raise HTTPException(400, "dataset name: letters, digits, _ - space only")
    ds_dir = DATASETS_DIR / req.dataset
    if (ds_dir / "img").is_dir() or (ds_dir / "downloads").is_dir() or (ds_dir / ".scratch").is_dir():
        raise HTTPException(409, "dataset already has data - pick another name")
    out = ds_dir / "downloads"
    exe = _sidecar("rust34-downloader")
    args = [
        exe, req.query,
        "-o", str(out),
        "-p", str(req.per_minute),
        "--parallel-downloads", str(req.parallel),
        "--max-page", str(req.max_pages),
        "--max-pid", str(req.max_files),
    ]
    if req.blocked_tags:
        args += ["--blocked-tags", ",".join(req.blocked_tags)]
    if req.caption_file:
        args.append("--caption-file")
    if req.dryrun:
        args.append("--dryrun")
    job = jm.start_sidecar("download", f"download {req.dataset}", args, dataset=req.dataset)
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
                on_final=lambda: _open_path(ds_dir / "img"),
                eager=False,
            )

        job.on_finish = after_download
    return {"job_id": job.id}


@router.post("/datasets/{name}/open")
def dataset_open(name: str, p: str = "") -> dict:
    """Open the dataset root (or a subfolder under it) in the file manager."""
    _check_dataset_name(name)
    ds_dir = DATASETS_DIR / name
    if not ds_dir.is_dir():
        raise HTTPException(404, "dataset not found")
    path = ds_dir
    if p:
        candidate = (ds_dir / p).resolve()
        resolved = ds_dir.resolve()
        if candidate != resolved and resolved not in candidate.parents:
            raise HTTPException(400, "path outside the dataset")
        path = candidate
    if not path.is_dir():
        raise HTTPException(404, "folder not found")
    _open_path(path)
    return {"opened": str(path.relative_to(DATASETS_DIR))}


@router.get("/jobs")
def jobs_list() -> list[dict]:
    return [j.view() for j in jm.list_jobs()]


@router.post("/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> dict:
    if not jm.cancel_job(job_id):
        raise HTTPException(status_code=409, detail="job is not running")
    return {"cancelled": True}


@router.get("/jobs/{job_id}/stream")
def job_stream(job_id: str, after: int = 0) -> StreamingResponse:
    """SSE: log lines + status snapshots (1 Hz; loss every 4th)."""
    job = jm.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    def gen():
        seq = after
        while True:
            new = job.events_after(seq)
            for e in new:
                seq = e["seq"]
                yield f"data: {json.dumps(e)}\n\n"
            if job.finished_at is not None and seq >= job.event_count():
                yield f"data: {json.dumps({'type': 'done', 'status': job.status})}\n\n"
                return
            job.wait_for_events(seq, 1.5)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
    )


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


# Surface runs interrupted by a previous backend restart (read-only entries).
jm.scan_disk_jobs()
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

    print(f"[studio] datasets dir: {DATASETS_DIR}", file=sys.stderr)
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
