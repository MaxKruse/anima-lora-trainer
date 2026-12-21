"""Training defaults preview and job start routes."""

import json
import math

from fastapi import APIRouter, HTTPException

from app.backend import config
from app.backend import datasets as ds
from app.backend import jobs as jm
from app.backend import preflight
from app.backend.job_errors import JobSpawnError, is_oom_error
from app.backend.paths import check_dataset_name
from app.backend.schemas import TrainRequest
from pydantic import ValidationError
from scripts.naming import PLAN_RUN_LABELS

router = APIRouter()

# Flat fields a run plan owns per run (conflict-checked in _validate_run_plan).
_PLAN_OWNED_FIELDS = ("lr", "max_steps")


def _run_labels(req: TrainRequest) -> list[str]:
    """Resolved labels per run (explicit or A, B, C...)."""
    labels = []
    for i, r in enumerate(req.runs):
        label = (r.label or "").strip()
        labels.append(
            label or (PLAN_RUN_LABELS[i] if i < len(PLAN_RUN_LABELS) else str(i + 1))
        )
    return labels


def _validate_run_plan(req: TrainRequest) -> None:
    """Reject flat step/LR conflicts and duplicate run labels."""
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


def _default_steps_for_request(req: TrainRequest) -> int:
    """Step budget for a request that leaves max_steps unset."""
    from app.backend import settings as settings_store
    from scripts.validation import scale_steps

    batch_size = req.batch_size or _type_default_batch_size(req.type)
    return scale_steps(settings_store.default_base_steps(req.type), batch_size)


def _run_plan_json(req: TrainRequest) -> str:
    """Serialize independent per-run step and LR overrides."""
    runs = []
    for label, r in zip(_run_labels(req), req.runs):
        d: dict = {"label": label}
        d["max_steps"] = r.max_steps if r.max_steps is not None else _default_steps_for_request(req)
        if r.learning_rate is not None:
            d["learning_rate"] = r.learning_rate
        runs.append(d)
    return json.dumps({"runs": runs})


def _build_train_args(req: TrainRequest) -> list[str]:
    """Map API params onto scripts/train.py CLI flags (only non-defaults)."""
    args = ["--type", req.type, "--dataset", str(config.DATASETS_DIR / req.dataset)]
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
        steps = req.max_steps if req.max_steps is not None else _default_steps_for_request(req)
        args += ["--max-steps", str(steps)]
    if req.optimizer is not None:
        args += ["--optimizer", req.optimizer]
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
    max_steps: int | None = None,
    learning_rate: float | None = None,
) -> dict:
    """Return the effective one-phase Automagic3 plan for a run preview."""
    if type not in ("character", "style", "concept"):
        raise HTTPException(400, "type must be character, style or concept")
    if batch_size < 1:
        raise HTTPException(400, "batch_size must be at least 1")
    if max_steps is not None and max_steps < 1:
        raise HTTPException(400, "max_steps must be at least 1")
    if learning_rate is not None and (
        not math.isfinite(learning_rate) or learning_rate <= 0
    ):
        raise HTTPException(400, "learning_rate must be a finite positive number")
    from app.backend import settings as settings_store
    from scripts.constants import CHARACTER_DEFAULTS, CONCEPT_DEFAULTS, STYLE_DEFAULTS
    from scripts.validation import build_training_phases, calculate_repeats, scale_steps

    if dataset:
        check_dataset_name(dataset)
    defaults = {
        "character": CHARACTER_DEFAULTS,
        "style": STYLE_DEFAULTS,
        "concept": CONCEPT_DEFAULTS,
    }[type]
    eff_steps = (
        max_steps
        if max_steps is not None
        else scale_steps(settings_store.default_base_steps(type), batch_size)
    )
    eff_lr = learning_rate if learning_rate is not None else defaults["learning_rate"]
    phases = build_training_phases(type, batch_size, eff_steps, eff_lr)

    repeats: int | None = None
    if dataset:
        num_images = ds.scan_dataset(dataset)["images"]
        if num_images > 0:
            repeats = calculate_repeats(num_images, batch_size, eff_steps)

    return {
        "network_dim": defaults["network_dim"],
        "alpha": defaults["network_alpha"],
        "learning_rate": eff_lr,
        "optimizer": defaults["optimizer"],
        "scheduler": defaults["scheduler"],
        "max_steps": eff_steps,
        "repeats": repeats,
        "phases": phases,
    }


def _start_train(req: TrainRequest) -> jm.Job:
    """Run the shared training gates and spawn the job."""
    check_dataset_name(req.dataset)
    ds_dir = config.DATASETS_DIR / req.dataset
    if not ds_dir.is_dir():
        raise HTTPException(status_code=404, detail="dataset not found")
    from scripts.cli_args import derive_lora_name
    from scripts.validation import check_validation

    if not check_validation(str(ds_dir)):
        raise HTTPException(
            status_code=400,
            detail="dataset not validated - run Validate on the dataset first",
        )
    # Readiness gate: missing base models or environment are setup problems
    # the user must see here (with the setup action), not as a failure that
    # only shows up in the job log.
    blockers = preflight.train_gate_blockers()
    if blockers:
        detail = "; ".join(f"{b.label}: {b.detail}" for b in blockers)
        raise HTTPException(
            400, f"not ready to train - {detail} (open Settings to fix this)"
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
        return jm.start_training(
            req.dataset, req.type, lora_name, args, request=req.model_dump()
        )
    except JobSpawnError as exc:
        raise HTTPException(500, str(exc)) from exc
    finally:
        # The slot is held only across the spawn (also on failure): from
        # here the live job itself answers 409 via reserve's liveness check.
        jm.release_train_slot()


@router.post("/train")
def train_start(req: TrainRequest) -> dict:
    job = _start_train(req)
    return {"job_id": job.id}


def _type_default_batch_size(training_type: object) -> int:
    from scripts.constants import CHARACTER_DEFAULTS, CONCEPT_DEFAULTS, STYLE_DEFAULTS

    defaults = {
        "character": CHARACTER_DEFAULTS,
        "style": STYLE_DEFAULTS,
        "concept": CONCEPT_DEFAULTS,
    }
    table = defaults.get(training_type if isinstance(training_type, str) else "")
    return int((table or CHARACTER_DEFAULTS)["batch_size"])


def _effective_batch_size(request: dict) -> int:
    batch = request.get("batch_size")
    if isinstance(batch, int) and not isinstance(batch, bool) and batch > 0:
        return batch
    return _type_default_batch_size(request.get("type"))


@router.post("/jobs/{job_id}/retry-lower")
def retry_lower_batch(job_id: str) -> dict:
    """Retry a failed OOM train job with half the effective batch size,
    reusing its saved request without re-running validation."""
    job = jm.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.kind != "train":
        raise HTTPException(400, "only failed training jobs can be retried")
    if job.status != "failed":
        raise HTTPException(
            409, f"job is {job.status} - only failed jobs can be retried"
        )
    if not is_oom_error(job.error):
        raise HTTPException(400, "the job did not fail with an out-of-memory error")
    if not isinstance(job.request, dict) or not job.request:
        raise HTTPException(
            400, "no saved training request for this job - start a new run"
        )
    request = dict(job.request)
    effective = _effective_batch_size(request)
    if effective <= 1:
        raise HTTPException(400, "batch size is already 1 - cannot lower it further")
    lowered = max(1, effective // 2)
    request["batch_size"] = lowered
    try:
        req = TrainRequest.model_validate(request)
    except ValidationError as exc:
        raise HTTPException(400, f"saved training request is invalid: {exc}") from exc
    new_job = _start_train(req)
    return {
        "job_id": new_job.id,
        "batch_size": lowered,
        "previous_batch_size": effective,
    }
