"""Stage plans: sequential continuation training of one LoRA.

A stage plan is a list of stages that train the same LoRA one after another.
Each stage's ``max_steps`` is the number of *additional* steps it adds on top
of the previous stage; ``learning_rate`` optionally resets the optimizer's
learning rate at the start of that stage. Each stage can also select its own
optimizer and (for the AdamW optimizers) learning-rate scheduler. The
Automagic optimizers are self-adaptive and ignore the scheduler.

The LoRA weights always carry over between stages. The optimizer state carries
over while the optimizer type stays the same; switching optimizer type starts
a fresh optimizer. A stage scheduler runs over that stage's own steps.
"""

import json
import math
from typing import Any

from scripts.constants import LEARNING_RATE_MAX, LEARNING_RATE_MIN

# API/CLI keys mapped to the optimizer_type names kohya-ss understands.
OPTIMIZERS = {
    "automagic3": "Automagic3",
    "automagic5": "Automagic5",
    "adamw": "AdamW",
    "adamw8bit": "AdamW8bit",
}
SELF_ADAPTIVE_OPTIMIZERS = ("Automagic3", "Automagic5")

# Scheduler names supported by kohya-ss's get_scheduler_fix for AdamW.
SCHEDULERS = (
    "constant",
    "constant_with_warmup",
    "linear",
    "cosine",
    "cosine_with_restarts",
    "polynomial",
    "inverse_sqrt",
    "cosine_with_min_lr",
    "warmup_stable_decay",
)
SCHEDULER_FIELDS = (
    "lr_warmup_steps",
    "lr_decay_steps",
    "lr_scheduler_num_cycles",
    "lr_scheduler_power",
    "lr_scheduler_timescale",
    "lr_scheduler_min_lr_ratio",
)
SCHEDULER_DEFAULTS = {
    "lr_warmup_steps": 0,
    "lr_decay_steps": 0,
    "lr_scheduler_num_cycles": 1,
    "lr_scheduler_power": 1.0,
    "lr_scheduler_timescale": None,
    "lr_scheduler_min_lr_ratio": None,
}

_STAGE_FIELDS = (
    "max_steps",
    "learning_rate",
    "optimizer",
    "scheduler",
    *SCHEDULER_FIELDS,
)
_PLAN_FIELDS = ("stages",)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def scheduler_defaults(scheduler: str) -> dict[str, Any]:
    """Effective defaults for the scheduler's parameters."""
    defaults = dict(SCHEDULER_DEFAULTS)
    if scheduler == "cosine_with_min_lr":
        defaults["lr_scheduler_min_lr_ratio"] = 0.1
    elif scheduler == "warmup_stable_decay":
        defaults["lr_scheduler_min_lr_ratio"] = 0.0
    return defaults


def canonical_optimizer(value: str) -> str:
    """Map an optimizer key or kohya display name to the display name."""
    if not isinstance(value, str):
        raise ValueError("optimizer must be a string.")
    key = value.strip().lower()
    if key in OPTIMIZERS:
        return OPTIMIZERS[key]
    if value in OPTIMIZERS.values():
        return value
    raise ValueError(
        f"unsupported optimizer {value!r} (expected one of: {', '.join(OPTIMIZERS)})."
    )


def _validate_scheduler_parameter(field: str, value: Any, label: str) -> Any:
    if field in ("lr_warmup_steps", "lr_decay_steps"):
        if not _is_number(value) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{label}: {field} must be a finite number >= 0.")
        return value
    if field == "lr_scheduler_num_cycles":
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label}: {field} must be a positive integer.")
        return value
    if field == "lr_scheduler_power":
        if not _is_number(value) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label}: {field} must be a finite number > 0.")
        return float(value)
    if field == "lr_scheduler_timescale":
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label}: {field} must be a positive integer.")
        return value
    if field == "lr_scheduler_min_lr_ratio":
        if not _is_number(value) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{label}: {field} must be a finite number in [0, 1].")
        return float(value)
    return value


def parse_stage_plan(raw: str) -> list[dict[str, Any]]:
    """Parse and validate a ``--stage-plan`` JSON string."""
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"stage plan is not valid JSON: {e}") from None
    if not isinstance(plan, dict) or not isinstance(plan.get("stages"), list):
        raise ValueError(
            'stage plan must be {"stages": [ {...}, ... ]} with at least one stage.'
        )
    unknown_plan = set(plan) - set(_PLAN_FIELDS)
    if unknown_plan:
        raise ValueError(
            f"stage plan has unsupported field(s): {', '.join(sorted(unknown_plan))}."
        )
    if not plan["stages"]:
        raise ValueError("stage plan must have at least one stage.")

    stages: list[dict[str, Any]] = []
    for i, stage in enumerate(plan["stages"]):
        if not isinstance(stage, dict):
            raise ValueError(f"stage {i + 1} in the stage plan must be an object.")
        label = f"stage {i + 1}"
        unknown = set(stage) - set(_STAGE_FIELDS)
        if unknown:
            raise ValueError(
                f"{label} has unsupported field(s): {', '.join(sorted(unknown))}."
            )
        clean: dict[str, Any] = {}
        steps = stage.get("max_steps")
        if steps is not None:
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                raise ValueError(f"{label}: max_steps must be a positive integer.")
            clean["max_steps"] = steps
        lr = stage.get("learning_rate")
        if lr is not None:
            if (
                not _is_number(lr)
                or not math.isfinite(lr)
                or not LEARNING_RATE_MIN <= lr <= LEARNING_RATE_MAX
            ):
                raise ValueError(
                    f"{label}: learning_rate must be a finite number in "
                    f"[{LEARNING_RATE_MIN}, {LEARNING_RATE_MAX}]."
                )
            clean["learning_rate"] = float(lr)
        optimizer = stage.get("optimizer")
        if optimizer is not None:
            try:
                clean["optimizer"] = canonical_optimizer(optimizer).lower()
            except ValueError as e:
                raise ValueError(f"{label}: {e}") from None
        scheduler = stage.get("scheduler")
        if scheduler is not None:
            if not isinstance(scheduler, str) or scheduler.lower() not in SCHEDULERS:
                raise ValueError(
                    f"{label}: unsupported scheduler {scheduler!r} "
                    f"(expected one of: {', '.join(SCHEDULERS)})."
                )
            clean["scheduler"] = scheduler.lower()
        for field in SCHEDULER_FIELDS:
            if field in stage and stage[field] is not None:
                clean[field] = _validate_scheduler_parameter(
                    field, stage[field], label
                )
        if (
            clean.get("scheduler") == "constant"
            and clean.get("lr_warmup_steps", 0) != 0
        ):
            raise ValueError(
                f"{label}: the constant scheduler does not use lr_warmup_steps."
            )
        stages.append(clean)
    return stages


def resolve_stages(
    stages: list[dict[str, Any]],
    *,
    default_steps: int,
    base_learning_rate: float,
    base_optimizer: str = "Automagic3",
    base_scheduler: str = "constant",
) -> list[dict[str, Any]]:
    """Resolve a parsed plan into per-stage deltas, LRs, optimizers and schedulers.

    A stage without ``max_steps`` uses ``default_steps``. A stage without
    ``learning_rate`` keeps the previous stage's configured rate (the base
    rate for the first stage). ``learning_rate_set`` records whether the
    stage explicitly changed the rate. The optimizer and scheduler inherit
    from the previous stage when omitted (the base settings for the first
    stage); scheduler parameters use their per-scheduler defaults unless the
    stage sets them. Self-adaptive optimizers ignore the scheduler.
    """
    if not stages:
        raise ValueError("stage plan must have at least one stage.")
    if default_steps < 1:
        raise ValueError("default_steps must be at least 1.")
    if (
        not _is_number(base_learning_rate)
        or not math.isfinite(base_learning_rate)
        or not LEARNING_RATE_MIN <= base_learning_rate <= LEARNING_RATE_MAX
    ):
        raise ValueError(
            "base_learning_rate must be a finite number in "
            f"[{LEARNING_RATE_MIN}, {LEARNING_RATE_MAX}]."
        )
    previous_optimizer = canonical_optimizer(base_optimizer)
    if base_scheduler not in SCHEDULERS:
        raise ValueError(f"unknown base scheduler {base_scheduler!r}")
    previous_scheduler = base_scheduler
    resolved: list[dict[str, Any]] = []
    cumulative = 0
    previous_lr = base_learning_rate
    for stage in stages:
        steps = stage.get("max_steps")
        if steps is None:
            steps = default_steps
        lr_set = "learning_rate" in stage
        lr = stage["learning_rate"] if lr_set else previous_lr
        optimizer = (
            canonical_optimizer(stage["optimizer"])
            if stage.get("optimizer")
            else previous_optimizer
        )
        if optimizer in SELF_ADAPTIVE_OPTIMIZERS:
            scheduler = "constant"
        elif stage.get("scheduler"):
            scheduler = stage["scheduler"]
        else:
            scheduler = previous_scheduler
        defaults = scheduler_defaults(scheduler)
        if optimizer in SELF_ADAPTIVE_OPTIMIZERS:
            defaults = scheduler_defaults("constant")
        effective: dict[str, Any] = {
            field: stage.get(field, defaults[field]) for field in SCHEDULER_FIELDS
        }
        if scheduler == "constant":
            effective["lr_warmup_steps"] = 0
        cumulative += steps
        resolved.append(
            {
                "steps": steps,
                "learning_rate": lr,
                "learning_rate_set": lr_set,
                "cumulative_step": cumulative,
                "optimizer": optimizer,
                "scheduler": scheduler,
                **effective,
            }
        )
        previous_lr = lr
        previous_optimizer = optimizer
        previous_scheduler = scheduler
    return resolved


def stage_output_name(lora_name: str, index: int, count: int) -> str:
    """The final stage keeps the base name; earlier stages get ``_stageN``."""
    if index == count - 1:
        return lora_name
    return f"{lora_name}_stage{index + 1}"


def stage_names(lora_name: str, stages: list[dict[str, Any]]) -> list[str]:
    return [stage_output_name(lora_name, i, len(stages)) for i in range(len(stages))]


def total_steps(stages: list[dict[str, Any]]) -> int:
    return stages[-1]["cumulative_step"] if stages else 0


def stage_index_for_step(stages: list[dict[str, Any]], step: int) -> int:
    """Index of the stage that contains ``step`` (1-based global step)."""
    for i, stage in enumerate(stages):
        if step <= stage["cumulative_step"]:
            return i
    return max(0, len(stages) - 1)


def build_stage_phases(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The reproducibility-config representation of a resolved plan."""
    return [
        {
            "steps": stage["steps"],
            "learning_rate": stage["learning_rate"],
            "optimizer": stage["optimizer"],
            "scheduler": stage["scheduler"],
            **{field: stage[field] for field in SCHEDULER_FIELDS},
            "init_from_previous": i > 0,
        }
        for i, stage in enumerate(stages)
    ]
