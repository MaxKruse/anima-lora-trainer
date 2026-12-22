"""Stage plans: sequential continuation training of one LoRA.

A stage plan is a list of stages that train the same LoRA one after another.
Each stage's ``max_steps`` is the number of *additional* steps it adds on top
of the previous stage; ``learning_rate`` optionally resets the optimizer's
learning rate at the start of that stage. The optimizer state and the LoRA
weights carry over between stages, so the stages are one continuous run that
is only cut into named checkpoints / outputs.
"""

import json
import math
from typing import Any

from scripts.constants import SHARED_DEFAULTS

_STAGE_FIELDS = ("max_steps", "learning_rate")
_PLAN_FIELDS = ("stages",)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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
        unknown = set(stage) - set(_STAGE_FIELDS)
        if unknown:
            raise ValueError(
                f"stage {i + 1} has unsupported field(s): {', '.join(sorted(unknown))}."
            )
        clean: dict[str, Any] = {}
        steps = stage.get("max_steps")
        if steps is not None:
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                raise ValueError(
                    f"stage {i + 1}: max_steps must be a positive integer."
                )
            clean["max_steps"] = steps
        lr = stage.get("learning_rate")
        if lr is not None:
            if not _is_number(lr) or not math.isfinite(lr) or lr <= 0:
                raise ValueError(
                    f"stage {i + 1}: learning_rate must be a finite positive number."
                )
            clean["learning_rate"] = float(lr)
        stages.append(clean)
    return stages


def resolve_stages(
    stages: list[dict[str, Any]],
    *,
    default_steps: int,
    base_learning_rate: float,
) -> list[dict[str, Any]]:
    """Resolve a parsed plan into per-stage deltas, cumulative steps and LRs.

    A stage without ``max_steps`` uses ``default_steps``. A stage without
    ``learning_rate`` keeps the previous stage's configured rate (the base
    rate for the first stage). ``learning_rate_set`` records whether the
    stage explicitly changed the rate, i.e. whether the optimizer's live
    adaptive rate must be reset at that boundary.
    """
    if not stages:
        raise ValueError("stage plan must have at least one stage.")
    if default_steps < 1:
        raise ValueError("default_steps must be at least 1.")
    resolved: list[dict[str, Any]] = []
    cumulative = 0
    previous_lr = base_learning_rate
    for stage in stages:
        steps = stage.get("max_steps")
        if steps is None:
            steps = default_steps
        lr_set = "learning_rate" in stage
        lr = stage["learning_rate"] if lr_set else previous_lr
        cumulative += steps
        resolved.append(
            {
                "steps": steps,
                "learning_rate": lr,
                "learning_rate_set": lr_set,
                "cumulative_step": cumulative,
            }
        )
        previous_lr = lr
    return resolved


def stage_output_name(lora_name: str, index: int) -> str:
    """Stage 0 keeps the base LoRA name; later stages get ``_stageN``."""
    if index == 0:
        return lora_name
    return f"{lora_name}_stage{index + 1}"


def stage_names(lora_name: str, stages: list[dict[str, Any]]) -> list[str]:
    return [stage_output_name(lora_name, i) for i in range(len(stages))]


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
    scheduler = SHARED_DEFAULTS["scheduler"]
    return [
        {
            "steps": stage["steps"],
            "learning_rate": stage["learning_rate"],
            "init_from_previous": i > 0,
            "scheduler": scheduler,
        }
        for i, stage in enumerate(stages)
    ]
