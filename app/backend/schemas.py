"""Request bodies for the Studio JSON API."""

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scripts.constants import LEARNING_RATE_MAX, LEARNING_RATE_MIN
from scripts.naming import DATASET_NAME_PATTERN, LORA_NAME_PATTERN


def _checked_learning_rate(value: float | None) -> float | None:
    """Reject a learning rate outside the trainer's supported range."""
    if value is not None and (
        not math.isfinite(value)
        or not LEARNING_RATE_MIN <= value <= LEARNING_RATE_MAX
    ):
        raise ValueError(
            f"must be a finite number in [{LEARNING_RATE_MIN}, {LEARNING_RATE_MAX}]"
        )
    return value


class ValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    training_type: str = "character"
    batch_size: int = Field(default=4, gt=0)


class CreateDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str

    @field_validator("name")
    @classmethod
    def _valid_dataset_name(cls, v: str) -> str:
        if not re.fullmatch(DATASET_NAME_PATTERN, v):
            raise ValueError("dataset name: letters, digits, _ - space only")
        return v


class CaptionRequest(BaseModel):
    caption: str


OptimizerName = Literal[
    "automagic3", "automagic5", "adamw", "adamw8bit"
]
SchedulerName = Literal[
    "constant",
    "constant_with_warmup",
    "linear",
    "cosine",
    "cosine_with_restarts",
    "polynomial",
    "inverse_sqrt",
    "cosine_with_min_lr",
    "warmup_stable_decay",
]


class StageSpec(BaseModel):
    """One continuation stage with its own optimizer and scheduler settings."""

    model_config = ConfigDict(extra="forbid")

    max_steps: int | None = Field(default=None, gt=0)
    learning_rate: float | None = None
    optimizer: OptimizerName | None = None
    scheduler: SchedulerName | None = None
    lr_warmup_steps: int | float | None = None
    lr_decay_steps: int | float | None = None
    lr_scheduler_num_cycles: int | None = Field(default=None, ge=1)
    lr_scheduler_power: float | None = Field(default=None, gt=0)
    lr_scheduler_timescale: int | None = Field(default=None, ge=1)
    lr_scheduler_min_lr_ratio: float | None = None

    @field_validator("learning_rate")
    @classmethod
    def _learning_rate_in_range(cls, v: float | None) -> float | None:
        return _checked_learning_rate(v)

    @field_validator("lr_warmup_steps", "lr_decay_steps")
    @classmethod
    def _nonnegative_step_values(cls, v: int | float | None) -> int | float | None:
        if v is None:
            return v
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("must be a number")
        if not math.isfinite(v) or v < 0:
            raise ValueError("must be a finite number >= 0")
        return v

    @field_validator("lr_scheduler_power")
    @classmethod
    def _positive_finite_power(cls, v: float | None) -> float | None:
        if v is not None and (not math.isfinite(v) or v <= 0):
            raise ValueError("lr_scheduler_power must be a finite number > 0")
        return v

    @field_validator("lr_scheduler_min_lr_ratio")
    @classmethod
    def _ratio_in_unit_interval(cls, v: float | None) -> float | None:
        if v is not None and (not math.isfinite(v) or not 0 <= v <= 1):
            raise ValueError("lr_scheduler_min_lr_ratio must be in [0, 1]")
        return v

    @model_validator(mode="after")
    def _constant_scheduler_has_no_warmup(self) -> "StageSpec":
        if self.scheduler == "constant" and self.lr_warmup_steps not in (None, 0):
            raise ValueError("the constant scheduler does not use lr_warmup_steps")
        return self


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str
    type: Literal["character", "style", "concept"]
    name: str | None = None
    network_dim: int | None = Field(default=None, gt=0)
    alpha: float | None = None
    lr: float | None = None
    batch_size: int | None = Field(default=None, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    repeats: int | None = Field(default=None, ge=0)
    rebalance: bool | None = None  # None = default (on); False -> --no-rebalance-buckets
    vae_2d: bool | None = None  # None = default (on); False -> --no-qwen-image-vae-2d
    compile: bool | None = None  # None = default (off); True -> --compile
    no_gradient_checkpointing: bool = False
    no_cache_latents: bool = False
    # Plan-level optimizer choice; None keeps the trainer default (automagic3).
    optimizer: OptimizerName | None = None
    # Sequential continuation stages of one LoRA. The flat lr/max_steps
    # fields must be absent when stages are present.
    stages: list[StageSpec] = []

    @field_validator("lr")
    @classmethod
    def _learning_rate_in_range(cls, v: float | None) -> float | None:
        return _checked_learning_rate(v)

    @field_validator("alpha")
    @classmethod
    def _positive_finite_alpha(cls, v: float | None) -> float | None:
        if v is not None and (not math.isfinite(v) or v <= 0):
            raise ValueError("must be a finite positive number")
        return v

    @field_validator("name")
    @classmethod
    def _safe_lora_name(cls, v: str | None) -> str | None:
        # The name becomes the output file stem and the cancel-file name:
        # path separators and Windows-illegal chars must fail here, not
        # after hours of GPU time.
        if v is not None and not re.fullmatch(LORA_NAME_PATTERN, v):
            raise ValueError(
                "name: letters, digits, _ and - only, 1-64 characters"
            )
        return v


class DownloadRequest(BaseModel):
    dataset: str  # new dataset folder name
    query: str  # username, comma-separated queries, or URL file path
    parallel: int = 8
    max_pages: int = 300
    per_minute: int | None = None
    max_files: int | None = None
    blocked_tags: list[str] = ["vore", "gore", "scat"]
    caption_file: bool = False
    dryrun: bool = False

    @field_validator("dataset")
    @classmethod
    def _valid_dataset_name(cls, v: str) -> str:
        if not re.fullmatch(DATASET_NAME_PATTERN, v):
            raise ValueError("dataset name: letters, digits, _ - space only")
        return v


class PrepRequest(BaseModel):
    dataset: str
    stages: list[str]  # ordered: extract, cluster, materialize, dedupe, crop, enhance
    dedupe_target: Literal["downloads", "img"] = "downloads"
    dedupe_apply: bool = True
    cluster_target: int = 500
    seed: int = 42


class CleanupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: Literal["downloads", "scratch", "checkpoints", "work", "all-work"]


class DeleteDatasetRequest(BaseModel):
    """Dataset deletion needs the typed name to confirm; the UI shows the
    delete plan first, and this guard makes a stray call non-destructive."""

    model_config = ConfigDict(extra="forbid")

    confirm_name: str


class OpenUrlRequest(BaseModel):
    """A release page URL to open; the backend allowlist decides acceptance."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=2048)


class PresetSpec(BaseModel):
    """One saved training preset. Draft-shaped (the client owns the
    semantics of advanced/stages); the top level is strict so a drifted
    payload fails loudly instead of storing junk."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    type: Literal["character", "style", "concept"]
    advanced: dict
    stages: list[dict]


class PresetsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    presets: list[PresetSpec]
