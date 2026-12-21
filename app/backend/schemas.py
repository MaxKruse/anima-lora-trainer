"""Request bodies for the Studio JSON API."""

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from scripts.naming import DATASET_NAME_PATTERN, LORA_NAME_PATTERN, RUN_LABEL_PATTERN


class ValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    training_type: str = "character"
    batch_size: int = Field(default=4, gt=0)


class CaptionRequest(BaseModel):
    caption: str


class RunSpec(BaseModel):
    """One independent run with optional step and launch-LR overrides."""

    model_config = ConfigDict(extra="forbid")

    # The label becomes <Name>-<Label> (cancel files, output dirs), so it
    # must stay file-name-safe; the trainer's _parse_run_plan enforces the
    # same charset.
    label: str | None = Field(default=None, pattern=rf"^{RUN_LABEL_PATTERN}$")
    max_steps: int | None = Field(default=None, gt=0)
    learning_rate: float | None = None

    @field_validator("learning_rate")
    @classmethod
    def _positive_finite_learning_rate(cls, v: float | None) -> float | None:
        if v is not None and (not math.isfinite(v) or v <= 0):
            raise ValueError("learning_rate must be a finite positive number")
        return v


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
    optimizer: Literal["automagic3", "automagic5"] | None = None
    # Independent A/B/C... runs. The flat lr/max_steps fields must be absent.
    runs: list[RunSpec] = []

    @field_validator("lr", "alpha")
    @classmethod
    def _positive_finite(cls, v: float | None) -> float | None:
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
    per_minute: int = 60
    parallel: int = 8
    max_pages: int = 300
    max_files: int = 1000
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
    semantics of advanced/runs); the top level is strict so a drifted
    payload fails loudly instead of storing junk."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    type: Literal["character", "style", "concept"]
    advanced: dict
    runs: list[dict]


class PresetsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    presets: list[PresetSpec]
