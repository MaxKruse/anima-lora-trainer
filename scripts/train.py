"""LoRA training CLI — character, style and concept modes.

Entry point that orchestrates validation, dataset config generation,
and in-process kohya-ss training.

Usage:
    uv run python scripts/train.py --type character --dataset datasets/emiru/ --validate
    uv run python scripts/train.py --type character --dataset datasets/emiru/ --name Emiru
    uv run python scripts/train.py --type style --dataset datasets/blobcg/ --name BlobCG-Style
    uv run python scripts/train.py --type concept --dataset datasets/trap_doms_girl/   # strategy sweep
    uv run python scripts/train.py --type concept --dataset datasets/trap_doms_girl/ --strategy cosine-floor
"""

import json
import logging
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from tqdm import tqdm

# ── Project setup ────────────────────────────────────────────────────────
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from scripts.bucket_rebalance import (
    maybe_build_bucket_rebalance_subset,
)
from scripts.cli_args import (
    build_parser,
    derive_lora_name,
    ensure_dataset,
    parse_params,
)
from scripts.constants import (
    CHARACTER_DEFAULTS,
    CONCEPT_STRATEGIES,
    IMAGE_EXTENSIONS,
    MODEL_PATHS,
    PLAN_RUN_LABELS,
    PROJECT_ROOT,
    SHARED_DEFAULTS,
    STYLE_DEFAULTS,
)
from scripts.dataset_toml import (
    discover_subsets,
    generate_dataset_toml,
)
from scripts.coverage_model import plan_for_repeats
from scripts.util import write_json
from scripts.validation import (
    build_training_phases,
    calculate_max_steps,
    calculate_repeats,
    check_validation,
    compute_save_interval,
    get_dataset_img_dir,
    get_dataset_out_dir,
    is_automagic3_optimizer,
    relative_keep_points,
    validate_dataset,
)
from scripts.training_chart import (
    generate_png_chart,
    parse_multi_phase_events,
    print_training_summary,
)
from scripts.swap_metadata import swap_metadata_on_all
from scripts.zip_training_data import zip_training_data

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


# ── Utility functions ────────────────────────────────────────────────────
def build_output_dir(dataset_dir: str, output_base: str | None) -> Path:
    """Build the output directory path.

    Default: <dataset>/out/
    Override with --output flag.
    """
    if output_base:
        return Path(output_base)
    return get_dataset_out_dir(dataset_dir)


def _build_cli_command() -> str:
    """Reconstruct the exact CLI command used to start this run."""
    def _normalize_path(arg: str) -> str:
        # Convert Windows backslashes to forward slashes for OS-agnostic display
        # Only normalize args that look like paths
        if any(sep in arg for sep in ["\\", "/"]):
            try:
                # Use Path to normalize separators
                return Path(arg).as_posix()
            except Exception:
                return arg
        return arg
    def _quote(arg: str) -> str:
        # Normalize path separators first
        arg = _normalize_path(arg)
        # Quote arguments containing spaces or tabs for cross-platform compatibility
        if " " in arg or "\t" in arg:
            arg = arg.replace('"', '\\"')
            return f'"{arg}"'
        return arg
    return " ".join(_quote(arg) for arg in sys.argv)


def _log_coverage_plan(
    total_images: int,
    batch_size: int,
    repeats: int,
    max_steps: int,
    auto: bool,
) -> None:
    """Log pair-coverage stats for the planned (repeats, budget)."""
    plan = plan_for_repeats(total_images, batch_size, repeats, max_steps)
    source = "auto" if auto else "manual"
    logger.info(
        "Coverage plan (%s repeats=%d): %d steps/epoch, %d epoch(s) over %d steps",
        source, plan.repeats, plan.steps_per_epoch, plan.epochs, max_steps,
    )
    if plan.pair_meet_probability is None:
        logger.info("  pair coverage: n/a (needs batch size >= 2 and at least 2 images)")
        return
    s = plan.pair_meet_probability
    if s >= 1.0 - 1e-12:
        logger.info("  per-pair meet probability: 100.0%% (complete)")
        expected = float(total_images - 1)
    else:
        logger.info("  per-pair meet probability: %.1f%%", s * 100)
        expected = (total_images - 1) * s
    logger.info("  expected partners seen: %.1f / %d", expected, total_images - 1)
    if plan.min_steps_for_target is not None:
        logger.info("  min steps for 95%% partners at 95%% confidence: %d", plan.min_steps_for_target)


def _build_config_from_params(params: dict[str, Any], training_type: str) -> dict[str, Any]:
    """Build the training config dict from effective params."""
    batch_size = params.get("batch_size", 4)
    auto_max = calculate_max_steps(batch_size, training_type, params.get("strategy"))
    effective_steps = params.get("max_steps") or auto_max
    total_images = params.get("total_images")
    repeats = params.get("repeats")
    if total_images and repeats is None:
        repeats = calculate_repeats(total_images, batch_size, effective_steps)
    plan = (
        plan_for_repeats(total_images, batch_size, repeats, effective_steps)
        if total_images and repeats
        else None
    )
    s = plan.pair_meet_probability if plan else None
    m_star = plan.min_steps_for_target if plan else None

    return {
        "training_type": training_type,
        "strategy": params.get("strategy"),
        "network_dim": params.get("network_dim"),
        "network_alpha": params.get("network_alpha"),
        "learning_rate": params.get("learning_rate"),
        "batch_size": params.get("batch_size"),
        "max_steps": effective_steps,
        "max_steps_auto": params.get("max_steps") is None,
        "phases": build_training_phases(
            training_type, batch_size, effective_steps,
            params.get("learning_rate"),
            params.get("scheduler") or "cosine",
            params.get("strategy"),
        ),
        "optimizer": params.get("optimizer"),
        "scheduler": params.get("scheduler"),
        "resolution": params.get("resolution"),
        "compile": params.get("compile", False),
        "mixed_precision": params.get("mixed_precision"),
        "timestep_sampling": params.get("timestep_sampling"),
        "gradient_checkpointing": params.get("gradient_checkpointing", True),
        "cache_latents": params.get("cache_latents", True),
        "qwen_image_vae_2d": params.get("qwen_image_vae_2d", True),
        "cache_text_encoder": params.get("cache_text_encoder", False),
        "caption_tag_dropout_rate": params.get("caption_tag_dropout_rate"),
        "keep_tokens": params.get("keep_tokens"),
        "repeats": repeats,
        "repeats_auto": params.get("repeats_auto", False),
        "coverage_pair_meet_probability": s,
        "coverage_expected_partners_seen": (
            (total_images - 1) * s if s is not None else None
        ),
        "coverage_min_steps_for_95pct": m_star,
        "rebalance_buckets": params.get("rebalance_buckets", True),
        "bucket_dominance_threshold": params.get("bucket_dominance_threshold"),
        "bucket_rebalance_max_aug": params.get("bucket_rebalance_max_aug"),
        "bucket_rebalance_seed": params.get("bucket_rebalance_seed"),
    }


def _write_training_config(
    output_dir: Path,
    lora_name: str,
    params: dict[str, Any],
    training_type: str,
) -> None:
    """Write a reproducibility config artifact (training_config.json)."""
    config: dict[str, Any] = {
        "lora_name": lora_name,
        "training_type": training_type,
        "training_images": params.get("training_images"),
        "output_dir": str(output_dir),
        "cli_command": _build_cli_command(),
        "params": _build_config_from_params(params, training_type),
        "training_completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    config_path = output_dir / f"{lora_name}_training_config.json"
    write_json(config_path, config)
    legacy_path = output_dir / "training_config.json"
    if legacy_path != config_path:
        write_json(legacy_path, config)
    logger.info("Wrote training config: %s", config_path)


def _count_images_in_dir(image_dir: str) -> int:
    """Count image files in a directory (non-recursive)."""
    path = Path(image_dir)
    if not path.exists() or not path.is_dir():
        return 0
    return sum(
        1
        for entry in path.iterdir()
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS
    )


def _clear_cancel_file(cancel_path: Path) -> None:
    """Remove a stale cancel file before a run starts.

    The trainer's finally-block is the only other removal path and never
    runs under a force kill (taskkill after the 20s cancel grace), so a
    cancel file left by an interrupted run would insta-cancel the next run
    with the same LoRA name at its first step. A cancel for THIS run can
    only arrive after start, so clearing at start is race-free.
    """
    try:
        cancel_path.unlink(missing_ok=True)
    except OSError:
        pass


def _get_resume_info(perm_dir: Path) -> dict[str, Any]:
    """Get resume info for an incomplete run (status + last reported step)."""
    manifest = perm_dir / "job_manifest.json"
    if not manifest.exists():
        return {"incomplete": False, "current_step": 0, "total_steps": 0}

    try:
        data = json.loads(manifest.read_text())
    except (json.JSONDecodeError, OSError):
        return {"incomplete": False, "current_step": 0, "total_steps": 0}

    status = data.get("status", "")
    return {
        "incomplete": status in ("running", "failed", "cancelled"),
        "current_step": data.get("current_step", 0),
        "total_steps": data.get("total_steps", 0),
    }


# ── In-process training ──────────────────────────────────────────────────
class _TqdmProgressWrapper(tqdm):
    """Wrapper around tqdm that tracks progress and checks for cancel signals."""
    _callbacks: list[Any] = []
    _cancel_path: Path | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._step_count = 0

    @classmethod
    def set_callbacks(cls, callbacks: list[Any], cancel_path: Path | None = None) -> None:
        cls._callbacks = callbacks
        cls._cancel_path = cancel_path

    def update(self, n: int = 1) -> Any:
        self._step_count += n
        # Only the main training bar (desc="steps") drives the step
        # callback; kohya also creates validation bars that would
        # otherwise pollute the step count.
        if getattr(self, "desc", None) == "steps":
            for cb in self._callbacks:
                try:
                    cb(self._step_count, self)
                except Exception:
                    pass
        if self._cancel_path and self._cancel_path.exists():
            logger.info("Cancel signal detected")
            raise KeyboardInterrupt("Training cancelled")
        return super().update(n)


_original_tqdm: Any = None


def _install_progress_tracking() -> None:
    """Patch tqdm on kohya's own module binding.

    train_network does `from tqdm import tqdm`, so its `tqdm` name is
    resolved at its import time - patching the tqdm module later would
    miss it. Patching both keeps the wrapper active no matter which
    binding kohya (or library modules) use.
    """
    global _original_tqdm
    import tqdm as tqdm_module

    try:
        import train_network
    except ImportError:
        return  # kohya not importable yet; nothing to patch
    _original_tqdm = tqdm_module.tqdm
    tqdm_module.tqdm = _TqdmProgressWrapper
    train_network.tqdm = _TqdmProgressWrapper


def _uninstall_progress_tracking() -> None:
    """Restore the original tqdm bindings (no-op if never installed)."""
    global _original_tqdm
    if _original_tqdm is None:
        return
    import tqdm as tqdm_module

    tqdm_module.tqdm = _original_tqdm
    try:
        import train_network
        train_network.tqdm = _original_tqdm
    except ImportError:
        pass
    _original_tqdm = None


# ── Per-phase checkpoint bookkeeping ────────────────────────────────────
def _cleanup_extra_checkpoints(output_dir: Path, phase_name: str, keep_points: set[int]) -> None:
    """Remove phase checkpoint files that aren't at kept positions.

    ``keep_points`` are phase-local steps (see relative_keep_points);
    kohya saved a step file at every save interval, the rest are noise.
    """
    step_pattern = f"{phase_name}-step"

    for entry in output_dir.iterdir():
        name = entry.name
        if name.endswith("-state"):
            continue
        if not name.startswith(step_pattern) or not name.endswith(".safetensors"):
            continue
        try:
            step_str = name[len(step_pattern) : -len(".safetensors")]
            step = int(step_str)
            if step not in keep_points:
                entry.unlink()
                logger.info("Removed extra checkpoint: %s", name)
        except (ValueError, OSError):
            pass


def _rename_checkpoints_to_total(output_dir: Path, lora_name: str, phase_name: str, offset: int) -> None:
    """Rename a phase's checkpoint files to overall (total) step numbers.

    kohya names stepwise checkpoints by the step within the current run;
    multi-phase training wants the overall step in the filename
    (phase 2's local step 100 of a 1000-step run -> step 500). The phase
    prefix is dropped ({name}-phase2-step00000100 -> {name}-step00000500).
    """
    if phase_name == lora_name and offset == 0:
        return  # single phase at the origin: names already match
    step_pattern = f"{phase_name}-step"
    for entry in output_dir.iterdir():
        name = entry.name
        if name.endswith("-state") or not name.startswith(step_pattern) or not name.endswith(".safetensors"):
            continue
        try:
            step = int(name[len(step_pattern) : -len(".safetensors")])
        except ValueError:
            continue
        target = output_dir / f"{lora_name}-step{step + offset:08d}.safetensors"
        if entry == target:
            continue  # already in place
        if target.exists():
            # os.rename does not overwrite on Windows; a stale file can only
            # exist here from an interrupted run.
            target.unlink()
        entry.rename(target)


def _stamp_output_names(output_dir: Path, clean_name: str) -> None:
    """Rewrite ss_output_name in saved model metadata to the clean LoRA name.

    Phase runs train under {name}-phaseN so phase-local step files cannot
    collide with overall-numbered checkpoints; the models that end up in
    the output dir after bookkeeping therefore carry a phase suffix inside
    their safetensors metadata. Patch it back so every file says what it
    is. Rewrites via a temp file + replace so a crash cannot corrupt a
    model; unreadable files are logged and skipped.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    for path in sorted(output_dir.glob("*.safetensors")):
        try:
            with safe_open(str(path), framework="pt") as f:
                metadata = dict(f.metadata() or {})
            old = metadata.get("ss_output_name")
            if old in (None, clean_name):
                continue
            metadata["ss_output_name"] = clean_name
            tensors = load_file(str(path), device="cpu")
            tmp = path.with_name(path.name + ".stamping")
            save_file(tensors, str(tmp), metadata=metadata)
            tmp.replace(path)
            logger.info("Stamped output name: %s -> %s", path.name, clean_name)
        except Exception:  # noqa: BLE001 - best effort; never fail a run over metadata
            logger.warning("Could not restamp output name in %s", path.name)


def _roll_phase_final(src: Path, dst: Path) -> Path | None:
    """Roll a phase's final model into the overall checkpoint sequence.

    ``src`` is the phase-prefixed final model ({name}-phaseN.safetensors);
    ``dst`` is its place in the overall-numbered sequence (a step
    checkpoint for intermediate phases, {name}.safetensors for the last).

    If ``dst`` already exists, it is the keep-point save at the phase end
    (same step, identical weights - the 75/25 and 50/50 splits put the
    phase boundary on a checkpoint position), so the redundant phase
    final is dropped instead of failing on the name collision.

    Returns ``dst`` once the final model is in place, else None.
    """
    if src == dst:
        return dst if dst.exists() else None
    if not src.exists():
        return None
    if dst.exists():
        src.unlink()
    else:
        src.rename(dst)
    return dst


def _plan_phases(
    params: dict[str, Any],
    training_type: str,
    strategy: str | None,
    total_steps: int,
) -> list[dict[str, Any]]:
    """Phase plan for one run - the single path both run entries use.

    build_training_phases returns the type's plan (two-phase for
    character/style, single-phase strategy run for concept); the optimizer
    does not change the structure - Automagic3 adapts the LR within each
    phase instead of collapsing the plan.
    """
    return build_training_phases(
        training_type,
        params.get("batch_size", 4),
        total_steps,
        params.get("learning_rate", 0.0002),
        params.get("scheduler") or "cosine",
        strategy,
        params.get("optimizer"),
    )


def _build_kohya_args(
    params: dict[str, Any],
    phase: dict[str, Any],
    phase_output_name: str,
    keep_points: list[int],
    kohya_parser: Any,
    tb_logs_dir: Path,
    network_weights: str | None,
) -> Any:
    """Build a full kohya-ss Namespace using parser defaults + overrides.

    One kohya run per phase: the phase dict carries its own step budget,
    learning rate and (optionally) the previous phase's LoRA to load.
    """
    p = params
    args = kohya_parser.parse_args([])
    args.pretrained_model_name_or_path = MODEL_PATHS["diffusion_model"]
    args.qwen3 = MODEL_PATHS["text_encoder"]
    args.vae = MODEL_PATHS["vae"]
    args.dataset_config = p["dataset_config"]
    args.output_dir = p["output_dir"]
    args.output_name = phase_output_name
    args.save_model_as = "safetensors"
    args.network_module = "networks.lora_anima"
    args.network_dim = p["network_dim"]
    args.network_alpha = p["network_alpha"]
    args.learning_rate = phase["learning_rate"]
    if network_weights:
        args.network_weights = network_weights
    args.train_batch_size = p["batch_size"]
    args.optimizer_type = p["optimizer"]
    # The phase dict carries its own scheduler (per-phase annealing
    # strategy); fall back to the global scheduler for older phase plans.
    args.lr_scheduler = phase.get("scheduler", p["scheduler"])
    if "min_lr_ratio" in phase:
        args.lr_scheduler_min_lr_ratio = phase["min_lr_ratio"]
    # cosine_with_restarts (concept strategy) needs its restart count.
    if "num_cycles" in phase:
        args.lr_scheduler_num_cycles = phase["num_cycles"]
    args.timestep_sampling = p["timestep_sampling"]
    args.discrete_flow_shift = 1.0
    args.mixed_precision = p["mixed_precision"]
    # Opt-in per-block torch.compile (triton-windows), with the doc-recommended
    # perf switches from anima_torch_compile.md section 7. Gated so the default
    # path stays VRAM-lean: compile adds graph memory and per-bucket recompiles.
    args.compile = p.get("compile", False)
    if args.compile:
        args.compile_cache_size_limit = 32
        args.cuda_allow_tf32 = True
        args.cuda_cudnn_benchmark = True
    args.max_train_steps = phase["steps"]
    args.save_every_n_steps = compute_save_interval(phase["steps"], keep_points)
    args.save_state = False
    args.gradient_checkpointing = p.get("gradient_checkpointing", True)
    args.cache_latents = p.get("cache_latents", True)
    args.cache_text_encoder_outputs = p.get("cache_text_encoder", False)
    args.network_train_unet_only = p.get("cache_text_encoder", False)
    # Image-only 2D Qwen-Image VAE (sd-scripts #2382): numerically equivalent
    # to the 3D VAE for single-image inputs, ~2x faster encode and ~1/3 peak
    # VRAM. Opt out with --no-qwen-image-vae-2d.
    args.qwen_image_vae_2d = p.get("qwen_image_vae_2d", True)
    if not args.qwen_image_vae_2d:
        # 3D VAE memory tuning; a no-op on the 2D VAE (no temporal cache).
        args.vae_chunk_size = 64
        args.vae_disable_cache = True
    tb_logs_dir.mkdir(parents=True, exist_ok=True)
    args.logging_dir = str(tb_logs_dir)
    args.log_with = "tensorboard"
    return args


def _reset_kohya_global_state() -> None:
    """Reset kohya-ss global singleton state between in-process training runs."""
    try:
        from library import strategy_base
        strategy_base.TokenizeStrategy._strategy = None
        strategy_base.LatentsCachingStrategy._strategy = None
        strategy_base.TextEncodingStrategy._strategy = None
        strategy_base.TextEncoderOutputsCachingStrategy._strategy = None
    except ImportError:
        pass


def _phase_index(phase_no: int) -> int:
    """Manifest phases are zero-based; TensorBoard phase dirs are one-based."""
    return phase_no - 1


def run_single_training(
    params: dict[str, Any],
    output_dir: Path,
    job_id: str,
    phase_plan: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run a training job in-process (one kohya run per phase).

    ``phase_plan`` is an explicit phase list from a run plan; when None the
    plan is derived from the training type/strategy.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "job_manifest.json"

    # Discover subsets and calculate repeats
    subsets = discover_subsets(params["training_images"])
    if not subsets:
        logger.error(f"No images found in {params['training_images']}")
        return {"status": "failed", "error": "No images found", "output_dir": str(output_dir)}

    total_images = sum(s["num_images"] for s in subsets)
    batch_size = params.get("batch_size", 4)

    # Phase plan: explicit (run plan) or derived from type/strategy.
    #   character = 75% cosine at LR + 25% constant at LR/5
    #   style     = 50% cosine floored at LR/10 + 50% constant at LR/10
    #   concept   = single phase, schedule owned by the strategy
    training_type = params.get("training_type", "character")
    strategy = params.get("strategy")
    if phase_plan is not None:
        phases = phase_plan
        if params.get("max_steps") is None:
            params["max_steps"] = sum(p["steps"] for p in phases)
    else:
        auto_max = calculate_max_steps(batch_size, training_type, strategy)
        if params.get("max_steps") is None:
            params["max_steps"] = auto_max
        phases = _plan_phases(params, training_type, strategy, params["max_steps"])
    total_steps = sum(p["steps"] for p in phases)

    manifest: dict[str, Any] = {
        "jobId": job_id,
        "studio_job_id": os.environ.get("ANIMA_STUDIO_JOB_ID"),
        "status": "running",
        "params": {k: v for k, v in params.items() if k != "output_dir"},
        "output_dir": str(output_dir),
        "phase": 0,
        "phase_count": len(phases),
        "current_step": 0,
        "total_steps": total_steps,
        "avg_loss": None,
    }
    write_json(manifest_path, manifest)

    manual_repeats = params.get("repeats")
    base_repeats = (
        manual_repeats
        if manual_repeats is not None
        else calculate_repeats(total_images, batch_size, params["max_steps"])
    )
    params["total_images"] = total_images
    params["repeats"] = base_repeats
    params["repeats_auto"] = manual_repeats is None
    _log_coverage_plan(
        total_images, batch_size, base_repeats, params["max_steps"],
        params["repeats_auto"],
    )

    subset_configs: list[dict[str, Any]] = [
        {"image_dir": s["image_dir"], "num_repeats": base_repeats} for s in subsets
    ]

    # Bucket rebalance
    rebalance_subsets = maybe_build_bucket_rebalance_subset(
        training_images=params["training_images"],
        output_dir=output_dir,
        num_repeats=base_repeats,
        enabled=params.get("rebalance_buckets", False),
        dominance_threshold=params.get("bucket_dominance_threshold", 0.20),
        max_augmented_images=params.get("bucket_rebalance_max_aug", 64),
        seed=params.get("bucket_rebalance_seed", 42),
        resolution=params.get("resolution", 768),
    )
    if rebalance_subsets is not None:
        logger.info("Bucket rebalance: using %d rebalanced subsets", len(rebalance_subsets))
        for i, sub in enumerate(rebalance_subsets):
            img_count = _count_images_in_dir(sub["image_dir"])
            logger.info("  subset %d: %s (%d images, repeats=%d)", i, Path(sub["image_dir"]).name, img_count, sub["num_repeats"])
        subset_configs = rebalance_subsets
    else:
        logger.info("Bucket rebalance: skipped \u2014 using original subsets")

    # Generate dataset TOML
    dataset_toml_path = output_dir / "dataset.toml"
    generate_dataset_toml(
        batch_size=params["batch_size"],
        output_path=str(dataset_toml_path),
        resolution=params.get("resolution", 768),
        cache_text_encoder_outputs=params.get("cache_text_encoder", False),
        caption_tag_dropout_rate=params.get("caption_tag_dropout_rate", 0.1),
        keep_tokens=params.get("keep_tokens", 1),
        subsets=subset_configs,
    )

    # Zip training data backup
    try:
        zip_training_data(params["training_images"], str(output_dir))
    except Exception:
        pass

    # ── Setup in-process Kohya-ss training ─────────────────────────────
    sd_scripts_dir = str(_project_root / "sd-scripts")
    if sd_scripts_dir not in sys.path:
        sys.path.insert(0, sd_scripts_dir)
    params["dataset_config"] = str(dataset_toml_path)

    current_step = 0
    avg_loss: float | None = None
    error_message: str | None = None
    exit_code = 0
    cancel_path = _project_root / "jobs" / f"{job_id}.cancel"
    _clear_cancel_file(cancel_path)
    tb_logs_dir = output_dir / ".tb_logs"
    # (phase TB dir, overall step offset) of each phase actually trained,
    # for merging the per-phase events into one chart series.
    tb_phases: list[tuple[Path, int]] = []
    lora_name = params["lora_name"]
    # Phase context for the step callback (updated per phase).
    phase_ctx = {"no": 0, "offset": 0}
    # (phase_name, keep_points, offset) of the phase currently training,
    # for checkpoint cleanup if the run is interrupted.
    active_phase: tuple[str, list[int], int] | None = None

    def _on_step(step: int, bar: Any) -> None:
        nonlocal current_step, avg_loss
        current_step = phase_ctx["offset"] + step
        if hasattr(bar, "format_dict") and "avr_loss" in bar.format_dict:
            avg_loss = round(float(bar.format_dict["avr_loss"]), 6)
        if step % 20 == 0 and step > 0:
            manifest["phase"] = phase_ctx["no"]
            manifest["current_step"] = current_step
            manifest["total_steps"] = total_steps
            manifest["avg_loss"] = avg_loss
            write_json(manifest_path, manifest)

    _TqdmProgressWrapper.set_callbacks([_on_step], cancel_path)
    _install_progress_tracking()

    try:
        from anima_train_network import AnimaNetworkTrainer, setup_parser as setup_anima_parser
        import library.train_util as train_util

        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["PYTHONIOENCODING"] = "utf-8"
        kohya_parser = setup_anima_parser()

        offset = 0
        for phase_no, phase in enumerate(phases, start=1):
            is_last = phase_no == len(phases)
            # Multi-phase runs: every phase (including the last) writes to a
            # phase-prefixed name so phase-local step files can never collide
            # with overall-numbered checkpoints; single-phase runs keep the
            # plain final name.
            phase_output_name = (
                lora_name if len(phases) == 1 else f"{lora_name}-phase{phase_no}"
            )
            phase_ctx["no"] = _phase_index(phase_no)
            phase_ctx["offset"] = offset

            # A phase is complete once its model file exists (the final
            # phase as the final model, earlier phases as a step checkpoint).
            phase_model = (
                output_dir / f"{lora_name}.safetensors" if is_last
                else output_dir / f"{lora_name}-step{offset + phase['steps']:08d}.safetensors"
            )
            if phase_model.exists():
                logger.info("Phase %d/%d already complete (%s) - skipping",
                            phase_no, len(phases), phase_model.name)
                offset += phase["steps"]
                continue

            # Each phase logs to its own dir (kohya appends a timestamp
            # subdir); the offset places it on the overall step axis.
            phase_tb_dir = tb_logs_dir / f"phase{phase_no}"
            tb_phases.append((phase_tb_dir, offset))

            keep_points = relative_keep_points(total_steps, offset, phase["steps"])
            previous_model = (
                output_dir / f"{lora_name}-step{offset:08d}.safetensors"
                if phase["init_from_previous"] else None
            )
            logger.info(
                "Phase %d/%d: %d steps @ lr=%.6g",
                phase_no, len(phases), phase["steps"], phase["learning_rate"],
            )
            if previous_model is not None:
                logger.info("  initializing from previous phase: %s", previous_model.name)

            active_phase = (phase_output_name, keep_points, offset)
            _reset_kohya_global_state()
            args = _build_kohya_args(
                params, phase, phase_output_name, keep_points, kohya_parser,
                phase_tb_dir,
                network_weights=str(previous_model)
                if previous_model is not None else None,
            )
            train_util.verify_command_line_training_args(args)

            if hasattr(args, "attn_mode") and args.attn_mode == "sdpa":
                args.attn_mode = "torch"

            trainer = AnimaNetworkTrainer()
            trainer.train(args)
            del trainer

            # Checkpoint bookkeeping: drop non-kept saves, renumber step
            # files to overall step numbers, and roll the phase's final
            # model into the checkpoint sequence.
            try:
                _cleanup_extra_checkpoints(output_dir, phase_output_name, set(keep_points))
                _rename_checkpoints_to_total(output_dir, lora_name, phase_output_name, offset)
                src = output_dir / f"{phase_output_name}.safetensors"
                dst = (
                    output_dir / f"{lora_name}.safetensors" if is_last
                    else output_dir / f"{lora_name}-step{offset + phase['steps']:08d}.safetensors"
                )
                rolled = _roll_phase_final(src, dst)
                _stamp_output_names(output_dir, lora_name)
                if rolled is not None:
                    logger.info(
                        "%s: %s",
                        "Final model saved" if is_last else f"Phase {phase_no} model saved",
                        rolled.name,
                    )
            except Exception:
                pass
            active_phase = None

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            offset += phase["steps"]
    except KeyboardInterrupt:
        exit_code = -1
    except Exception as e:
        error_message = str(e)
        logger.error("Training failed: %s", error_message)
        logger.debug("Traceback:\n%s", traceback.format_exc())
        exit_code = 1
    finally:
        if active_phase is not None:
            try:
                pname, keep_points, offset = active_phase
                _cleanup_extra_checkpoints(output_dir, pname, set(keep_points))
                _rename_checkpoints_to_total(output_dir, lora_name, pname, offset)
                _stamp_output_names(output_dir, lora_name)
            except Exception:
                pass

        manifest["current_step"] = current_step
        manifest["total_steps"] = total_steps
        manifest["avg_loss"] = avg_loss
        manifest["exit_code"] = exit_code
        manifest["status"] = (
            "completed" if exit_code == 0
            else ("cancelled" if cancel_path.exists() else "failed")
        )
        if error_message:
            manifest["error"] = error_message
        write_json(manifest_path, manifest)

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        _uninstall_progress_tracking()
        if cancel_path.exists():
            cancel_path.unlink(missing_ok=True)

        m_steps, m_loss, m_lr = parse_multi_phase_events(tb_phases)

        return {
            "status": manifest["status"],
            "output_dir": str(output_dir),
            "exit_code": exit_code,
            "error": error_message,
            "metrics_steps": m_steps,
            "metrics_loss": m_loss,
            "metrics_lr": m_lr,
        }


# ── CLI main ─────────────────────────────────────────────────────────────
def _concept_run_specs(lora_name: str, strategies: list[str]) -> list[tuple[str, str]]:
    """(output dir name, run lora name) per strategy of a concept run.

    A sweep of N strategies trains N LoRAs in numbered run dirs, so each
    strategy is easy to tell apart: out/sweep-1/<Name>-Concept-Sweep1,
    out/sweep-2/<Name>-Concept-Sweep2, ... The sweep number maps to the
    strategy order in CONCEPT_STRATEGIES (strategy identity is recorded in
    each run's training_config.json and logged). A single strategy runs
    plain, like character/style.
    """
    if len(strategies) == 1:
        return [(".", lora_name)]
    return [(f"sweep-{i}", f"{lora_name}-Sweep{i}") for i in range(1, len(strategies) + 1)]


def _parse_plan_phases(raw: Any, label: str) -> list[dict[str, Any]] | None:
    """Validate one run-plan run's optional explicit phase list.

    A phase is {"steps", "learning_rate", "scheduler", "min_lr_ratio"?,
    "num_cycles"?}. Returns None when the run omits ``phases`` (character/
    style runs must supply them; concept runs fall back to the strategy's
    built-in schedule).
    """
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise SystemExit(f"ERROR: run {label!r}: phases must be a non-empty list.")
    phases: list[dict[str, Any]] = []
    for j, ph in enumerate(raw):
        where = f"run {label!r} phase {j + 1}"
        if not isinstance(ph, dict):
            raise SystemExit(f"ERROR: {where}: must be an object.")
        phase: dict[str, Any] = {}
        steps = ph.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise SystemExit(f"ERROR: {where}: steps must be a positive integer.")
        phase["steps"] = steps
        lr = ph.get("learning_rate")
        if (
            isinstance(lr, bool)
            or not isinstance(lr, (int, float))
            or lr <= 0
            or not math.isfinite(lr)
        ):
            raise SystemExit(
                f"ERROR: {where}: learning_rate must be a finite positive number."
            )
        phase["learning_rate"] = float(lr)
        sched = ph.get("scheduler")
        if sched is None or not str(sched).strip():
            raise SystemExit(f"ERROR: {where}: scheduler is required.")
        phase["scheduler"] = str(sched).strip()
        min_lr = ph.get("min_lr_ratio")
        if min_lr is not None:
            if (
                isinstance(min_lr, bool)
                or not isinstance(min_lr, (int, float))
                or min_lr <= 0
                or not math.isfinite(min_lr)
            ):
                raise SystemExit(
                    f"ERROR: {where}: min_lr_ratio must be a finite positive number."
                )
            phase["min_lr_ratio"] = float(min_lr)
        cycles = ph.get("num_cycles")
        if cycles is not None:
            if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
                raise SystemExit(
                    f"ERROR: {where}: num_cycles must be a positive integer."
                )
            phase["num_cycles"] = cycles
        phases.append(phase)
    return phases


def _parse_run_plan(raw: str, training_type: str) -> list[dict[str, Any]]:
    """Parse + validate a --run-plan JSON string into per-run phase plans.

    Each run is {"label"?, "optimizer"?, "strategy"?, "phases"?: [...]}.
    Labels default to A, B, C.... A run's ``phases`` is the explicit
    schedule it trains: an A/B comparison run is a one-element list
    (single-phase), a custom run can be two-phase. Character/style runs
    must give ``phases``; concept runs may omit it to take the strategy's
    built-in schedule. Exits with an ERROR message on any invalid input
    (concept runs require a strategy, Automagic3 is concept-rejected,
    labels must be unique).
    """
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"ERROR: --run-plan is not valid JSON: {e}")
    if (
        not isinstance(plan, dict)
        or not isinstance(plan.get("runs"), list)
        or not plan["runs"]
    ):
        raise SystemExit(
            'ERROR: --run-plan must be {"runs": [ {...}, ... ]} with at least one run.'
        )
    runs: list[dict[str, Any]] = []
    labels: set[str] = set()
    for i, run in enumerate(plan["runs"]):
        if not isinstance(run, dict):
            raise SystemExit(f"ERROR: run {i + 1} in --run-plan must be an object.")
        label = run.get("label")
        if label is not None:
            label = str(label).strip()
            if not label:
                raise SystemExit(f"ERROR: run {i + 1} has an empty label.")
        else:
            label = (
                PLAN_RUN_LABELS[i] if i < len(PLAN_RUN_LABELS) else str(i + 1)
            )
        if label in labels:
            raise SystemExit(f"ERROR: duplicate run label {label!r} in --run-plan.")
        # Labels flow into LoRA names and file paths; keep them path-safe.
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", label):
            raise SystemExit(
                f"ERROR: run label {label!r} must match [A-Za-z0-9_-]{{1,16}} "
                "(no path separators or dots)."
            )
        labels.add(label)
        clean: dict[str, Any] = {"label": label}
        for key in ("optimizer", "strategy"):
            value = run.get(key)
            if value is not None:
                value = str(value).strip()
                if not value:
                    raise SystemExit(f"ERROR: run {label!r} has an empty {key}.")
                clean[key] = value
        clean["phases"] = _parse_plan_phases(run.get("phases"), label)
        strategy = clean.get("strategy")
        if training_type == "concept":
            if strategy is None:
                raise SystemExit(
                    f"ERROR: concept run {label!r} needs a strategy (one of: "
                    + ", ".join(CONCEPT_STRATEGIES)
                    + ")."
                )
            if strategy not in CONCEPT_STRATEGIES:
                raise SystemExit(
                    f"ERROR: concept run {label!r}: unknown strategy {strategy!r}."
                )
            if is_automagic3_optimizer(clean.get("optimizer")):
                raise SystemExit(
                    f"ERROR: concept run {label!r}: Automagic3 is not supported "
                    "for concept training (concept strategies own the LR schedule)."
                )
        else:
            if strategy is not None:
                raise SystemExit(
                    f"ERROR: run {label!r}: strategy is concept-only, but the plan "
                    f"type is {training_type}."
                )
            if clean["phases"] is None:
                raise SystemExit(
                    f"ERROR: run {label!r}: {training_type} runs need an explicit "
                    '"phases" list (an A/B run is a one-element list).'
                )
        runs.append(clean)
    return runs


def _plan_run_specs(
    lora_name: str, runs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Spec dict per run-plan run: {dir, name, overrides, phases}.

    Output is flat - no run dirs. A single run trains as out/<Name>.safetensors,
    like any single run; N>1 runs all land in the output root under label
    names: out/<Name>-A.safetensors, out/<Name>-B.safetensors, ...
    """
    names = (
        [lora_name]
        if len(runs) == 1
        else [f"{lora_name}-{run['label']}" for run in runs]
    )
    return [
        {
            "dir": ".",
            "name": name,
            "overrides": {k: run[k] for k in ("optimizer", "strategy") if k in run},
            "phases": run.get("phases"),
            "work_dir": ".work" if len(runs) == 1 else f".work/{run['label']}",
        }
        for name, run in zip(names, runs)
    ]


def _describe_run(spec: dict[str, Any]) -> str:
    """Short identity line for a run in the log (overrides + phase budget)."""
    parts = [f"{k}={v}" for k, v in spec["overrides"].items()]
    phases = spec.get("phases")
    if phases:
        budget = "+".join(f"{p['steps']}@{p['learning_rate']:g}" for p in phases)
        parts.append(f"phases=[{budget}]")
    return " ".join(parts) or "defaults"


def _check_plan_args(args: Any) -> None:
    """Reject CLI combinations that conflict with an explicit run plan.

    The plan owns optimizer/scheduler/steps/lr/strategy per run, so flat
    flags for those are ambiguous. Also validates the plan JSON early,
    before dataset/model checks.
    """
    if args.run_plan is None:
        return
    conflicts = []
    if args.strategy is not None:
        conflicts.append("--strategy")
    if args.max_steps is not None:
        conflicts.append("--max-steps")
    if args.learning_rate is not None:
        conflicts.append("--lr/--learning-rate")
    if args.optimizer is not None:
        conflicts.append("--optimizer")
    if (args.scheduler or "") != SHARED_DEFAULTS["scheduler"]:
        conflicts.append("--scheduler")
    if conflicts:
        raise SystemExit(
            "ERROR: --run-plan defines these per run; also passing "
            + ", ".join(conflicts)
            + " is ambiguous. Remove the flag(s)."
        )
    _parse_run_plan(args.run_plan, args.type)


def _apply_run_overrides(
    params: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Merge per-run overrides onto parsed params (None values skipped)."""
    return {**params, **{k: v for k, v in overrides.items() if v is not None}}


def _check_concept_args(args: Any) -> None:
    """Reject CLI combinations that would conflict with concept training."""
    if args.strategy is not None and args.type != "concept":
        raise SystemExit("ERROR: --strategy is only valid with --type concept.")
    if args.type != "concept":
        return
    if args.scheduler != SHARED_DEFAULTS["scheduler"]:
        raise SystemExit(
            "ERROR: --scheduler is not supported for concept training: each strategy "
            "owns its LR schedule (constant / cosine-floor / cosine-restarts)."
        )
    if args.max_steps is not None and args.strategy is None:
        raise SystemExit(
            "ERROR: --max-steps is not supported for a concept sweep: each strategy "
            "has its own step budget. Use --strategy to train a single strategy."
        )
    if is_automagic3_optimizer(args.optimizer):
        raise SystemExit(
            "ERROR: --optimizer Automagic3 is not supported for concept training: "
            "concept strategies own the LR schedule. Use character/style instead."
        )


def _run_training(args: Any, dataset_path: Path, lora_name: str, training_type: str) -> None:
    """Execute training: one run, a run plan, or a concept sweep.

    Every entry is one independent run with its own output dir, LoRA name,
    work dir, explicit phase plan and per-run overrides. A --run-plan runs
    the user's A/B/C... comparison (flat output, no run dirs); a concept run
    without a plan sweeps all strategies.
    """
    output_base = build_output_dir(str(dataset_path), args.output)
    output_base.mkdir(parents=True, exist_ok=True)

    # Resolve image directory
    img_dir = get_dataset_img_dir(str(dataset_path))

    if args.run_plan is not None:
        specs = _plan_run_specs(lora_name, _parse_run_plan(args.run_plan, training_type))
    elif training_type == "concept":
        strategies = [args.strategy] if args.strategy else list(CONCEPT_STRATEGIES)
        specs = [
            {"dir": dir_name, "name": run_name,
             "overrides": {"strategy": strategy}, "phases": None}
            for (dir_name, run_name), strategy in zip(
                _concept_run_specs(lora_name, strategies), strategies
            )
        ]
    else:
        specs = [{"dir": ".", "name": lora_name, "overrides": {}, "phases": None}]

    for i, spec in enumerate(specs, start=1):
        if len(specs) > 1:
            logger.info("Run %d/%d: %s -> out/%s/%s",
                        i, len(specs), _describe_run(spec), spec["dir"], spec["name"])
        _run_single(args, img_dir, output_base / spec["dir"], spec["name"],
                     training_type, spec["overrides"], phases=spec["phases"],
                     sweep=len(specs) > 1,
                     work_dir_name=spec.get("work_dir"))


def _chain_run_phases(phases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Set init_from_previous on a run-plan phase list for execution.

    The first phase trains from scratch; later phases initialize from the
    previous phase's model - the same chaining build_training_phases encodes
    in the derived plans.
    """
    return [{**ph, "init_from_previous": i > 0} for i, ph in enumerate(phases)]


def _run_single(
    args: Any,
    img_dir: Path,
    out_dir: Path,
    lora_name: str,
    training_type: str,
    overrides: dict[str, Any],
    phases: list[dict[str, Any]] | None = None,
    sweep: bool = False,
    work_dir_name: str | None = None,
) -> None:
    """Execute one training run (one entry of a plan or concept sweep).

    ``phases`` is an explicit phase list from a run plan; when None the
    type/strategy default plan is derived (flat character/style runs and
    concept sweeps).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Abort if the final model already exists at the output path (in a multi-run
    # job a completed run is skipped instead, so re-running resumes).
    existing_model = out_dir / f"{lora_name}.safetensors"
    if existing_model.exists():
        if sweep:
            logger.info("Skipping %s: model already exists (%s)",
                        lora_name, existing_model)
            return
        print(f"ERROR: Output model already exists: {existing_model}", file=sys.stderr)
        print("  Remove the existing file, or run with a different LoRA name.", file=sys.stderr)
        sys.exit(1)

    # Run-plan entries need separate manifests even though outputs stay flat.
    work_dir = out_dir / (work_dir_name or ".work")

    params = _apply_run_overrides(parse_params(args, training_type), overrides)
    params.update({
        "lora_name": lora_name,
        "training_images": str(img_dir),
        "output_dir": str(work_dir),
        "job_id": lora_name,
        "training_type": training_type,
    })
    strategy = params.get("strategy")

    (_project_root / "jobs").mkdir(exist_ok=True)

    # Auto-resume: completed phases are skipped (their model files exist);
    # the in-flight phase restarts fresh, so an incomplete run always works.
    resume_info = _get_resume_info(work_dir)
    if resume_info["incomplete"]:
        logger.info(
            "Resuming incomplete run: completed phases are skipped, the "
            "interrupted phase restarts from its beginning (last reported "
            "step %d/%d)",
            resume_info["current_step"], resume_info["total_steps"],
        )

    # Phase plan: explicit (run plan) or derived (type/strategy default)
    batch_size = params.get("batch_size", 4)
    if phases is not None:
        phase_plan = _chain_run_phases(phases)
        params["max_steps"] = sum(p["steps"] for p in phase_plan)
    else:
        effective_steps = params.get("max_steps") or calculate_max_steps(
            batch_size, training_type, strategy
        )
        phase_plan = _plan_phases(params, training_type, strategy, effective_steps)
        params["max_steps"] = effective_steps
    type_label = {
        "style": "style",
        "concept": f"concept ({strategy})",
    }.get(training_type, "character")
    logger.info(
        "Starting %s training: %s (dim=%d, lr=%.6g, steps=%d, bs=%d)",
        type_label, lora_name,
        params.get("network_dim", 8),
        params.get("learning_rate", 0.0002),
        params["max_steps"],
        batch_size,
    )
    if is_automagic3_optimizer(params.get("optimizer")):
        logger.info(
            "  Automagic3: the optimizer adapts the LR itself within each "
            "phase; kohya's LR scheduler is disabled for it"
        )
    for i, ph in enumerate(phase_plan, start=1):
        extra = " (initializes from previous phase)" if ph["init_from_previous"] else ""
        sched = ph.get("scheduler", params.get("scheduler", "cosine"))
        min_lr = f" (min {ph['min_lr_ratio']:.0%})" if "min_lr_ratio" in ph else ""
        restarts = f" ({ph['num_cycles']} restarts)" if "num_cycles" in ph else ""
        logger.info("  phase %d/%d: %d steps @ lr=%.6g [%s%s%s]%s",
                    i, len(phase_plan), ph["steps"], ph["learning_rate"],
                    sched, min_lr, restarts, extra)

    result = run_single_training(params, work_dir, lora_name, phase_plan=phase_plan)
    if result["status"] == "completed":
        # Swap tag-frequency metadata with clean .tags data (all .safetensors files)
        swap_metadata_on_all(str(work_dir), str(img_dir))

        # Copy final model from work dir to the run's output dir
        final_model = work_dir / f"{lora_name}.safetensors"
        if final_model.exists():
            dest = out_dir / f"{lora_name}.safetensors"
            dest.write_bytes(final_model.read_bytes())
            logger.info("Copied final model: %s", dest.name)

        print(f"\n\u2713 Training completed -> {out_dir / (lora_name + '.safetensors')}")

        # Write reproducibility config artifact
        _write_training_config(out_dir, lora_name, params, training_type)

        # Training metrics chart
        _steps = result.get("metrics_steps", [])
        _loss = result.get("metrics_loss", [])
        _lr = result.get("metrics_lr", [])
        if _steps and _loss:
            print_training_summary(_steps, _loss, _lr if _lr else None)
            try:
                png_path = out_dir / f"{lora_name}_training_chart.png"
                chart_title = f"Training: {lora_name}"
                if strategy:
                    chart_title += f" [{strategy}]"
                generate_png_chart(
                    _steps,
                    _loss,
                    _lr if _lr else None,
                    png_path,
                    title=chart_title,
                )
                print(f"  Chart saved -> {png_path}")
            except ImportError:
                logger.warning(
                    "matplotlib not installed \u2014 skip PNG chart. Install with: uv add matplotlib"
                )
    else:
        print(f"\n\u2717 Training {result['status']}: exit code {result.get('exit_code')}", file=sys.stderr)
        sys.exit(1)


def missing_base_models(root: Path | None = None) -> list[str]:
    """Absolute paths of the base model files absent under `root` (default:
    the project root). Empty when all three are in place. A fresh install
    without them would otherwise die deep inside kohya, so main() fails fast
    on this list instead."""
    root = _project_root if root is None else root
    return [
        str(root / rel)
        for rel in MODEL_PATHS.values()
        if not (root / rel).is_file()
    ]


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Reject conflicting concept/plan combinations before anything else
    _check_concept_args(args)
    _check_plan_args(args)

    # Validate mode
    if args.validate:
        dataset = ensure_dataset(args)
        _first_bs = int(args.batch_size)
        valid, warnings = validate_dataset(
            dataset,
            batch_size=_first_bs,
            training_type=args.type,
            strategy=args.strategy if args.type == "concept" else None,
        )
        if not valid:
            for w in warnings:
                print(f"  ERROR: {w}", file=sys.stderr)
            sys.exit(1)
        if warnings:
            print(f"\n  ({len(warnings)} warning(s) \u2014 training is still allowed)")
        sys.exit(0)

    # Base models must be in place before any real work: a missing file
    # here is a setup problem (fresh install), not a training error.
    missing = missing_base_models()
    if missing:
        print("ERROR: Base model files are missing:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        print(
            "  Download them from https://huggingface.co/circlestone-labs/Anima "
            "(split_files/) into the models/ directories above, then re-run "
            "(see README 'Model Setup').",
            file=sys.stderr,
        )
        sys.exit(1)

    dataset = ensure_dataset(args)
    training_type = args.type

    # Training gate: check validation marker
    if not check_validation(dataset):
        # Quote dataset path if it contains spaces for Windows cmd
        ds_display = dataset
        if " " in ds_display:
            ds_display = f'"{ds_display}"'
        print("ERROR: Dataset has not been validated.", file=sys.stderr)
        print(f"  Run: uv run python scripts/train.py --type {training_type} --dataset {ds_display} --validate", file=sys.stderr)
        sys.exit(1)

    # Resolve lora name (default: derived from the dataset folder name,
    # e.g. datasets/akumi -> Akumi-Anima for character,
    # datasets/some_name -> SomeName-Style-Anima for style)
    dataset_path = Path(dataset).resolve()
    if args.name:
        lora_name = args.name
    else:
        lora_name = derive_lora_name(dataset_path.name, training_type)

    _run_training(args, dataset_path, lora_name, training_type)


if __name__ == "__main__":
    main()
