"""CLI argument parsing for LoRA training.

Handles argument definition, parsing, and conversion to training params.
"""

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any

from scripts.constants import (
    CHARACTER_DEFAULTS,
    CONCEPT_DEFAULTS,
    LEARNING_RATE_MAX,
    LEARNING_RATE_MIN,
    SHARED_DEFAULTS,
    STYLE_DEFAULTS,
)
from scripts.stage_plan import OPTIMIZERS


def _type_defaults(type_: str) -> dict[str, Any]:
    """Get type-specific defaults."""
    return {
        "style": STYLE_DEFAULTS,
        "concept": CONCEPT_DEFAULTS,
    }.get(type_, CHARACTER_DEFAULTS)


def derive_lora_name(dataset_name: str, training_type: str) -> str:
    """Derive the default LoRA name from the dataset folder name.

    Runs of non-alphanumeric characters (spaces, '-', '_', ...) separate
    words; each word is capitalized (first letter only, existing case
    kept) and joined into CamelCase: 'some_name' -> 'SomeName',
    'blob cg' -> 'BlobCg'. Character names get the '-Anima' suffix,
    style names '-Style-Anima'.
    """
    words = re.split(r"[^0-9A-Za-z]+", dataset_name)
    camel = "".join(w[:1].upper() + w[1:] for w in words if w)
    if not camel:
        camel = dataset_name
    suffix = {
        "style": "-Style-Anima",
        "concept": "-Concept",
    }.get(training_type, "-Anima")
    return f"{camel}{suffix}"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the training CLI."""
    parser = argparse.ArgumentParser(
        description="LoRA Trainer — character, style and concept LoRA training on Anima",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate a dataset
  %(prog)s --type character --dataset datasets/emiru/ --validate

  # Train a character LoRA with defaults (name derived: Emiru-Anima)
  %(prog)s --type character --dataset datasets/emiru/

  # Train a style LoRA (lower LR, more steps, higher dim;
  # name derived: Blobcg-Style-Anima)
  %(prog)s --type style --dataset datasets/blobcg/

  # Train a concept LoRA (dim=4, lr=0.0002, 1000 steps at bs=4)
  %(prog)s --type concept --dataset datasets/trap_doms_girl/

  # Custom parameters and explicit output name
  %(prog)s --type character --dataset datasets/emiru/ --name Emiru --lr 0.0001 --bs 2 --network-dim 32
"""
    )

    # Type (required)
    parser.add_argument(
        "--type", "-t",
        choices=["character", "style", "concept"],
        required=True,
        help="Training type: character (dim=8, lr=0.0002, 1000 steps), "
             "style (dim=16, lr=0.0001, 1600 steps), or concept "
             "(dim=4, lr=0.0002, 1000 steps); all use one self-adapting optimizer run (bs=4 defaults)",
    )

    parser.add_argument(
        "--stage-plan",
        type=str,
        default=None,
        help=(
            'JSON plan for sequential stages: {"stages": [{"max_steps": 400, '
            '"learning_rate": 0.0002}, ...]}. All stages continue training the same '
            "LoRA with the carried optimizer state; max_steps is the extra steps a "
            "stage adds and learning_rate optionally resets the launch LR at the "
            "stage start. Earlier stages save out/<Name>_stageN.safetensors "
            "(1-based N); the final stage saves out/<Name>.safetensors. "
            "Conflicts with --lr/--max-steps "
            "(the plan defines these per stage)."
        ),
    )

    # Validate
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate dataset (check folder structure, image count, captions) and exit",
    )

    # Dataset (not required so --help works without it)
    parser.add_argument(
        "--dataset", "-d",
        default=None,
        help="Path to dataset directory (must contain img/ and out/ subdirectories)",
    )

    # Name
    parser.add_argument(
        "--name", "-n",
        help="LoRA output name (default: dataset folder name, CamelCased with a type suffix: "
             "emiru -> Emiru-Anima, blob_cg -> BlobCg-Style-Anima)",
    )

    # Output
    parser.add_argument(
        "--output", "-o",
        help="Output directory (default: <dataset>/out/)",
    )

    # ── Training parameters ──────────────────────────────────────────────
    parser.add_argument(
        "--network-dim",
        type=str,
        default=None,
        help=f"LoRA dimension [default: {CHARACTER_DEFAULTS['network_dim']} (char) / {STYLE_DEFAULTS['network_dim']} (style) / {CONCEPT_DEFAULTS['network_dim']} (concept)]",
    )
    parser.add_argument(
        "--alpha", "-a",
        type=str,
        default=str(CHARACTER_DEFAULTS["network_alpha"]),
        help=f"LoRA alpha [default: {CHARACTER_DEFAULTS['network_alpha']}]",
    )
    parser.add_argument(
        "--learning-rate", "--lr",
        type=str,
        default=None,
        help=f"Learning rate [default: {CHARACTER_DEFAULTS['learning_rate']} (char/concept) / {STYLE_DEFAULTS['learning_rate']} (style)]",
    )
    parser.add_argument(
        "--batch-size", "--bs",
        type=str,
        default=str(CHARACTER_DEFAULTS["batch_size"]),
        help=f"Batch size [default: {CHARACTER_DEFAULTS['batch_size']}]",
    )
    parser.add_argument(
        "--max-steps", "--ss",
        type=str,
        default=None,
        help=(
            "Total training steps [default: auto from batch_size and type "
            "(char bs4=1000, style bs4=1600, concept bs4=1000); one optimizer run]"
        ),
    )
    parser.add_argument(
        "--optimizer",
        type=str.lower,
        choices=list(OPTIMIZERS),
        default=None,
        help=(
            "Optimizer [default: automagic3]. automagic3/automagic5 are the "
            "self-adapting LR optimizers (automagic5 is for finishing "
            "stages); adamw and adamw8bit use the learning-rate scheduler "
            "selected per stage"
        ),
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default=str(SHARED_DEFAULTS["resolution"]),
        help=f"Resolution [default: {SHARED_DEFAULTS['resolution']}]",
    )
    parser.add_argument(
        "--repeats", "-r",
        type=int,
        default=None,
        help="Override num_repeats (auto: single epoch, repeats = ceil(max_steps*batch_size/num_images))",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing",
    )
    parser.add_argument(
        "--no-cache-latents",
        action="store_true",
        help="Disable latent caching",
    )
    parser.add_argument(
        "--no-qwen-image-vae-2d",
        action="store_true",
        help="Use the default 3D Qwen-Image VAE instead of the image-only 2D VAE (slower, more VRAM; 2D is numerically equivalent for images)",
    )
    parser.add_argument(
        "--cache-text-encoder",
        action="store_true",
        help="Enable text encoder output caching",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        default=SHARED_DEFAULTS["mixed_precision"],
        help=f"Mixed precision [default: {SHARED_DEFAULTS['mixed_precision']}]",
    )
    parser.add_argument(
        "--timestep-sampling",
        type=str,
        default=SHARED_DEFAULTS["timestep_sampling"],
        help=f"Timestep sampling [default: {SHARED_DEFAULTS['timestep_sampling']}]",
    )
    parser.add_argument(
        "--caption-dropout",
        type=float,
        default=SHARED_DEFAULTS["caption_tag_dropout_rate"],
        help=f"Caption tag dropout rate [default: {SHARED_DEFAULTS['caption_tag_dropout_rate']}]",
    )
    parser.add_argument(
        "--keep-tokens",
        type=int,
        default=SHARED_DEFAULTS["keep_tokens"],
        help=f"Keep first N tokens from shuffle [default: {SHARED_DEFAULTS['keep_tokens']}]",
    )
    parser.add_argument(
        "--no-rebalance-buckets",
        action="store_false",
        dest="rebalance_buckets",
        default=SHARED_DEFAULTS["rebalance_buckets"],
        help="Disable bucket rebalancing (on by default)",
    )
    parser.add_argument(
        "--bucket-dominance-threshold",
        type=float,
        default=0.20,
        help="Dominant bucket share threshold that triggers rebalancing [default: 0.20]",
    )
    parser.add_argument(
        "--bucket-rebalance-max-aug",
        type=int,
        default=64,
        help="Maximum random-crop augmented samples for bucket rebalance [default: 64]",
    )
    parser.add_argument(
        "--bucket-rebalance-seed",
        type=int,
        default=42,
        help="Random seed for bucket rebalance crop selection [default: 42]",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        default=SHARED_DEFAULTS["compile"],
        help="Per-block torch.compile for the DiT (requires triton-windows); adds VRAM + per-bucket recompile overhead [default: off]",
    )

    return parser


def _parse_positive_float(raw: str, flag: str) -> float:
    """Parse a finite, strictly positive float or exit with a readable error."""
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise SystemExit(f"ERROR: {flag} must be a finite positive number.")
    return value


def _parse_int_at_least(raw: str, flag: str, minimum: int) -> int:
    """Parse an integer at or above ``minimum`` or exit with a readable error."""
    value = int(raw)
    if value < minimum:
        raise SystemExit(f"ERROR: {flag} must be an integer >= {minimum}.")
    return value


def _parse_learning_rate(args: argparse.Namespace, td: dict[str, Any]) -> float:
    """Use the type default unless an in-range, finite --lr override is given."""
    if args.learning_rate is None:
        return td["learning_rate"]
    value = float(args.learning_rate)
    if not math.isfinite(value) or not (
        LEARNING_RATE_MIN <= value <= LEARNING_RATE_MAX
    ):
        raise SystemExit(
            f"ERROR: --lr must be a finite number in "
            f"[{LEARNING_RATE_MIN}, {LEARNING_RATE_MAX}]."
        )
    return value


def parse_params(
    args: argparse.Namespace,
    training_type: str = "character",
) -> dict[str, Any]:
    """Parse CLI args into a training params dict.

    Uses type-specific defaults for network_dim, learning_rate, and max_steps.
    When a param is not explicitly set (None), the type-specific default is used.
    max_steps is always None so that run_single_training can auto-calculate from batch_size.
    """
    td = _type_defaults(training_type)
    repeats = args.repeats
    if repeats is not None and repeats < 0:
        raise SystemExit("ERROR: --repeats must be zero or greater.")

    return {
        "network_dim": (
            _parse_int_at_least(args.network_dim, "--network-dim", 1)
            if args.network_dim is not None
            else td["network_dim"]
        ),
        "network_alpha": _parse_positive_float(args.alpha, "--alpha"),
        "learning_rate": _parse_learning_rate(args, td),
        "batch_size": _parse_int_at_least(args.batch_size, "--batch-size", 1),
        "max_steps": (
            _parse_int_at_least(args.max_steps, "--max-steps", 1)
            if args.max_steps is not None
            else None
        ),
        "optimizer": (
            OPTIMIZERS[args.optimizer] if args.optimizer else td["optimizer"]
        ),
        "scheduler": td["scheduler"],
        "resolution": int(args.resolution),
        "mixed_precision": args.mixed_precision,
        "timestep_sampling": args.timestep_sampling,
        "gradient_checkpointing": not args.no_gradient_checkpointing,
        "cache_latents": not args.no_cache_latents,
        "qwen_image_vae_2d": not args.no_qwen_image_vae_2d,
        "cache_text_encoder": args.cache_text_encoder,
        "caption_tag_dropout_rate": args.caption_dropout,
        "keep_tokens": args.keep_tokens,
        "repeats": repeats,
        "rebalance_buckets": args.rebalance_buckets,
        "bucket_dominance_threshold": args.bucket_dominance_threshold,
        "bucket_rebalance_max_aug": args.bucket_rebalance_max_aug,
        "bucket_rebalance_seed": args.bucket_rebalance_seed,
        "compile": args.compile,
    }


def ensure_dataset(args: argparse.Namespace) -> str:
    """Validate that --dataset was provided for non-help operations.

    Returns the dataset path string.

    Raises:
        SystemExit: If --dataset is not provided.
    """
    if args.dataset is None:
        print("ERROR: --dataset is required.", file=sys.stderr)
        raise SystemExit(1)
    # Strip surrounding quotes and normalize path for OS-agnostic handling
    ds = args.dataset.strip().strip('"').strip("'")
    # Resolve to absolute path and use POSIX separators for consistency
    normalized = Path(ds).resolve().as_posix()
    return normalized
