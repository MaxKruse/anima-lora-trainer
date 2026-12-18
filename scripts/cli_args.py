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
    CONCEPT_STRATEGIES,
    SHARED_DEFAULTS,
    STYLE_DEFAULTS,
)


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

  # Train a concept LoRA: default sweeps all three strategies (one LoRA each)
  %(prog)s --type concept --dataset datasets/trap_doms_girl/

  # Train a single concept strategy only
  %(prog)s --type concept --dataset datasets/trap_doms_girl/ --strategy cosine-floor

  # Custom parameters and explicit output name
  %(prog)s --type character --dataset datasets/emiru/ --name Emiru --lr 0.0001 --bs 2 --network-dim 32
"""
    )

    # Type (required)
    parser.add_argument(
        "--type", "-t",
        choices=["character", "style", "concept"],
        required=True,
        help="Training type: character (dim=8, lr=0.0002, 2 phases: 75%% cosine at LR + 25%% constant at LR/5), "
             "style (dim=16, lr=0.0001, 2 phases: 50%% cosine floored at LR/10 + 50%% constant at LR/10) "
             "or concept (dim=16, lr=0.0001, single-phase strategy run; default is a sweep of all "
             "strategies, see --strategy)",
    )

    # Concept training strategy (concept only; default: sweep all strategies)
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        choices=list(CONCEPT_STRATEGIES),
        help="Concept training strategy [concept only]. "
             "constant: 400 steps at 0.0001; cosine-floor: 600 steps, cosine from 0.0001 floored at "
             "0.00005 (half the start LR); cosine-restarts: 800 steps, cosine with 4 restarts "
             "(all bs=4 budgets; they scale with batch size like character training). "
             "Default for concept: sweep all strategies (one LoRA per strategy in out/sweep-N/).",
    )
    parser.add_argument(
        "--run-plan",
        type=str,
        default=None,
        help=(
            'JSON plan for A/B/C... comparison runs: {"runs": [{"label": "A", '
            '"optimizer": "Automagic3", "scheduler": "constant", "max_steps": 400, '
            '"learning_rate": 0.0002, "strategy": "constant"}, ...]}. Every field is '
            "optional (type defaults apply); labels default to A, B, C.... Each run "
            "trains sequentially - N>1 runs land in out/run-N/<Name>-<Label>, and "
            "runs whose final model already exists are skipped. Conflicts with "
            "--strategy/--scheduler/--optimizer/--lr/--max-steps (the plan defines "
            "these per run)."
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
        help=f"LoRA dimension [default: {CHARACTER_DEFAULTS['network_dim']} (char) / {STYLE_DEFAULTS['network_dim']} (style)]",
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
        help=f"Learning rate [default: {CHARACTER_DEFAULTS['learning_rate']} (char) / {STYLE_DEFAULTS['learning_rate']} (style)]",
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
            "(char bs4=1000, style bs4=1200); one phase with the default "
            "Automagic3 optimizer, split 75/25 (char) or 50/50 (style) with "
            "--optimizer AdamW8Bit; manual override]"
        ),
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default=None,
        help=(
            "Optimizer [default: Automagic3 (self-adapting LR) for character/style, "
            "AdamW8Bit for concept]"
        ),
    )
    parser.add_argument(
        "--scheduler", "-s",
        type=str,
        default=SHARED_DEFAULTS["scheduler"],
        help=f"LR scheduler [default: {SHARED_DEFAULTS['scheduler']}]. Used verbatim in every phase; "
             "with the default (cosine) the per-phase annealing strategy applies - character runs "
             "cosine in phase 1 and constant at 1/5 of the LR in phase 2, style runs "
             "cosine_with_min_lr floored at 10%% of the LR for "
             "phase 1 and constant at 10%% for phase 2",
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


def _parse_learning_rate(args: argparse.Namespace, td: dict[str, Any]) -> float:
    """LR with a finite guard: NaN/inf pass a <= 0 check and would flow
    into the phase plan and training."""
    lr = (
        float(args.learning_rate)
        if args.learning_rate is not None
        else td["learning_rate"]
    )
    if not math.isfinite(lr):
        raise SystemExit("ERROR: --lr must be a finite number.")
    return lr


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

    return {
        "network_dim": int(args.network_dim) if args.network_dim is not None else td["network_dim"],
        "network_alpha": float(args.alpha),
        "learning_rate": _parse_learning_rate(args, td),
        "batch_size": int(args.batch_size),
        "max_steps": int(args.max_steps) if args.max_steps is not None else None,
        "strategy": args.strategy,
        "optimizer": args.optimizer if args.optimizer is not None else td["optimizer"],
        "scheduler": args.scheduler,
        "resolution": int(args.resolution),
        "mixed_precision": args.mixed_precision,
        "timestep_sampling": args.timestep_sampling,
        "gradient_checkpointing": not args.no_gradient_checkpointing,
        "cache_latents": not args.no_cache_latents,
        "qwen_image_vae_2d": not args.no_qwen_image_vae_2d,
        "cache_text_encoder": args.cache_text_encoder,
        "caption_tag_dropout_rate": args.caption_dropout,
        "keep_tokens": args.keep_tokens,
        "repeats": args.repeats,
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
