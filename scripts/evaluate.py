"""Standalone LoRA evaluation script.

Discovers all .safetensors files in a training output directory and its
subdirectories, and uses sd-server to generate comparison images at
multiple resolutions.

Starts and stops sd-server automatically (binary path from the eval config).

Usage:
    # Evaluate all LoRAs in an output folder
    uv run python scripts/evaluate.py --dataset datasets/froot/img --output datasets/froot/out

    # Custom caption instead of random pick
    uv run python scripts/evaluate.py --dataset datasets/froot/img --output datasets/froot/out --caption "1girl, red hair"

    # Dry run (list LoRAs without generating images)
    uv run python scripts/evaluate.py --dataset datasets/froot/img --output datasets/froot/out --dry-run

    # Custom config, seed, and server URL
    uv run python scripts/evaluate.py --dataset datasets/froot/img --output datasets/froot/out --eval-config eval.config.json --seed 1234 --server-url http://127.0.0.1:1234
"""

import argparse
import logging
import sys
from pathlib import Path

# ── Project setup ────────────────────────────────────────────────────────
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from scripts.evaluation import (
    EVAL_RESOLUTIONS,
    discover_all_loras,
    load_eval_config,
    run_evaluation,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


def run_evaluate(
    dataset_dir: Path,
    output_dir: Path,
    eval_config_path: str | None,
    caption: str | None,
    seed: int | None,
    server_url: str | None,
    sd_server_path: str | None,
    dry_run: bool,
) -> int:
    """Run the full evaluation pipeline.

    Returns the number of successful inferences (0 on failure).
    """
    config = load_eval_config(eval_config_path)
    if seed is not None:
        config["seed"] = seed
    if server_url is not None:
        config["server_url"] = server_url
    if sd_server_path is not None:
        config["sd_server_path"] = sd_server_path

    # Discover and list LoRAs up front (dry runs stop here, no server)
    loras = discover_all_loras(output_dir)
    if not loras:
        logger.error("No LoRA (.safetensors) files found in %s", output_dir)
        return 0
    logger.info("Discovered %d LoRA(s):", len(loras))
    for _, label in loras:
        logger.info("  - %s", label)

    if dry_run:
        logger.info(
            "Dry run - would generate %d images (%d LoRAs x %d resolutions)",
            len(loras) * len(EVAL_RESOLUTIONS),
            len(loras),
            len(EVAL_RESOLUTIONS),
        )
        return 0

    if caption is not None:
        logger.info("Using provided caption: %s", caption[:100])

    return run_evaluation(config, str(output_dir), str(dataset_dir), caption)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained LoRAs by generating comparison images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate all LoRAs in an output folder
  %(prog)s --dataset datasets/froot/img --output datasets/froot/out

  # Custom caption
  %(prog)s --dataset datasets/froot/img --output datasets/froot/out --caption "1girl, red hair, standing"

  # Dry run (list LoRAs without generating images)
  %(prog)s --dataset datasets/froot/img --output datasets/froot/out --dry-run

  # Custom seed and config
  %(prog)s --dataset datasets/froot/img --output datasets/froot/out --seed 1234 --eval-config eval.config.json
""",
    )
    parser.add_argument(
        "--dataset", "-d",
        required=True,
        help="Path to the dataset img/ directory (for caption selection)",
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Path to the training output directory (contains .safetensors files)",
    )
    parser.add_argument(
        "--caption", "-c",
        default=None,
        help="Caption to use for all images (default: pick random from dataset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed for inference (default: from config or 42)",
    )
    parser.add_argument(
        "--eval-config",
        type=str,
        default=None,
        help="Path to eval config JSON (default: eval.config.json or auto-generated)",
    )
    parser.add_argument(
        "--sd-server-path",
        type=str,
        default=None,
        help="Path to sd-server.exe binary (default: from eval config)",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="sd-server URL (default: from eval config or http://127.0.0.1:1234)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List discovered LoRAs without running inference",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    dataset_path = Path(args.dataset).resolve()
    output_path = Path(args.output).resolve()

    if not dataset_path.is_dir():
        logger.error("Dataset directory does not exist: %s", dataset_path)
        sys.exit(1)

    if not output_path.is_dir():
        logger.error("Output directory does not exist: %s", output_path)
        sys.exit(1)

    success = run_evaluate(
        dataset_dir=dataset_path,
        output_dir=output_path,
        eval_config_path=args.eval_config,
        caption=args.caption,
        seed=args.seed,
        server_url=args.server_url,
        sd_server_path=args.sd_server_path,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        sys.exit(0)

    if success == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
