"""Dataset TOML config generator for kohya-ss training scripts.

Supports both single-folder datasets and multi-folder datasets
(e.g., base character + outfit variations in subdirectories).
"""

from pathlib import Path
from typing import Any

from scripts.constants import (
    BUCKET_MAX_RESO,
    BUCKET_MIN_RESO,
    BUCKET_RESOLUTION,
    BUCKET_RESO_STEPS,
    IMAGE_EXTENSIONS,
)

# TOML basic-string escapes (spec: \\ \" \b \t \n \f \r; other control
# characters as \uXXXX). The `toml` library's encoder cannot be used: its
# %r-based string writer corrupts Windows paths containing a backslash-x
# sequence (see _render_dataset_toml).
_TOML_BASIC_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def _toml_str(value: str) -> str:
    """Encode a Python string as a TOML basic string with spec-valid escapes."""
    chars = []
    for ch in value:
        escape = _TOML_BASIC_ESCAPES.get(ch)
        if escape is not None:
            chars.append(escape)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            chars.append(f"\\u{ord(ch):04X}")
        else:
            chars.append(ch)
    return '"' + "".join(chars) + '"'


def _toml_value(value: Any) -> str:
    """Render a bool/int/float/str scalar as a TOML value literal."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return _toml_str(value)
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _render_dataset_toml(config: dict[str, Any]) -> str:
    r"""Serialize the dataset config dict to TOML text.

    Hand-rolled because the ``toml`` library's string encoder corrupts
    Windows paths containing a backslash followed by 'x' (e.g. a
    ``C:\xfactor\...`` component) - emitting invalid escapes that kohya's
    parser rejects with "Reserved escape sequence used".
    """
    lines: list[str] = []
    for dataset in config["datasets"]:
        lines.append("[[datasets]]")
        for key, value in dataset.items():
            if key != "subsets":
                lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
        for subset in dataset["subsets"]:
            lines.append("[[datasets.subsets]]")
            for key, value in subset.items():
                lines.append(f"{key} = {_toml_value(value)}")
            lines.append("")
    lines.append("[general]")
    for key, value in config["general"].items():
        lines.append(f"{key} = {_toml_value(value)}")
    lines.append("")
    return "\n".join(lines)


def _count_images_in_dir(dir_path: Path) -> int:
    """Count image files in a single directory (non-recursive)."""
    return sum(
        1 for entry in dir_path.iterdir()
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS
    )


def _count_captions_in_dir(dir_path: Path) -> int:
    """Count .txt caption files in a single directory (non-recursive)."""
    return sum(
        1 for entry in dir_path.iterdir()
        if entry.is_file() and entry.suffix.lower() == ".txt"
    )


def discover_subsets(image_dir: str) -> list[dict[str, Any]]:
    """Discover all directories containing images (root + subdirectories).

    Scans the root directory and each immediate subdirectory for images.
    Returns a list of subset dicts:
    [
        {"image_dir": "/path/to/root", "num_images": 10, "num_captions": 10},
        {"image_dir": "/path/to/root/outfit1", "num_images": 8, "num_captions": 8},
        ...
    ]
    Only directories with >= 1 image are included.
    """
    root = Path(image_dir).resolve()
    if not root.exists() or not root.is_dir():
        return []

    subsets: list[dict[str, Any]] = []

    # Check root directory
    root_images = _count_images_in_dir(root)
    if root_images > 0:
        subsets.append({
            "image_dir": str(root),
            "num_images": root_images,
            "num_captions": _count_captions_in_dir(root),
        })

    # Check each immediate subdirectory
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            sub_images = _count_images_in_dir(entry)
            if sub_images > 0:
                subsets.append({
                    "image_dir": str(entry),
                    "num_images": sub_images,
                    "num_captions": _count_captions_in_dir(entry),
                })

    return subsets


def generate_dataset_toml(
    *,
    batch_size: int = 4,
    output_path: str = "dataset.toml",
    resolution: int = BUCKET_RESOLUTION,
    cache_text_encoder_outputs: bool = False,
    caption_tag_dropout_rate: float = 0.1,
    keep_tokens: int = 1,
    subsets: list[dict[str, Any]],
) -> str:
    """Generate a .toml dataset config for training.

    Serialized by a small built-in writer with spec-valid string escaping;
    the ``toml`` library's encoder corrupts Windows paths containing a
    backslash-x sequence (see _render_dataset_toml).

    Args:
        batch_size: Training batch size.
        output_path: Path to write the TOML file.
        resolution: Image resolution (default: 768).
        cache_text_encoder_outputs: If True, disable shuffle_caption,
            token_warmup_step, and caption_tag_dropout_rate (required by
            kohya-ss when --cache_text_encoder_outputs is used).
        caption_tag_dropout_rate: Probability of dropping each caption tag
            (default: 0.1). Overridden to 0.0 when caching is enabled.
        keep_tokens: Number of leading tokens to preserve from caption shuffle.
        subsets: List of subset dicts for the dataset (base folder first,
            then outfit subfolders). Each dict: {"image_dir": str,
            "num_repeats": int}.

    Returns:
        Path to the generated TOML file.
    """
    # Clamp resolution to Anima-supported bucket range
    min_reso = BUCKET_MIN_RESO
    max_reso = BUCKET_MAX_RESO
    bucket_steps = BUCKET_RESO_STEPS

    clamped = max(min_reso, min(resolution, max_reso))
    if resolution != clamped:
        import logging
        logging.warning(
            f"Resolution {resolution} clamped to {clamped} "
            f"(Anima supports {min_reso}-{max_reso}px)"
        )

    # When caching text encoder outputs, certain caption randomization
    # options are incompatible (kohya-ss AssertionError)
    if cache_text_encoder_outputs:
        shuffle_caption = False
        token_warmup_step = 0
        effective_dropout = 0.0
    else:
        shuffle_caption = True
        token_warmup_step = 0
        effective_dropout = caption_tag_dropout_rate

    # Build subsets list
    subsets_list = subsets

    config = {
        "general": {
            "shuffle_caption": shuffle_caption,
            "caption_extension": ".txt",
            "keep_tokens": keep_tokens,
            "token_warmup_step": token_warmup_step,
            "caption_tag_dropout_rate": effective_dropout,
        },
        "datasets": [
            {
                "enable_bucket": True,
                "resolution": clamped,
                "min_bucket_reso": min_reso,
                "max_bucket_reso": max_reso,
                "bucket_reso_steps": bucket_steps,
                "bucket_no_upscale": True,
                "batch_size": batch_size,
                "subsets": subsets_list,
            }
        ],
    }

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="\n") as f:
        f.write(_render_dataset_toml(config))

    return str(output)
