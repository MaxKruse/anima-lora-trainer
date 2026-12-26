"""Constants and defaults for LoRA training."""

import os
from pathlib import Path

# ── Project root ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Shared defaults (used by args that don't vary by type) ───────────────
SHARED_DEFAULTS = {
    # A self-adapting optimizer (Automagic3 by default; --optimizer selects
    # Automagic5) owns the learning-rate schedule. Kohya still needs a
    # scheduler argument, so use an inert constant schedule.
    "optimizer": "Automagic3",
    "scheduler": "constant",
    "resolution": 768,
    "mixed_precision": "bf16",
    "timestep_sampling": "sigmoid",
    "gradient_checkpointing": True,
    "cache_latents": True,
    "cache_text_encoder": False,
    "qwen_image_vae_2d": True,
    "caption_tag_dropout_rate": 0.1,
    "keep_tokens": 1,
    "rebalance_buckets": True,
    "compile": False,
}

# ── Character training defaults ──────────────────────────────────────────
CHARACTER_DEFAULTS = {
    **SHARED_DEFAULTS,
    "network_dim": 8,
    "network_alpha": 1,
    "learning_rate": 0.0002,
    "batch_size": 4,
    "max_steps": 1000,
}

# ── Style training defaults ─────────────────────────────────────────────
STYLE_DEFAULTS = {
    **CHARACTER_DEFAULTS,
    "network_dim": 16,
    "learning_rate": 0.0001,
    "max_steps": 1600,
}

# ── Concept training defaults ────────────────────────────────────────────
# A compact concept LoRA with a higher launch LR than style training.
CONCEPT_DEFAULTS = {
    **STYLE_DEFAULTS,
    "network_dim": 4,
    "learning_rate": 0.0002,
    "max_steps": 1000,
}

# ── Validation limits ────────────────────────────────────────────────────
MIN_IMAGES_PER_FOLDER = 10
MAX_IMAGES_PER_FOLDER = 25
MAX_IMAGES_PER_OUTFIT = 15
MAX_IMAGES_BASE = 25

# ── Bucket limits ────────────────────────────────────────────────────────
# The generated dataset.toml trains with bucket_no_upscale=True and 16 px
# steps, so each image's bucket is derived from its pixel size. Anima's DiT
# positional embeddings (sd-scripts/library/anima_utils.py: max_img_h and
# max_img_w of 512 latent pixels, VAE downscale 8) assert when a bucket side
# exceeds 4096 px; a side below 16 px rounds to a zero-width bucket.
BUCKET_RESOLUTION = 768
BUCKET_MIN_RESO = 768
BUCKET_MAX_RESO = 1024
BUCKET_RESO_STEPS = 16
MAX_BUCKET_SIDE = 4096

# ── Training bounds ──────────────────────────────────────────────────────
# User-supplied learning rates stay inside this range (Anima trains best
# around 0.000075 x batch size).
LEARNING_RATE_MIN = 0.00001
LEARNING_RATE_MAX = 0.001

# Auto step budgets clamp to this range after batch-size scaling.
AUTO_STEPS_MIN = 600
AUTO_STEPS_MAX = 2000

VALIDATION_MARKER = ".validation.json"

# ── Model paths ──────────────────────────────────────────────────────────
MODEL_PATHS = {
    "diffusion_model": "models/diffusion_model/anima-base-v1.0.safetensors",
    "vae": "models/vae/qwen_image_vae.safetensors",
    "text_encoder": "models/text_encoder/qwen_3_06b_base.safetensors",
}


def model_paths(root: Path | None = None) -> dict[str, Path]:
    """Absolute base-model paths for a runtime root.

    ANIMA_MODELS_DIR (set by the Studio backend from the app settings,
    docs/adr/0003-model-storage.md) replaces the <root>/models directory;
    the subfolder layout underneath is unchanged, so manual placement and
    the in-app model manager agree. An explicit *root* argument (tests,
    tooling) wins over the environment override.
    """
    if root is None:
        override = os.environ.get("ANIMA_MODELS_DIR")
        if override:
            base = Path(override)
            return {
                key: base / Path(rel).relative_to("models")
                for key, rel in MODEL_PATHS.items()
            }
        root = PROJECT_ROOT
    return {key: root / rel for key, rel in MODEL_PATHS.items()}

# ── Image extensions ─────────────────────────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".jfif", ".jif"}

# ── Eval defaults ────────────────────────────────────────────────────────
DEFAULT_EVAL_CONFIG = str(PROJECT_ROOT / "eval.config.json")
