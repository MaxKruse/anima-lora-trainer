"""Constants and defaults for LoRA training."""

from pathlib import Path

# ── Project root ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Character training defaults ──────────────────────────────────────────
CHARACTER_DEFAULTS = {
    "network_dim": 8,
    "network_alpha": 1,
    "learning_rate": 0.0002,   # phase 1 starts at this LR; phase 2 runs at 1/5 of it
    "batch_size": 4,
    "max_steps": 1000,         # auto-scaled from batch_size; two phases: 40% at LR, 60% at LR/5
    "optimizer": "AdamW8Bit",
    "scheduler": "cosine",
    "resolution": 768,
    "mixed_precision": "bf16",
    "timestep_sampling": "sigmoid",
    "gradient_checkpointing": True,
    "cache_latents": True,
    "cache_text_encoder": False,
    "qwen_image_vae_2d": True,   # image-only 2D VAE (numerically equivalent, faster, less VRAM)
    "caption_tag_dropout_rate": 0.1,
    "keep_tokens": 1,
    "rebalance_buckets": True,
    "compile": False,
}

# ── Style training defaults ─────────────────────────────────────────────
# Same as character but: half LR, single phase, higher dim
STYLE_DEFAULTS = {
    **CHARACTER_DEFAULTS,
    "network_dim": 16,
    "learning_rate": 0.0001,
    "max_steps": 1200,         # auto-scaled from batch_size (single phase, no LR split)
}

# ── Shared defaults (used by args that don't vary by type) ───────────────
SHARED_DEFAULTS = {
    "optimizer": "AdamW8Bit",
    "scheduler": "cosine",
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

# ── Validation limits ────────────────────────────────────────────────────
MIN_IMAGES_PER_FOLDER = 10
MAX_IMAGES_PER_FOLDER = 25
MIN_IMAGES_PER_OUTFIT = 15
MAX_IMAGES_BASE = 25

VALIDATION_MARKER = ".validation.json"

# ── Model paths ──────────────────────────────────────────────────────────
MODEL_PATHS = {
    "diffusion_model": "models/diffusion_model/anima-base-v1.0.safetensors",
    "vae": "models/vae/qwen_image_vae.safetensors",
    "text_encoder": "models/text_encoder/qwen_3_06b_base.safetensors",
}

# ── Image extensions ─────────────────────────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".jfif", ".jif"}

# ── Eval defaults ────────────────────────────────────────────────────────
DEFAULT_EVAL_CONFIG = str(PROJECT_ROOT / "eval.config.json")
