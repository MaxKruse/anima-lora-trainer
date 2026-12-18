"""Constants and defaults for LoRA training."""

from pathlib import Path

# ── Project root ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Shared defaults (used by args that don't vary by type) ───────────────
SHARED_DEFAULTS = {
    "optimizer": "Automagic3",  # self-adapting LR; concept overrides below
    # (concept strategies own the schedule and reject Automagic3)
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

# ── Character training defaults ──────────────────────────────────────────
CHARACTER_DEFAULTS = {
    **SHARED_DEFAULTS,
    "network_dim": 8,
    "network_alpha": 1,
    "learning_rate": 0.0002,   # phase 1 starts at this LR; phase 2 runs constant at 1/5 of it
    "batch_size": 4,
    "max_steps": 1000,         # auto-scaled from batch_size; two phases: 75% cosine at LR, 25% constant at LR/5
}

# ── Style training defaults ─────────────────────────────────────────────
# Same as character but: half LR, higher dim, two-phase annealing (50% cosine
# floored at LR/10, 50% constant at LR/10)
STYLE_DEFAULTS = {
    **CHARACTER_DEFAULTS,
    "network_dim": 16,
    "learning_rate": 0.0001,
    "max_steps": 1200,         # auto-scaled from batch_size; two phases: 50/50
}

# ── Concept training defaults ────────────────────────────────────────────
# Concept LoRA: a pose/composition concept (not a character, not a style).
# Same defaults as style (dim 16, start LR 0.0001); the step budget is not
# a fixed total but per-strategy (see CONCEPT_STRATEGIES + --strategy).
CONCEPT_DEFAULTS = {
    **STYLE_DEFAULTS,
    "max_steps": None,         # per-strategy budget, see calculate_concept_steps
    "optimizer": "AdamW8Bit",  # strategies own the schedule; Automagic3 rejected
}

# Default labels for --run-plan runs (A, B, C, ... Z, then 27, 28, ...).
PLAN_RUN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Concept training strategies; a default `--type concept` run sweeps all of
# them (one LoRA per strategy, see _concept_run_specs in scripts/train.py).
# Steps are the batch-size-4 budgets; other batch sizes scale with the
# character budget factors (see calculate_concept_steps). All strategies
# start at the type's default LR (0.0001) and are single-phase runs.
CONCEPT_STRATEGIES = {
    "constant": {
        "steps_bs4": 400,
        "scheduler": "constant",
    },
    "cosine-floor": {
        "steps_bs4": 600,
        "scheduler": "cosine_with_min_lr",
        "min_lr_ratio": 0.5,  # floor at half the starting LR (0.00005 at default)
    },
    "cosine-restarts": {
        "steps_bs4": 800,
        "scheduler": "cosine_with_restarts",
        "num_cycles": 4,      # 4 cosine waves = 4 restarts
    },
}

# ── Validation limits ────────────────────────────────────────────────────
MIN_IMAGES_PER_FOLDER = 10
MAX_IMAGES_PER_FOLDER = 25
MAX_IMAGES_PER_OUTFIT = 15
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
