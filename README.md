# LoRA Trainer

Train Anima character and style LoRA models via a lightweight CLI wrapper around [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts).

## Prerequisites

- **Python 3.10+** with [uv](https://docs.astral.sh/uv/)
- **NVIDIA GPU** (RTX 30-series or newer, CUDA-enabled)
- **Base model files** (see [Model Setup](#model-setup) below)
- **sd.cpp** (`sd-server` binary) - only needed for evaluation (`--evaluate`, `lora-evaluate`)

## Installation

```bash
# Clone with --recursive to include the sd-scripts submodule
git clone --recursive https://github.com/MaxKruse/lora-matrix-trainer.git
cd lora-matrix-trainer

# If you already cloned without --recursive, initialize the submodule:
git submodule update --init --recursive
```

### Environment Setup

`uv` manages the virtual environment automatically. Run:

```bash
# Detect GPU and generate pyproject.toml with correct CUDA index (cu128 or cu130)
uv run python scripts/setup_env.py

# Install dependencies into .venv (creates it if missing)
uv sync
```

On Windows, activate the venv manually if needed:
```bash
.venv\Scripts\activate
```

On Linux/macOS:
```bash
source .venv/bin/activate
```

Alternatively, prefix commands with `uv run` to use the venv without activating:
```bash
uv run python scripts/train.py --type character --dataset datasets/my-char/ --validate
```

### CLI Commands

After `uv sync`, two commands are registered and available from the venv:

| Command | Description |
|---------|-------------|
| `lora-train` | Train LoRAs (character or style) |
| `lora-evaluate` | Run inference on trained LoRAs for comparison |

Use them with `uv run` (no activation needed):
```bash
uv run lora-train --type character --dataset datasets/my-char/ --validate
uv run lora-train --type character --dataset datasets/my-char/ --name MyChar
uv run lora-evaluate --dataset datasets/my-char/img/ --output datasets/my-char/out/
```

Or activate the venv first and call them directly:
```bash
# Windows
.venv\Scripts\activate
lora-train --type character --dataset datasets/my-char/ --validate

# Linux/macOS
source .venv/bin/activate
lora-train --type character --dataset datasets/my-char/ --validate
```

### Model Setup

Download these base models into the `models/` directory:

| Model | Directory | File | Source |
|-------|-----------|------|--------|
| Diffusion | `models/diffusion_model/` | `anima-base-v1.0.safetensors` | [Anima release](https://huggingface.co/SkT/Anima) |
| Text Encoder | `models/text_encoder/` | `qwen_3_06b_base.safetensors` | [Qwen3 0.6B Base](https://huggingface.co/Qwen/Qwen3-0.6B) |
| VAE | `models/vae/` | `qwen_image_vae.safetensors` | Included with Anima release |

The `sd-scripts` submodule (kohya-ss training engine) is included automatically via `--recursive` clone.

## Quick Start

```bash
# 1. Set up your dataset folder
mkdir -p datasets/emiru/img
mkdir -p datasets/emiru/out
# Place images + .txt captions in datasets/emiru/img/

# 2. Validate your dataset (mandatory)
uv run python scripts/train.py --type character --dataset datasets/emiru/ --validate

# 3. Train a character LoRA (uses proven defaults)
uv run python scripts/train.py --type character --dataset datasets/emiru/ --name Emiru-Anima

# 4. Train a style LoRA (lower LR, more steps, higher dim)
uv run python scripts/train.py --type style --dataset datasets/blobcg/ --name BlobCG-Style
```

**Validation is mandatory.** Training will refuse to start until you've run `--validate` on the dataset.

## Dataset Requirements

Each dataset is a single folder containing `img/` and `out/` subdirectories:

```
datasets/emiru/
  img/
    image001.jpg
    image001.txt    ← comma-separated tags, trigger word last
    image001.tags   ← booru tags only (optional, from Caption-Studio)
    image002.jpg
    image002.txt
    ...
  out/              ← training output (created automatically if missing)
```

### Clean LoRA Metadata via `.tags` Files (Automatic)

If you used Caption-Studio's **For Anima** mode to generate captions, each image has two files:

| File | Content | Use |
|------|---------|-----|
| `image.txt` | Full caption (booru tags + natural language) | Training prompts |
| `image.tags` | Booru tags only | Clean LoRA metadata |

The trainer **auto-detects** `.tags` files. When 80%+ of images have matching `.tags` files, the post-training step replaces the contaminated `ss_tag_frequency` metadata in all `.safetensors` files (checkpoints + final model) with clean tag counts from `.tags` files. This removes natural language sentences from the embedded metadata while keeping training on the full `.txt` captions.

No CLI flag needed - it happens automatically if `.tags` files are present. The validation step reports detection status:

```
  .tags files: 15/15 (100%) — clean metadata swap enabled
```

### Multiple Outfits / Variations

Subdirectories inside `img/` are scanned automatically. Each folder with images becomes a separate training subset:

```
datasets/character/
  img/
    base/            ← base character images
    outfit1/         ← outfit variation 1
    outfit2/         ← outfit variation 2
  out/
```

Each subdirectory gets its own `[[datasets.subsets]]` entry in the generated `dataset.toml`.

**Recommended:** 12-20 total images (across all folders) spanning different poses, outfits, and aspect ratios.

### Deduplicate Download Batches

Download batches often contain the same picture at multiple resolutions (full PNG plus a downscaled JPEG preview) or re-uploads with added captions or minor edits. Training on all of them double-weights the duplicates, so dedupe the download folder before moving images into `img/`:

```bash
uv run python scripts/dedupe_images.py datasets/<name>/downloads/           # dry run: groups + space to free
uv run python scripts/dedupe_images.py datasets/<name>/downloads/ --apply    # delete lower-quality copies
```

Each duplicate group keeps the highest-quality file (most pixels, then largest file size). Detection is three-stage: a resolution-robust dHash pre-filter, normalized pixel-difference (MAD) checks with per-block limits, and an unmatched-edge check that keeps re-uploads with added text or overlays distinct from the originals.

### Validate Before Training (Mandatory)

```bash
uv run python scripts/train.py --type character --dataset datasets/emiru/ --validate
```

Checks folder structure (`img/` and `out/`), image counts, caption coverage, and per-folder limits. Warnings are non-blocking - only hard errors (missing directory, no images, no captions) prevent training.

Side effects of `--validate`:
- Non-JPG images (`png`, `webp`, `bmp`, `tiff`, `jfif`) are converted to JPG in place; matching `.txt` captions are renamed to follow.
- Creates `out/` if missing.
- Writes `.validation.json`, which is bound to the dataset's absolute path - re-run `--validate` after moving or renaming a dataset.

## Training Types

### Character Training (`--type character`)

For single-character LoRAs. Uses compact rank and aggressive learning rate for fast convergence on character identity.

```bash
uv run python scripts/train.py --type character --dataset datasets/emiru/ --name Emiru-Anima
```

**Defaults:** dim=8, alpha=1, lr=0.0002, steps=1000 total (bs=4), two phases: 400 @ lr, then 600 @ lr/5

### Style Training (`--type style`)

For art style LoRAs. Uses lower learning rate, more steps, and higher dimension for broader style capture.

```bash
uv run python scripts/train.py --type style --dataset datasets/blobcg/ --name BlobCG-Style
```

**Defaults:** dim=16, alpha=1, lr=0.0001, steps=1200 (bs=4)

### Custom Parameters

Override any default:

```bash
uv run python scripts/train.py --type character --dataset datasets/emiru/ --name Emiru --lr 0.0001 --bs 2 --network-dim 32

# disable bucket rebalance
uv run python scripts/train.py --type character --dataset datasets/emiru/ --name Emiru --no-rebalance-buckets
```

**Cancel** a running job:
```bash
echo > jobs/<lora-name>.cancel
```

## CLI Reference

### Required

| Flag | Description |
|------|-------------|
| `--dataset`, `-d` | Path to dataset directory (must contain `img/` and `out/`) |
| `--type`, `-t` | `character` or `style` |

### Mode

| Flag | Description |
|------|-------------|
| `--validate` | Validate dataset and exit |

### Output

| Flag | Description |
|------|-------------|
| `--name`, `-n` | LoRA output name (default: dataset folder name) |
| `--output`, `-o` | Output directory (default: `<dataset>/out/`) |

### Training Parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--network-dim` | 8 (char) / 16 (style) | LoRA rank (dimension) |
| `--alpha`, `-a` | 1 | LoRA alpha (effective scale = alpha/dim) |
| `--learning-rate`, `--lr` | 0.0002 (char) / 0.0001 (style) | Learning rate |
| `--batch-size`, `--bs` | 4 | Training batch size |
| `--max-steps`, `--ss` | auto | Total training steps (auto from batch_size and type; character splits 40/60 into phases) |
| `--optimizer` | AdamW8Bit | Optimizer type |
| `--scheduler`, `-s` | cosine | LR scheduler |
| `--resolution` | 768 | Image resolution (768-1024) |
| `--repeats`, `-r` | auto | Override num_repeats (auto: single epoch covering the full step budget) |
| `--mixed-precision` | bf16 | fp16 / bf16 / no |
| `--timestep-sampling` | sigmoid | sigma / uniform / sigmoid / shift / flux_shift |
| `--caption-dropout` | 0.1 | Caption tag dropout rate (0.0-1.0) |
| `--keep-tokens` | 1 | Keep first N tokens from caption shuffle |
| `--no-gradient-checkpointing` | off | Disable gradient checkpointing |
| `--no-cache-latents` | off | Disable latent caching |
| `--no-qwen-image-vae-2d` | off | Use the default 3D Qwen-Image VAE instead of the image-only 2D VAE (slower, more VRAM; 2D is numerically equivalent for images) |
| `--cache-text-encoder` | off | Enable text encoder caching (also freezes the text encoder and disables caption shuffle + dropout) |
| `--no-rebalance-buckets` | off | Disable bucket rebalancing (on by default: detects dominant bucket skew and adds random-crop augmented samples) |
| `--compile` | off | Opt-in per-block torch.compile (triton-windows); adds VRAM + per-bucket recompile overhead |
| `--bucket-dominance-threshold` | 0.20 | Dominant bucket share that triggers rebalance |
| `--bucket-rebalance-max-aug` | 64 | Max augmented crops for rebalance |
| `--bucket-rebalance-seed` | 42 | RNG seed for rebalance crop generation |

### Evaluation

| Flag | Description |
|------|-------------|
| `--evaluate` | Run sd.cpp inference on all LoRAs in the output dir after training (samples go to `out/samples/`) |
| `--eval-config` | Path to eval config JSON |

Evaluation (both the post-training `--evaluate` flag and the standalone runner) uses one shared pipeline: it starts `sd-server` itself (binary path from the eval config), discovers every LoRA in the output directory (top-level files, `.work/` checkpoints, and per-perm subdirectories), generates images at fixed resolutions (832x1216, 1024x1024, 1280x768) with a 1.5x hires fix for each, then stops the server. Samples are written to `<output>/samples/`. `eval.config.json` is created automatically with defaults if missing - see `eval.config.example.json`.

`lora-evaluate` (standalone registered CLI command) flags:

| Flag | Description |
|------|-------------|
| `--dataset`, `-d` | Dataset `img/` directory (required, used to pick a caption) |
| `--output`, `-o` | Training output directory to scan for LoRAs (required) |
| `--caption`, `-c` | Caption for all images (default: random pick from dataset) |
| `--seed` | Inference seed (default: from config or 42) |
| `--eval-config` | Path to eval config JSON |
| `--sd-server-path` | Path to `sd-server` binary (default: from config) |
| `--server-url` | sd-server URL (default: from config or `http://127.0.0.1:1234`) |
| `--dry-run` | List discovered LoRAs without generating images |
| `--verbose`, `-v` | Enable debug logging |

## Default Parameters

### Character Training

| Parameter | Value | Why |
|-----------|-------|-----|
| `network_dim` | 8 | Compact rank - enough for character identity without overfitting |
| `network_alpha` | 1 | Effective scale 0.125 - lets you prompt detail in/out |
| `learning_rate` | 0.0002 | Aggressive but stable with cosine decay; the phase 2 detail pass runs at 1/5 of this LR |
| `batch_size` | 4 | Balanced gradient signal vs VRAM (~17GB), sweet spot for default params |
| `max_steps` | 1000 total (bs=4) | Two phases: 40% at full LR (identity) + 60% at LR/5 (shading/detail), auto-scaled from batch_size (see below) |
| `optimizer` | AdamW8Bit | Memory-efficient, no convergence sacrifice |
| `scheduler` | cosine | Smooth decay from peak LR to near-zero |
| `mixed_precision` | bf16 | Required for Anima/Qwen3 |
| `timestep_sampling` | sigmoid | Focuses on mid-to-high noise levels |
| `caption_tag_dropout` | 0.1 | 10% random tag drops - better generalization |
| `keep_tokens` | 1 | Preserves trigger word from caption shuffle |
| `rebalance_buckets` | on | Reduces bucket skew via random-crop augmentation |

### Style Training

Same as character, with these differences:

| Parameter | Value | Why |
|-----------|-------|-----|
| `network_dim` | 16 | Higher rank for broader style capture |
| `learning_rate` | 0.0001 | Half of character - slower, more stable for style |
| `max_steps` | 1200 (bs=4) | Single phase (no LR split) - style trains in one run |

### Auto max_steps by Batch Size

The total step budget auto-adjusts with batch_size and training type so the total data seen (`steps x batch_size`) stays around 4000 samples across configurations.

**Character (two phases: 40% at full LR, 60% at LR/5):**

| Batch Size | Auto max_steps total | Phase split |
|------------|----------------------|-------------|
| 4 (default) | 1000 | 400 + 600 |
| 3 | 1350 | 540 + 810 |
| 2 | 2000 | 800 + 1200 |
| 1 | 4000 | 1600 + 2400 |

**Style (single phase):**

| Batch Size | Auto max_steps |
|------------|----------------|
| 4 (default) | 1200 |
| 3 | 1600 |
| 2 | 2000 |
| 1 | 3200 |

Override with `--max-steps` to set a fixed total (character splits it 40/60). `--lr` sets the phase 1 starting LR; the phase 2 detail pass always runs at 1/5 of it.

### Repeats Calculation

`num_repeats` is auto-calculated so the full step budget is covered in a single epoch:

    repeats = ceil(max_steps x batch_size / num_images)

The many-small-batches property comes from the step budget itself (max_steps batches of batch_size images), while a single epoch minimizes per-epoch reshuffle overhead. What matters for quality is pair coverage: every image should be batched with most of the other images at least once. At the default budgets this is complete - e.g. 12 images, bs=4, 1000 steps gives repeats=334 and each image meets all 11 others with probability ~1.0.

The pair-coverage model (`scripts/coverage_model.py`) computes the exact per-pair meet probability for any (repeats, budget) plan, and the minimum step budget for 95% partner coverage at 95% confidence. The plan and its statistics are reported by `--validate`, logged at training start, and saved in `training_config.json`. Override with `--repeats`.

### Output Overwrite Protection

If the output model file (`{name}.safetensors`) already exists at the target path, training will abort to prevent accidental overwrites. Remove the existing file or use `--name` / `--output` to choose a different path.

## Output Structure

```
datasets/emiru/
  img/
    image001.jpg
    image001.txt
    ...
  out/
    .work/
      dataset.toml              ← generated dataset config
      job_manifest.json         ← progress/status
      .tb_logs/                 ← TensorBoard events (chart metrics source)
      Emiru-Anima-step00000400.safetensors   ← phase 1 final (40% of total)
      Emiru-Anima-step00000500.safetensors   ← 50% checkpoint
      Emiru-Anima-step00000750.safetensors   ← 75% checkpoint
      Emiru-Anima-step00001000.safetensors   ← 100% checkpoint (same weights as final)
      Emiru-Anima.safetensors   ← final model (in work dir)
      training-data.zip         ← backup of training data
    .validation.json            ← validation marker
    Emiru-Anima.safetensors     ← copied final model
    Emiru-Anima_training_chart.png  ← loss + LR training chart
    training_config.json        ← reproducibility artifact (params + exact CLI command)
```

The `training_config.json` contains the exact CLI command (`cli_command` field), all effective parameters, and the training type. Copy-paste the CLI command to reproduce the exact run.

## Project Structure

```
scripts/
  train.py                  ← CLI entry point + training runner (lora-train)
  cli_args.py               ← argument parsing and param conversion
  constants.py              ← defaults, model paths, validation limits
  validation.py             ← dataset validation and marker management
  coverage_model.py       ← pair-coverage model (batch-composition statistics)
  bucket_rebalance.py       ← bucket skew detection and crop augmentation
  dataset_toml.py           ← kohya-ss dataset config generation
  zip_training_data.py      ← training data zip backups
  training_chart.py         ← TensorBoard metrics parsing, ASCII + PNG charts
  util.py                   ← shared atomic JSON writer
  swap_metadata.py          ← clean ss_tag_frequency metadata from .tags files
  evaluation.py             ← sd.cpp inference engine (sd-server lifecycle + HTTP)
  evaluate.py               ← standalone evaluation runner (lora-evaluate)
  infer_batch.py            ← batch inference on existing LoRAs (needs sd-cli)
  prompt_generator.py       ← generate test prompts from tags
  tag_extractor.py          ← extract tags from .txt captions
  setup_env.py              ← environment setup helper
  list_loras.py             ← print LoRA tags for prompt use
  dedupe_images.py          ← find near-duplicate images, keep highest quality (dry run default, --apply deletes)
sd-scripts/                 ← kohya-ss/sd-scripts (training engine)
models/                     ← downloaded base models
datasets/                   ← training datasets
tests/                      ← test suite
```

## Implementation Notes

- Training runs in-process by importing `anima_train_network.py` from `sd-scripts`
- A full kohya argument namespace is built from upstream defaults, then wrapper values override
- The image-only 2D Qwen-Image VAE is used by default (official weights are converted on load): numerically equivalent to the 3D VAE for single images, ~2x faster VAE encode and ~1/3 VAE peak VRAM. `--no-qwen-image-vae-2d` restores the 3D VAE
- `--validate` writes a `.validation.json` marker - training checks for this before starting
- Bucket rebalancing (on by default, disable with `--no-rebalance-buckets`) detects when one aspect-ratio bucket dominates and redistributes via random-crop augmentation into adjacent buckets
- Character training is two sequential in-process kohya runs: 40% of the budget at the starting LR (lock in identity), then 60% at 1/5 LR trained on top of phase 1's LoRA via `--network_weights` (slow shading/detail pass). Each phase has a fresh optimizer and cosine schedule. Style training stays a single run.
- Checkpoints saved at 50% and 75% of the total budget (final model always saved); character training also keeps the phase 1 boundary as a checkpoint (step 400 at bs=4)
- Auto max_steps (total across phases): character (bs4=1000, bs3=1350, bs2=2000, bs1=4000), style (bs4=1200, bs3=1600, bs2=2000, bs1=3200)
- Auto repeats: single epoch, `repeats = ceil(max_steps x batch_size / num_images)`; pair-coverage stats (per-pair meet probability, expected partners seen, min steps for 95% coverage) reported by `--validate`, at training start, and in `training_config.json`
- Auto-resume: completed phases are skipped (their model files exist in the work dir) and the in-flight phase restarts; incomplete runs are detected via `job_manifest.json`
- Progress is tracked via `job_manifest.json`
- `training_config.json` artifact written after successful training for reproducibility
- Output overwrite protection: aborts if `{name}.safetensors` already exists at the output path
- Per-step metrics (loss + LR) captured during training and rendered as an ASCII chart in the terminal after completion
- A PNG training chart (`{name}_training_chart.png`) is saved in the output folder alongside the model
- Auto `.tags` metadata swap: if `.tags` files (booru tags only, from Caption-Studio For Anima mode) are detected alongside images, the contaminated `ss_tag_frequency` metadata in all `.safetensors` files (checkpoints + final) is replaced with clean tag counts after training. Requires 80%+ coverage of images. No CLI flag needed.

## License

This project is licensed under the [MIT License](LICENSE).

The `sd-scripts/` submodule (kohya-ss/sd-scripts) is licensed under the [Apache License 2.0](sd-scripts/LICENSE.md). It is included as a git submodule and must be initialized with `git submodule update --init --recursive`.
