# LoRA Trainer

Train Anima character, style and concept LoRA models via a lightweight CLI wrapper around [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts).

**Scripts only?** [README_SCRIPTS.md](README_SCRIPTS.md) is the minimal clone-to-trained-LoRA quickstart (CLI workflow, no GUI).

## Prerequisites

- **Python 3.10+** with [uv](https://docs.astral.sh/uv/)
- **NVIDIA GPU** (RTX 30-series or newer, CUDA-enabled)
- **Base model files** (see [Model Setup](#model-setup) below)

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

After `uv sync`, the following command is registered and available from the venv:

| Command | Description |
|---------|-------------|
| `lora-train` | Train LoRAs (character or style) |

Use it with `uv run` (no activation needed):
```bash
uv run lora-train --type character --dataset datasets/my-char/ --validate
uv run lora-train --type character --dataset datasets/my-char/ --name MyChar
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

Download these base models into the `models/` directory - all three live in one repo, [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima), under `split_files/`:

| Model | Directory | File | Repo path |
|-------|-----------|------|-----------|
| Diffusion | `models/diffusion_model/` | `anima-base-v1.0.safetensors` | `split_files/diffusion_models/` |
| Text Encoder | `models/text_encoder/` | `qwen_3_06b_base.safetensors` | `split_files/text_encoders/` |
| VAE | `models/vae/` | `qwen_image_vae.safetensors` | `split_files/vae/` |

The `sd-scripts` submodule (kohya-ss training engine) is included automatically via `--recursive` clone.

## Quick Start

```bash
# 1. Set up your dataset folder
mkdir -p datasets/emiru/img
mkdir -p datasets/emiru/out
# Place images + .txt captions in datasets/emiru/img/

# 2. Validate your dataset (mandatory)
uv run python scripts/train.py --type character --dataset datasets/emiru/ --validate

# 3. Train a character LoRA (uses proven defaults;
#    the name is derived from the folder: Emiru-Anima)
uv run python scripts/train.py --type character --dataset datasets/emiru/

# 4. Train a style LoRA (lower LR, more steps, higher dim;
#    name derived: Blobcg-Style-Anima)
uv run python scripts/train.py --type style --dataset datasets/blobcg/
```

**Validation is mandatory.** Training will refuse to start until you've run `--validate` on the dataset.

## Anima Studio (GUI App)

A standalone GUI for the full workflow: download datasets from rule34, run the prep pipeline, train LoRAs, and watch every job live (logs, step/loss progress, cancel). The UI is a React app served by a small Python backend; it can also be wrapped in a desktop window with a tray icon.

### Run in the browser

```bash
# One-time: build the frontend (the backend serves it from app/web/dist)
cd app/web && bun install && bun run build && cd ../..

# One-time: build the sidecar binaries into app/bin/
cargo build --release --manifest-path tools/rust34-downloader/Cargo.toml
cargo build --release --manifest-path tools/rust-image-resizer/Cargo.toml
copy tools\rust34-downloader\target\release\rust34-downloader.exe app\bin\
copy tools\rust-image-resizer\target\release\rust-image-resizer.exe app\bin\

# Start
uv run --with fastapi --with uvicorn -m app.backend.main
```

Then open <http://127.0.0.1:10200>.

### Desktop app (Tauri)

`app/desktop/build.ps1` builds the frontend, the two sidecars, and the desktop app, and produces an NSIS installer in `app/desktop/src-tauri/target/release/bundle/nsis/`. The app launches the backend itself, opens the same UI in a WebView2 window, and adds a tray icon (show / quit).

**Building the setup exe from source.** Prerequisites: [Rust](https://rustup.rs) (cargo), [bun](https://bun.sh), [uv](https://docs.astral.sh/uv/), and the WebView2 runtime (ships with Edge on Windows 10/11). The two sidecars build from the private `tools/` submodules - clone the repo with access to those repos (see the limitations below). Then, from the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1
```

The script builds the frontend, both sidecars, and the desktop shell, then bundles `Anima Studio_<version>_x64-setup.exe`. It preflights every bundled resource first, so a missing source fails with a clear error instead of a broken installer.

**Requirement: [uv](https://docs.astral.sh/uv/).** The installer is self-contained - it ships the whole app runtime - and sets up its own Python environment with uv. The first launch downloads the PyTorch/CUDA stack (~3-4 GB, one-time; the app shows live progress). If uv is missing, the app tells you how to install it instead of failing obscurely. Everything the app writes lives under `%LOCALAPPDATA%\Anima Studio` - the same folder as the install: datasets (root configurable via `config.json` there), logs, the Python environment, and the WebView2 cache. The base models are *not* part of the installer: download them as described in [Model Setup](#model-setup); when they are missing, training fails immediately and names the exact files and paths it needs.

Running from a repo checkout instead of the installer: the app uses the checkout's own `.venv` (via `uv run`) and finds it through the `ANIMA_ROOT` env var or the current working directory.

**Workflow in the UI**

1. **Download** tab - dataset name + query (usually the poster username), rate limit, max files → lands in `datasets/<name>/downloads/`
2. **Datasets** → open a dataset → **prep pipeline** panel - check the stages you want (media download: extract → cluster → materialize; image download: dedupe; then crop sweep, quality enhance) → **Run stages**; they auto-advance and stop on the first failure
3. **Validate** the dataset → **Train** tab - build the run list (A/B/C...: optimizer, scheduler, steps, lr per run), preview each run's plan live, and save setups as named presets
4. **Jobs** tab - live log tail, step/loss/LR sparklines, cancel

**Limitations**

- Single machine, one GPU at a time: the backend rejects a second training job while one runs.
- Jobs are tracked in the backend's memory: restarting it loses live tracking, but the backend re-surfaces runs that were left on disk as read-only failed entries.
- Downloads need network access to rule34; the rate limit and file cap are configurable (2400/min and 1000 files by default).
- The `tools/` submodules are **private** GitHub repos (`MaxKruse/rust34-downloader`, `MaxKruse/rust-image-resizer`) - cloning them needs an SSH key or token with access to your account.
- Desktop mode: quitting from the tray kills the backend tree, including any in-flight job. Closing the window while a job is starting or running is refused (the window minimizes instead), so jobs survive accidental closes.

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

**Defaults:** dim=8, alpha=1, lr=0.0002, steps=1000 total (bs=4), two phases: 750 @ lr (cosine), then 250 @ constant lr/5

### Style Training (`--type style`)

For art style LoRAs. Uses lower learning rate, more steps, and higher dimension for broader style capture.

```bash
uv run python scripts/train.py --type style --dataset datasets/blobcg/ --name BlobCG-Style
```

**Defaults:** dim=16, alpha=1, lr=0.0001, steps=1200 total (bs=4), two phases: 600 @ cosine annealing floored at lr/10, then 600 @ constant lr/10

### Concept Training (`--type concept`)

For concept LoRAs (a pose/composition concept like "girl riding a boy", not a character or a style). A single-phase run per training strategy; by default a run **sweeps all three strategies**, training one LoRA per strategy so you can compare what works:

| # | Strategy | Budget (bs=4) | LR schedule |
|---|----------|---------------|-------------|
| 1 | `constant` | 400 steps | constant at 0.0001 |
| 2 | `cosine-floor` | 600 steps | cosine from 0.0001, floored at 0.00005 (half the start LR) |
| 3 | `cosine-restarts` | 800 steps | cosine with 4 restarts |

Step budgets scale with batch size using the character budget factors (exposure held constant). All strategies start at the same LR (0.0001); `--lr` shifts the start (the cosine floor stays at half of it).

```bash
# Sweep all three strategies (default for concept)
uv run python scripts/train.py --type concept --dataset datasets/trap_doms_girl/

# Train a single strategy (plain output like character/style)
uv run python scripts/train.py --type concept --dataset datasets/trap_doms_girl/ --strategy cosine-floor
```

**Defaults:** dim=16, alpha=1, lr=0.0001, per-strategy step budget (see table). Sweep output lands in numbered run dirs, one LoRA each: `out/sweep-1/<Name>-Concept-Sweep1.safetensors`, `out/sweep-2/...-Sweep2`, `out/sweep-3/...-Sweep3` (strategy identity is recorded in each `training_config.json`). `--scheduler` is not supported for concept (each strategy owns its schedule); `--max-steps` only applies to a single `--strategy` run. Re-running a sweep skips strategies whose model already exists.

### Automagic3 (`--optimizer Automagic3`)

A self-adapting optimizer (vendored from [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit), MIT), the **default for character and style runs**. It adjusts its own learning rate every step by "polarity voting": the LR rises while update directions stay consistent, falls when signs start alternating (the overshoot signature), and holds on noise. Character/style runs keep the type's **two-phase plan** (75/25, 50/50): the split and the phase-2 init-from-previous stay, and the optimizer adapts the LR within each phase while kohya's LR scheduler is disabled for it. Not available for concept runs (their strategies own the schedule).

```bash
uv run python scripts/train.py --type character --dataset datasets/emiru/ --optimizer Automagic3
```

`--lr` is the launch point (the controller adapts away from it), and the adapted LR is logged every step. In the Studio app the Jobs page shows a live LR sparkline next to the loss curve - that curve is the thing to watch.

### Run plans (A/B/C... comparisons)

`--run-plan` trains a list of per-run configurations sequentially in one job - one LoRA per run, so you can compare optimizers, schedulers and step budgets on the same dataset. Each run is an explicit **phase list**: an A/B comparison run is a one-element list (single-phase, one kohya run per entry), and a custom run can chain several phases:

```bash
uv run python scripts/train.py --type character --dataset datasets/emiru/ \
  --run-plan '{"runs": [
    {"label": "A", "optimizer": "Automagic3",
     "phases": [{"steps": 400, "learning_rate": 0.0002, "scheduler": "cosine"}]},
    {"label": "B", "optimizer": "AdamW8Bit",
     "phases": [{"steps": 400, "learning_rate": 0.0002, "scheduler": "cosine"}]}
  ]}'
```

Character/style runs must give `phases` (each phase: `steps`, `learning_rate`, `scheduler`, plus optional `min_lr_ratio` / `num_cycles`); concept runs instead give a `strategy` and may omit `phases` to take the strategy's built-in schedule. `optimizer` and `label` are optional; labels default to A, B, C.... With more than one run the outputs land flat in `out/<Name>-<Label>.safetensors`, and re-running the plan skips runs whose LoRA already exists. A single run stays flat, like any single run. The CLI concept sweep (`--type concept` without flags) is unchanged - a plan generalizes it to any parameter comparison.

In the Studio app the Train page is this editor: add/remove runs, set optimizer / scheduler / max steps / lr per run (concept: strategy), see each run's phase plan previewed live, and save the whole setup as a named preset.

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
| `--type`, `-t` | `character`, `style` or `concept` |

### Mode

| Flag | Description |
|------|-------------|
| `--validate` | Validate dataset and exit |

### Output

| Flag | Description |
|------|-------------|
| `--name`, `-n` | LoRA output name (default: derived from the dataset folder name, CamelCased: `emiru` → `Emiru-Anima`, `blob_cg` → `BlobCg-Style-Anima`) |
| `--output`, `-o` | Output directory (default: `<dataset>/out/`) |

### Training Parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--network-dim` | 8 (char) / 16 (style, concept) | LoRA rank (dimension) |
| `--alpha`, `-a` | 1 | LoRA alpha (effective scale = alpha/dim) |
| `--learning-rate`, `--lr` | 0.0002 (char) / 0.0001 (style, concept) | Learning rate |
| `--batch-size`, `--bs` | 4 | Training batch size |
| `--max-steps`, `--ss` | auto | Total training steps (auto from batch_size and type; split into two phases: character 75/25, style 50/50; concept: per-strategy budget) |
| `--strategy` | all (concept sweep) | Concept strategy: `constant`, `cosine-floor` or `cosine-restarts` (concept only; default sweeps all three, see Concept Training) |
| `--run-plan` | - | JSON A/B/C... run plan (see Run plans); conflicts with `--strategy`/`--scheduler`/`--optimizer`/`--lr`/`--max-steps` |
| `--optimizer` | Automagic3 (char/style), AdamW8Bit (concept) | Optimizer type; both keep the two-phase plan for character/style - `Automagic3` (default) adapts the LR within each phase, `AdamW8Bit` uses the phase schedulers |
| `--scheduler`, `-s` | cosine | LR scheduler for AdamW8Bit runs (Automagic3 owns its own LR); with AdamW8Bit, style uses `cosine_with_min_lr` floored at 10% for phase 1 and `constant` for phase 2 |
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

## Default Parameters

### Character Training

| Parameter | Value | Why |
|-----------|-------|-----|
| `network_dim` | 8 | Compact rank - enough for character identity without overfitting |
| `network_alpha` | 1 | Effective scale 0.125 - lets you prompt detail in/out |
| `learning_rate` | 0.0002 | Aggressive but stable with cosine decay; the phase 2 detail pass runs constant at 1/5 of this LR |
| `batch_size` | 4 | Balanced gradient signal vs VRAM (~17GB), sweet spot for default params |
| `max_steps` | 1000 total (bs=4) | Auto-scaled from batch_size, split into two phases for either optimizer: 75% at full LR (identity) + 25% at LR/5 (shading/detail) |
| `optimizer` | Automagic3 | Self-adapting LR: rises while update directions stay consistent, falls when they alternate; adapts the LR within each phase (the two-phase split stays) |
| `scheduler` | per-phase | AdamW8Bit: phase 1 cosine decay from peak LR, phase 2 constant at LR/5; Automagic3 adapts its own LR and disables the scheduler |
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
| `learning_rate` | 0.0001 | Half of character - slower, more stable for style; phase 2 runs at 1/10 of this LR |
| `max_steps` | 1200 total (bs=4) | Two phases: 50% cosine annealing from LR down to a floor of LR/10, then 50% at a constant LR/10 |

### Auto max_steps by Batch Size

The total step budget auto-adjusts with batch_size and training type so the total data seen (`steps x batch_size`) stays around 4000 samples across configurations.

**Character (two phases: 75% cosine at full LR, 25% constant at LR/5):**

| Batch Size | Auto max_steps total | Phase split |
|------------|----------------------|-------------|
| 4 (default) | 1000 | 750 + 250 |
| 3 | 1350 | 1012 + 338 |
| 2 | 2000 | 1500 + 500 |
| 1 | 4000 | 3000 + 1000 |

**Style (two phases: 50% cosine floored at LR/10, 50% constant at LR/10):**

| Batch Size | Auto max_steps total | Phase split |
|------------|----------------------|-------------|
| 4 (default) | 1200 | 600 + 600 |
| 3 | 1600 | 800 + 800 |
| 2 | 2000 | 1000 + 1000 |
| 1 | 3200 | 1600 + 1600 |

Override with `--max-steps` to set a fixed total (character splits it 75/25, style 50/50). `--lr` sets the phase 1 starting LR; the phase 2 pass always runs at 1/5 of it (character) or 1/10 of it (style).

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
      Emiru-Anima-step00000500.safetensors   ← 50% checkpoint
      Emiru-Anima-step00000750.safetensors   ← 75% checkpoint = phase 1 final
      Emiru-Anima-step00001000.safetensors   ← 100% checkpoint (same weights as final)
      Emiru-Anima.safetensors   ← final model (in work dir)
      training-data.zip         ← backup of training data
    .validation.json            ← validation marker
    Emiru-Anima.safetensors     ← copied final model
    Emiru-Anima_training_chart.png  ← loss + LR training chart
    training_config.json        ← reproducibility artifact (params + exact CLI command)
```

A concept sweep (default for `--type concept`) nests one run dir per strategy instead, with the same contents inside each:

```
datasets/trap_doms_girl/out/
  sweep-1/
    .work/                              ← per-strategy work dir (same layout as above)
    TrapDomsGirl-Concept-Sweep1.safetensors
    TrapDomsGirl-Concept-Sweep1_training_chart.png
    training_config.json                ← records which strategy ran
  sweep-2/  ... -Sweep2 ...
  sweep-3/  ... -Sweep3 ...
```

The `training_config.json` contains the exact CLI command (`cli_command` field), all effective parameters, and the training type (plus the strategy for concept runs). Copy-paste the CLI command to reproduce the exact run.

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
  tag_extractor.py          ← extract tags from .txt captions
  setup_env.py              ← environment setup helper
  list_loras.py             ← print LoRA tags for prompt use
  dedupe_images.py          ← find near-duplicate images, keep highest quality (dry run default, --apply deletes)
app/                        ← Anima Studio GUI (backend + web frontend + Tauri desktop shell)
  backend/                  ← FastAPI job/data server (uv run -m app.backend.main, port 10200)
  web/                      ← React + Vite + Tailwind frontend served by the backend
  desktop/                  ← Tauri v2 shell (build.ps1: frontend + sidecars + NSIS installer)
  bin/                      ← sidecar binaries (rust34-downloader, rust-image-resizer)
tools/
  rust34-downloader/        ← rule34 dataset downloader (Rust binary; local submodule)
  rust-image-resizer/       ← quality enhancer: resize oversize images to AVIF/JPEG (Rust binary; local submodule)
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
- Both training types are two sequential in-process kohya runs: character trains 75% of the budget at the starting LR with cosine (lock in identity), then 25% at a constant 1/5 LR on top of phase 1's LoRA via `--network_weights` (slow shading/detail pass); style trains 50% with cosine annealing floored at 1/10 of the LR, then 50% at a constant 1/10 LR. Each phase has a fresh optimizer and a fresh schedule over its own steps.
- Checkpoints saved at 50% and 75% of the total budget (final model always saved); the 75/25 and 50/50 phase splits put the phase 1 boundary on a checkpoint position (step 750 for character, step 600 for style at bs=4), so the boundary model is the checkpoint itself
- Auto max_steps (total across phases): character (bs4=1000, bs3=1350, bs2=2000, bs1=4000), style (bs4=1200, bs3=1600, bs2=2000, bs1=3200); concept: per-strategy budgets (bs4: constant=400, cosine-floor=600, cosine-restarts=800), scaled with the character factors
- Concept training is single-phase per strategy (the strategy owns the LR schedule: `constant`, `cosine_with_min_lr` at 0.5x floor, or `cosine_with_restarts` with 4 restarts); a default `--type concept` run sweeps all three strategies into `out/sweep-N/<Name>-SweepN`, each with its own work dir, chart and `training_config.json`; re-running the sweep skips strategies whose model already exists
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
