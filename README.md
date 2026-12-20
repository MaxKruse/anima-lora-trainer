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
| `lora-train` | Train LoRAs (character, style or concept) |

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

In the Studio app this step is automatic: on first start the setup
checklist offers **Download base models** (Settings → Base models), which
fetches all three files resumable and hash-verified into the app's models
folder. Placing them by hand works too - the app re-checks on demand.

For CLI use, download these base models into the `models/` directory - all
three live in one repo, [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima), under `split_files/`:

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

**Platform:** the Anima Studio 1.0 desktop app supports Windows 10/11 x64 only. Linux and macOS are not supported for the app in 1.0; the CLI scripts may run on other platforms, but the app is unsupported there.

### Run in the browser

```bash
# One-time: build the frontend (the backend serves it from app/web/dist)
cd app/web && bun install && bun run build && cd ../..

# Optional: build the sidecar binaries into app/bin/ (needs the private tools/ submodules).
# Without them the app still runs; dataset download and the enhance prep stage are disabled.
cargo build --release --manifest-path tools/rust34-downloader/Cargo.toml
cargo build --release --manifest-path tools/rust-image-resizer/Cargo.toml
copy tools\rust34-downloader\target\release\rust34-downloader.exe app\bin\
copy tools\rust-image-resizer\target\release\rust-image-resizer.exe app\bin\

# Start
uv run --with fastapi --with uvicorn -m app.backend.main
```

Then open <http://127.0.0.1:10200>.

### Desktop app (Tauri)

`app/desktop/build.ps1` builds the frontend and the desktop app, bundles the two sidecars when their optional `tools/` sources are available, and produces an NSIS installer in `app/desktop/src-tauri/target/release/bundle/nsis/`. The app launches the backend itself, opens the same UI in a WebView2 window, and adds a tray icon (show / quit).

**Building the setup exe from source.** Prerequisites: [bun](https://bun.sh), [Rust](https://rustup.rs) (cargo, needed only when the optional sidecar sources are present), [uv](https://docs.astral.sh/uv/), and the WebView2 runtime (ships with Edge on Windows 10/11). The two sidecars live in private `tools/` submodules; a clone without access to those repos still builds and runs, with dataset download and the enhance prep stage disabled (see the limitations below). Then, from the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1
```

To validate the build inputs without building anything (exits 0 or 1):

```powershell
pwsh -File app/desktop/build.ps1 -PreflightOnly
```

The script builds the frontend, the optional sidecars, and the desktop shell, then bundles `Anima Studio_<version>_x64-setup.exe`. It preflights the required sources first, so a missing source fails with a clear error instead of a broken installer; absent sidecar sources only print a warning and disable that feature in the build.

CI (`.github/workflows/ci.yml`), the tag-triggered release workflow, code signing, the release secrets, and the version bump flow (`scripts/version.py`) are documented in [docs/release.md](docs/release.md).

Before publishing a release, validate the installer on a clean Windows 10/11 x64 machine with the manual checklist in [docs/release-checklist.md](docs/release-checklist.md) (hash/signature, fresh install, first launch, model download, dataset prep, training, diagnostics, uninstall and in-place upgrade).

**Requirement: [uv](https://docs.astral.sh/uv/).** The installer is self-contained - it ships the whole app runtime - and sets up its own Python environment with uv. The first launch downloads the PyTorch/CUDA stack (~3-4 GB, one-time; the app shows live progress). If uv is missing, the app tells you how to install it instead of failing obscurely. Everything the app writes lives under `%LOCALAPPDATA%\Anima Studio` - the same folder as the install: datasets (root configurable in the app's Settings), logs, the Python environment, and the WebView2 cache. On first start a setup checklist walks you through the rest (GPU, disk, environment, base models) - the base models are *not* part of the installer, but the app downloads them for you (resumable, hash-verified); see [Model Setup](#model-setup). Training is gated on this readiness, so it never fails on missing models without the app saying so first.

Running from a repo checkout instead of the installer: the app uses the checkout's own `.venv` (via `uv run`) and finds it through the `ANIMA_ROOT` env var or the current working directory.

Settings > About checks the public GitHub releases and tells you when a newer version is available, with a button to open the release page. Updates install by running the new setup exe; there is no in-app auto-updater.

**Workflow in the UI**

1. **Download** tab - dataset name + query (usually the poster username), rate limit, max files → lands in `datasets/<name>/downloads/`
2. **Datasets** → open a dataset → **prep pipeline** panel - check the stages you want (media download: extract → cluster → materialize; image download: dedupe; then crop sweep, quality enhance) → **Run stages**; they auto-advance and stop on the first failure
3. **Validate** the dataset → **Train** tab - build the run list (A/B/C...: steps and lr per run), preview each run's one-phase plan live, and save setups as named presets
4. **Jobs** tab - live log tail, step/loss/LR sparklines, cancel

**Limitations**

- Single machine, one GPU at a time: the backend rejects a second training job while one runs.
- Jobs are tracked in the backend's memory: restarting it loses live tracking, but the backend re-surfaces runs that were left on disk as read-only failed entries.
- Downloads need network access to rule34; the rate limit and file cap are configurable (2400/min and 1000 files by default).
- The `tools/` submodules are **private** GitHub repos (`MaxKruse/rust34-downloader`, `MaxKruse/rust-image-resizer`) and optional components: a clone without access to them builds and runs with dataset download and the enhance prep stage disabled. A release build with the submodules checked out bundles both sidecars.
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
uv run python scripts/dedupe_images.py datasets/<name>/downloads/ --apply --trash  # move them to .trash/ instead (restorable; the app uses this)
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

For single-character LoRAs. One compact Automagic3 run with a higher launch LR for identity.

```bash
uv run python scripts/train.py --type character --dataset datasets/emiru/ --name Emiru-Anima
```

**Defaults:** dim=8, alpha=1, lr=0.0002, steps=800 at bs=4, one Automagic3 run.

### Style Training (`--type style`)

For art style LoRAs. Uses a lower launch LR and higher rank for broader style capture.

```bash
uv run python scripts/train.py --type style --dataset datasets/blobcg/ --name BlobCG-Style
```

**Defaults:** dim=16, alpha=1, lr=0.0001, steps=1400 at bs=4, one Automagic3 run.

### Concept Training (`--type concept`)

For concept LoRAs (a pose/composition concept, not a character or a style). One compact Automagic3 run; there is no strategy sweep.

```bash
uv run python scripts/train.py --type concept --dataset datasets/trap_doms_girl/
```

**Defaults:** dim=4, alpha=1, lr=0.0002, steps=500 at bs=4, one Automagic3 run.

### Automagic3

Automagic3 is the fixed optimizer for character, style, and concept training. It adjusts its own learning rate every step by "polarity voting": the LR rises while update directions stay consistent, falls when signs start alternating, and holds on noise. Each type trains in one kohya run; there is no phase split and no scheduler choice. `--lr` is the launch point, and the adapted LR is logged every step. The Jobs page shows a live LR sparkline next to the loss curve.

### Run plans (A/B/C... comparisons)

`--run-plan` trains independent single-run configurations sequentially. Each entry can override `max_steps` and `learning_rate`; all entries use Automagic3 and one run each:

```bash
uv run python scripts/train.py --type character --dataset datasets/emiru/ \
  --run-plan '{"runs": [
    {"label": "A", "max_steps": 400, "learning_rate": 0.0002},
    {"label": "B", "max_steps": 600, "learning_rate": 0.0001}
  ]}'
```

Labels default to A, B, C.... Multiple runs produce flat `out/<Name>-<Label>.safetensors` files, and re-running skips outputs that already exist. Phase lists, optimizer/scheduler/strategy fields, and chained phases are not accepted. In Studio, the Train page edits these independent runs and previews each one-phase plan.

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
| `--network-dim` | 8 (char) / 16 (style) / 4 (concept) | LoRA rank (dimension) |
| `--alpha`, `-a` | 1 | LoRA alpha (effective scale = alpha/dim) |
| `--learning-rate`, `--lr` | 0.0002 (char/concept) / 0.0001 (style) | Automagic3 launch learning rate |
| `--batch-size`, `--bs` | 4 | Training batch size |
| `--max-steps`, `--ss` | auto | Steps for the single run (bs=4 defaults: character 800, style 1400, concept 500) |
| `--run-plan` | - | JSON independent A/B/C... runs with per-run `max_steps`/`learning_rate`; conflicts with `--lr`/`--max-steps` |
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
| `network_dim` | 8 | Compact rank for character identity |
| `network_alpha` | 1 | Effective scale 0.125 |
| `learning_rate` | 0.0002 | Automagic3 launch LR |
| `batch_size` | 4 | Balanced gradient signal vs VRAM |
| `max_steps` | 800 at bs=4 | One Automagic3 run |
| `optimizer` | Automagic3 | Fixed self-adapting LR optimizer |
| `scheduler` | constant | Inert; Automagic3 owns the LR |
| `mixed_precision` | bf16 | Required for Anima/Qwen3 |
| `timestep_sampling` | sigmoid | Focuses on mid-to-high noise levels |
| `caption_tag_dropout` | 0.1 | Better generalization |
| `keep_tokens` | 1 | Preserves trigger word from caption shuffle |
| `rebalance_buckets` | on | Reduces bucket skew via random-crop augmentation |

### Style Training

| Parameter | Value | Why |
|-----------|-------|-----|
| `network_dim` | 16 | Higher rank for broader style capture |
| `learning_rate` | 0.0001 | Lower launch LR than character/concept |
| `max_steps` | 1400 at bs=4 | One Automagic3 run |

### Concept Training

| Parameter | Value | Why |
|-----------|-------|-----|
| `network_dim` | 4 | Compact rank for a pose/composition concept |
| `learning_rate` | 0.0002 | Higher launch LR than style |
| `max_steps` | 500 at bs=4 | Short single Automagic3 run |

### Auto max_steps by Batch Size

The bs=4 defaults are scaled with the established batch-size factors. Unknown batch sizes fall back to the bs=4 value.

| Batch Size | Character | Style | Concept |
|------------|-----------|-------|---------|
| 4 (default) | 800 | 1400 | 500 |
| 3 | 1080 | 1890 | 675 |
| 2 | 1600 | 2800 | 1000 |
| 1 | 3200 | 5600 | 2000 |

Override with `--max-steps` for a fixed single-run budget. `--lr` sets the Automagic3 launch LR.

### Repeats Calculation

`num_repeats` is auto-calculated so the full step budget is covered in a single epoch:

    repeats = ceil(max_steps x batch_size / num_images)

The many-small-batches property comes from the step budget itself (max_steps batches of batch_size images), while a single epoch minimizes per-epoch reshuffle overhead. What matters for quality is pair coverage: every image should be batched with most of the other images at least once. For example, 12 images at bs=4 and 800 steps gives repeats=267; the exact coverage statistics are reported by the coverage model.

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
      Emiru-Anima-step00000400.safetensors   ← 50% checkpoint
      Emiru-Anima-step00000600.safetensors   ← 75% checkpoint
      Emiru-Anima-step00000800.safetensors   ← 100% checkpoint (same weights as final)
      Emiru-Anima.safetensors   ← final model (in work dir)
      training-data.zip         ← backup of training data
    .validation.json            ← validation marker
    Emiru-Anima.safetensors     ← copied final model
    Emiru-Anima_training_chart.png  ← loss + LR training chart
    training_config.json        ← reproducibility artifact (params + exact CLI command)
```

Independent run-plan entries use flat output names such as `Emiru-Anima-A.safetensors` and `Emiru-Anima-B.safetensors`, each with its own work dir and training config. The `training_config.json` contains the exact CLI command (`cli_command` field), all effective parameters, and the training type. Copy-paste the CLI command to reproduce the exact run.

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
  dedupe_images.py          ← find near-duplicate images, keep highest quality (dry run default, --apply deletes, --apply --trash moves to .trash/)
  trash.py                  ← trash-backed delete batches (.trash/ + manifest, restore_batch)
app/                        ← Anima Studio GUI (backend + web frontend + Tauri desktop shell)
  backend/                  ← FastAPI job/data server (uv run -m app.backend.main, port 10200)
  web/                      ← React + Vite + Tailwind frontend served by the backend
  desktop/                  ← Tauri v2 shell (build.ps1: frontend + sidecars + NSIS installer)
  bin/                      ← optional sidecar binaries (rust34-downloader, rust-image-resizer; built when tools/ sources are present)
tools/
  rust34-downloader/        ← rule34 dataset downloader (Rust binary; optional private submodule)
  rust-image-resizer/       ← quality enhancer: resize oversize images to AVIF/JPEG (Rust binary; optional private submodule)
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
- Every training type is one in-process Automagic3 kohya run; there are no chained phases or concept strategy sweeps
- Checkpoints are saved at 50% and 75% of the single-run budget, plus the final model
- Auto max_steps at bs=4: character=800, style=1400, concept=500; other batch sizes use the documented scaling factors
- Auto repeats: single epoch, `repeats = ceil(max_steps x batch_size / num_images)`; pair-coverage stats (per-pair meet probability, expected partners seen, min steps for 95% coverage) reported by `--validate`, at training start, and in `training_config.json`
- Auto-resume: a completed final model is skipped; an incomplete run restarts from scratch and is detected via `job_manifest.json`
- Progress is tracked via `job_manifest.json`
- `training_config.json` artifact written after successful training for reproducibility
- Output overwrite protection: aborts if `{name}.safetensors` already exists at the output path
- Per-step metrics (loss + LR) captured during training and rendered as an ASCII chart in the terminal after completion
- A PNG training chart (`{name}_training_chart.png`) is saved in the output folder alongside the model
- Auto `.tags` metadata swap: if `.tags` files (booru tags only, from Caption-Studio For Anima mode) are detected alongside images, the contaminated `ss_tag_frequency` metadata in all `.safetensors` files (checkpoints + final) is replaced with clean tag counts after training. Requires 80%+ coverage of images. No CLI flag needed.

## License

This project is licensed under the [MIT License](LICENSE).

The `sd-scripts/` submodule (kohya-ss/sd-scripts) is licensed under the [Apache License 2.0](sd-scripts/LICENSE.md). It is included as a git submodule and must be initialized with `git submodule update --init --recursive`.

The Anima Studio desktop app bundles these license texts in the installer and shows them in the Settings > About panel: the app and scripts under MIT, `sd-scripts` under Apache 2.0, and the optional sidecar binaries (`rust34-downloader`, `rust-image-resizer`) under MIT - see [licenses/](licenses/README.md). The sidecars are first-party works of the project owner and are only included in builds that have their private `tools/` sources.
