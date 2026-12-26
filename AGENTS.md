# LoRA Matrix Trainer — Agent Instructions

## Project Overview

Python CLI and Windows desktop app (Anima Studio) for training Anima character, style and concept LoRA models. Runs kohya-ss training **in-process** (imports `AnimaNetworkTrainer` directly, no subprocess or `accelerate launch`).

## Architecture

- **Entry point**: `scripts/train.py` - unified CLI for character, style and concept training
- **Training engine**: `sd-scripts/anima_train_network.py` (kohya-ss, imported in-process). The `sd-scripts/` submodule is the **MaxKruse/sd-scripts fork** (its `main`, rebased onto kohya-ss v0.12.3+): it vendors `library/automagic3.py` and `library/automagic5.py` (the Automagic3/Automagic5 optimizers from ostris/ai-toolkit, MIT; am5 experimental upstream) and registers both in `library/optimizer.py` (`get_optimizer` branches + `is_self_adaptive_optimizer` dummy-scheduler guard in `get_scheduler_fix`). Upstream new kohya commits by rebasing the fork's delta commits onto them - keep the fork's `main` linear (upstream base + the fork commits stacked on top)
- **Core modules**:
  - `scripts/cli_args.py` — argument parser, param parsing
  - `scripts/constants.py` — character/style/concept defaults, model paths, validation limits, learning-rate caps (`LEARNING_RATE_MIN`/`LEARNING_RATE_MAX`) and auto step bounds (`AUTO_STEPS_MIN`/`AUTO_STEPS_MAX`)
  - `scripts/validation.py` - dataset validation (folder structure, image counts, captions, bucket-size limits; converts non-JPG images to JPG in place) + single-run training math: auto step budgets (`calculate_max_steps`, `calculate_concept_steps`; `scale_steps` clamps to the auto step bounds), plan construction (`build_training_phases`), checkpoint placement (`relative_keep_points`)
  - `scripts/validation_marker.py` - single validation-marker staleness source (valid / missing / moved / changed / invalid / unreadable), shared by the backend scanner and `validation.check_validation`; stdlib only
  - `scripts/dataset_fingerprint.py` - validation fingerprint (`relative path, size, mtime_ns` entries, sha256) shared by validation, the marker check and the backend scanner; one `img/` walk also reports the newest mtime
  - `scripts/coverage_model.py` - pair-coverage model: exact per-pair meet probability for batch composition, min step budget for a coverage target. `plan_for_repeats(num_images, batch_size, repeats, max_steps)` is the single math path from a (repeats, budget) plan to coverage stats; `plan_coverage` derives the auto repeats and delegates
  - `scripts/stage_plan.py` - stage-plan parsing, resolution (deltas, cumulative steps, inherited/explicit LRs, per-stage optimizer/scheduler settings), stage output names and stage phases
  - `scripts/stage_training.py` - in-process trainer hook: `StageController` saves finished stage LoRAs and swaps the optimizer/scheduler at stage boundaries; `CheckpointController` saves step snapshots at the exact kept steps
  - `scripts/dataset_toml.py` — generates `dataset.toml` configs for kohya-ss
  - `scripts/bucket_guard.py` - mirrors kohya's `BucketManager.select_bucket` for `bucket_no_upscale=True` so validation can reject images whose extreme aspect ratio produces a zero bucket or a side above Anima's 4096 px positional-embedding limit (`BUCKET_*`/`MAX_BUCKET_SIDE` in `scripts/constants.py`)
  - `scripts/bucket_rebalance.py` - detects dominant aspect-ratio buckets and redistributes via cropping (crop targets are capped at the same bucket-side limit)
  - `scripts/zip_training_data.py` — archives training images into a backup zip
  - `scripts/training_chart.py` — per-step metrics collector, ASCII terminal chart, PNG chart generation
  - `scripts/util.py` — shared atomic `write_json` (tmp file + rename)
  - `scripts/trash.py` - trash-backed delete batches: `.trash/` folders with a manifest + `restore_batch` (never overwrites). The delete mechanism for the dedupe `--trash` safe mode, app dataset deletion and crop-sweep restore (ADR 0004)
  - `scripts/cancel.py` - cooperative cancel check for prep and model-download children (`ANIMA_STUDIO_JOB_ID` + `<ANIMA_DATA_DIR or repo>/jobs/<job-id>.cancel`; manual CLI runs never cancel)
  - `scripts/frame_quality.py` - luminance drop rules (`luma_stats`, `drop_reason`) shared by the unique-frames stages
  - `scripts/version.py` - stdlib-only desktop version tooling: `check` / `bump` / `notes` for `Cargo.toml`, `Cargo.lock` and `tauri.conf.json`; CI and the release workflow use it
- **Utility scripts**: `dedupe_images.py`, `list_loras.py`, `tag_extractor.py`, `setup_env.py`, `unique_frames.py`, `crop_sweep.py`, `swap_metadata.py`

## Contracts and Documentation

- [docs/contracts.md](docs/contracts.md) - frozen 1.0 contracts: app data layout, `config.json` and `presets.json` (`schema_version: 1`), persisted job records (`schema_version: 1`), `training_config.json` and `job_manifest.json` (`schema_version: 1`), CLI flags, backend API/SSE, trash batches. `tests/test_contracts_docs.py` pins the version constants, documentation presence and relative links.
- [docs/known-limitations.md](docs/known-limitations.md) - user-facing 1.0 limits (Windows 10/11 x64 only, NVIDIA GPU, manual updates, no checkpoint resume) and the explicit out-of-scope list.
- [docs/release.md](docs/release.md) and [docs/release-checklist.md](docs/release-checklist.md) - release workflow, secrets, local builds and the manual clean-VM/upgrade checklist.
- `app/docs/*.md` - backend, frontend, desktop, prep and sidecars detail; `docs/adr/*.md` - accepted decisions (config ownership, model download/storage, trash, release scope).

## Dataset Structure

Each dataset is a single folder containing `img/` and `out/` subdirectories:

```
datasets/<name>/
  img/           ← training images + .txt captions
  out/           ← training output (models, charts, configs)
```

`--dataset` points to the parent folder (e.g., `datasets/emiru/`). In the installed desktop app the dataset root is `%LOCALAPPDATA%\Anima Studio\datasets` by default (configurable - see Studio App).

## Dataset Deduplication

Download batches contain the same picture at multiple resolutions plus re-uploads with added captions or edits. Before training, dedupe the download folder:

    uv run python scripts/dedupe_images.py datasets/<name>/downloads/          # dry run
    uv run python scripts/dedupe_images.py datasets/<name>/downloads/ --apply  # delete lower-quality copies
    uv run python scripts/dedupe_images.py datasets/<name>/downloads/ --apply --trash  # move to .trash/ instead (the app uses this; ADR 0004)

Keeps the highest-quality file per group (pixels, then file size, then name). Detection: dHash pre-filter + normalized pixel MAD with per-block limits + unmatched-edge verification (added text/overlays keep a file distinct).

## Unique-Frame Dataset Prep

For preparing a dataset from a media download (videos/gifs/stills, no captions) - e.g. a style LoRA source - `scripts/unique_frames.py` runs a three-stage pipeline that yields visually unique full-res JPEGs ready for manual captioning and cropping:

    uv run python scripts/unique_frames.py extract     --src <download dir> --scratch <dataset>/.scratch
    uv run python scripts/unique_frames.py cluster     --scratch <dataset>/.scratch --target 500
    uv run python scripts/unique_frames.py materialize --scratch <dataset>/.scratch --out <dataset>/img

- **extract**: 1fps thumbnails (384px short side) from every video/gif + the stills; sources with a long edge below 768px are scrapped. The `--src` scan is recursive (query-mode downloads land in `<src>/<query>/<date-query-n>/`, file-mode ones flat), and candidate ids are folder-qualified so two subfolders can hold the same file name. Writes `.scratch/frames/` + `index.csv` (source paths stored relative to the dataset root, so `.scratch/` survives dataset moves; a stale pre-move index with absolute paths fails with a re-run-extract hint). Frame k of a clip is at t=k-1 seconds; clips under 1s get no 1fps slot (fps yields round(duration) frames) and contribute their frame 0 instead.
- **cluster**: 256-bit dHash union-find over a hamming-threshold sweep (default 8..48), drops dark/flat/dim frames (luminance mean, p90-p10 contrast and percentile rules - `--dark-mean`, `--min-contrast`, `--dim-p50`, `--dim-contrast`), picks the threshold whose survivor count is closest to `--target`. Writes `survivors.csv`.
- **materialize**: full-res re-extract of the survivors as `0001.jpg`... in `img/` (sorted by source post, then time) via the same fps=1 timeline the thumbnails were hashed from (`-ss` input seeking lands on black frames on some VFR social-media mp4s), plus a labeled `contact_sheet.png` and `manifest.csv` in the scratch dir mapping numbers to source files.
- **crop sweep** (`scripts/crop_sweep.py`): `uv run python scripts/crop_sweep.py datasets/<name>/img` replaces each image in place with a random-window crop resized to a cell of the 3x3 grid {768, 1024, 1280}² (all 64-aligned, 1024x1024 the median cell) so the set spans portrait/square/landscape buckets. Cells are dealt round-robin over a seeded shuffle (full sweep, equal shares); sources too small for a cell fall back within their orientation (largest no-upscale cell first, up to 10% per-axis upscale). Originals move to `.scratch/fullres/`, sources that fit no cell (short edge under ~700px) to `.scratch/dropped/`; `crops.csv` + the contact sheet are (re)written. Refuses to run if `fullres/` already holds a previous run's originals.

## Training Types

### Character (`--type character`)

For single-character LoRAs. One compact self-adapting-optimizer run (Automagic3 by default).

| Parameter | Value |
|-----------|-------|
| network_dim | 8 |
| network_alpha | 1 |
| learning_rate | 0.0002 (launch LR) |
| batch_size | 4 |
| max_steps | 1000 at bs=4 (auto-scaled for other batch sizes) |
| optimizer | Automagic3 (default for character, style, and concept; `--optimizer automagic5` opts into the experimental Automagic5, a finishing-pass optimizer) |
| scheduler | constant (inert; the self-adapting optimizer owns the LR) |
| mixed_precision | bf16 |
| timestep_sampling | sigmoid |
| caption_tag_dropout_rate | 0.1 |
| keep_tokens | 1 |
| rebalance_buckets | True |
| qwen_image_vae_2d | True (image-only 2D VAE; `--no-qwen-image-vae-2d` falls back to the 3D causal VAE) |
| compile | False (opt-in `--compile`; per-block torch.compile via triton-windows) |

### Style (`--type style`)

Same as character, with:

| Parameter | Value |
|-----------|-------|
| network_dim | 16 |
| learning_rate | 0.0001 (launch LR) |
| max_steps | 1600 at bs=4 (auto-scaled for other batch sizes) |

### Concept (`--type concept`)

For concept LoRAs (a pose/composition concept, e.g. `datasets/trap_doms_girl/`). One compact run; there is no strategy sweep.

| Parameter | Value |
|-----------|-------|
| network_dim | 4 |
| learning_rate | 0.0002 (higher launch LR than style) |
| max_steps | 1000 at bs=4 (auto-scaled for other batch sizes) |
| optimizer | Automagic3 (default; Automagic5 via `--optimizer`) |

Concept names derive with a `-Concept` suffix (`trap_doms_girl` -> `TrapDomsGirl-Concept`).

**Stage plans**: `--stage-plan` accepts `{"stages": [{"max_steps"?: int, "learning_rate"?: number, "optimizer"?: string, "scheduler"?: string, ...scheduler parameters}, ...]}`. All stages train the same LoRA continuously in one kohya call: the LoRA weights always carry over; optimizer state (AdamW moments, Automagic history) carries over while the optimizer type stays the same. `max_steps` is the extra steps a stage adds (missing: type/batch default budget); a later stage's `learning_rate` resets the optimizer's live LR at the boundary (omitted: inherit the previous stage's configured rate). Each stage selects its optimizer from `automagic3`, `automagic5`, `adamw`, `adamw8bit`; AdamW stages also select a kohya-supported scheduler (`constant`, `constant_with_warmup`, `linear`, `cosine`, `cosine_with_restarts`, `polynomial`, `inverse_sqrt`, `cosine_with_min_lr`, `warmup_stable_decay`) and its parameters (`lr_warmup_steps`, `lr_decay_steps`, `lr_scheduler_num_cycles`, `lr_scheduler_power`, `lr_scheduler_timescale`, `lr_scheduler_min_lr_ratio`). Self-adaptive optimizers ignore the scheduler. Each AdamW stage's scheduler runs over that stage's steps and restarts at the boundary. Earlier stages save `out/<Name>_stageN.safetensors` (1-based N); the final stage saves `out/<Name>.safetensors`; completed stage outputs are copied to `out/` even if a later stage fails. The boundary hook is `on_train_step_end` in `sd-scripts/train_network.py` (fork delta commit); the controller lives in `scripts/stage_training.py`.

**Automagic3 / Automagic5**: Automagic3 is the default optimizer for all three training types; `--optimizer automagic5` opts into the experimental Automagic5 (Householder-rotated Adafactor + pooled cosine-SNR lr control, vendored from ai-toolkit at commit `e933fafb`, which adds 1-buffer momentum and the step-0/Kahan fixes). Both adapt the LR within one kohya run; there is no phase split or phase-2 initialization. Automagic5 is the finishing-pass optimizer: append it as a later stage of a stage plan. The fork registers both with `fused=False` by default (the training loop clips grads and skips nan steps between backward and step, which the fused hook path bypasses) and uses a dummy scheduler so no LR scheduler overwrites the adapted LR. Covered by `tests/test_automagic3_optimizer.py` and `tests/test_automagic5_optimizer.py`.

**Learning rate and step bounds**: every user-supplied learning rate (CLI `--lr`, stage plan `learning_rate`, API `lr`/stage `learning_rate`, `/api/defaults`) must be in `[LEARNING_RATE_MIN, LEARNING_RATE_MAX]` = `[0.00001, 0.001]`; outside values are rejected at the boundary. Auto step budgets are clamped to `[AUTO_STEPS_MIN, AUTO_STEPS_MAX]` = `[600, 2000]` after batch-size scaling; explicit step counts are used as given.

**Auto repeats**: single epoch, `repeats = ceil(max_steps × batch_size / num_images)`, where max_steps is the total job budget across all stages. Pair coverage is driven by total exposure `max_steps × batch_size / num_images`. Coverage stats are reported by `--validate`, logged at training start, and saved in `training_config.json`. Override with `--repeats`.

**Checkpoints**: saved at 50%, 75% and 100% of the total budget (each intermediate stage additionally saves its own stage LoRA) plus the final model. `CheckpointController` in `scripts/stage_training.py` saves the step snapshots exactly at those kept steps from the post-step hook; kohya's `save_every_n_steps` stays `None` (its fixed stride could only hit arbitrary kept positions by saving every step). `_cleanup_extra_checkpoints` remains as a safety net for stale step files.

**VAE**: image-only 2D Qwen-Image VAE by default (sd-scripts #2382, `library/qwen_image_autoencoder_kl_2d.py`). The official 3D causal Conv3d weights are converted on load (kernel `weight[:, :, -1]`, temporal `time_conv` dropped - 44.6M vs 126.9M params). For single-image inputs the conversion is numerically exact (verified against the real weights: max latent diff 4.6e-6 in float32; in bf16 the diff is pure conv-kernel rounding, mean 1.9e-5). ~2x faster VAE encode and ~1/3 VAE peak VRAM. `--no-qwen-image-vae-2d` restores the 3D VAE (with `vae_chunk_size=64` + `vae_disable_cache=True` tuning, which are no-ops on the 2D VAE). The 2D VAE hard-rejects T>1 inputs - fine here, training only ever encodes 4D image batches.

**Resume**: a job is complete iff its final stage output exists (`{name}.safetensors`, also for a stage plan; earlier stages save `{name}_stageN.safetensors`). An incomplete job restarts from scratch (kohya state dirs are not saved, `save_state=False`). `job_manifest.json` carries `schema_version: 1`, the active stage as `phase`/`phase_count`, and overall `current_step`/`total_steps`.

**Output overwrite protection**: aborts if the final stage output already exists at the output path.

**Reproducibility**: writes `training_config.json` (and `<Name>_training_config.json`) after successful training with `schema_version: 1`. Contains all effective params, a `phases` list with one entry per stage (extra steps, learning rate, optimizer, scheduler, scheduler parameters and `init_from_previous`), the exact CLI command (`cli_command`), and training type.

## Studio App (`app/`)

Standalone GUI for the whole workflow: dataset download (Rust downloader sidecar), dataset prep pipeline, training, and live job monitoring. Web UI + JSON API on **127.0.0.1:10200** (port 10000+ = local dev servers); an optional Tauri v2 desktop shell wraps the same backend. **Read `app/AGENTS.md` in full before writing code under `app/`** - backend API, frontend, desktop supervisor, sidecars and app versioning are documented there, not here.

## Python Environment

- Uses `uv` for dependency management (no pip)
- CUDA 13.0 (cu130) for PyTorch — RTX 50-series GPU
- Run scripts with: `uv run python scripts/train.py --type character --dataset datasets/emiru/ ...`

## Dataset Format

Images + matching .txt caption files in `datasets/<name>/img/`:
```
datasets/emiru/img/
  image001.jpg
  image001.txt    ← comma-separated tags
```

Recommended: 12-20 images. `--validate` warns below 10 images per folder, above 25 for the `img/` root folder, and above 15 for outfit subfolders (the 25 base max applies to the root path only, never to the first-discovered subset).
