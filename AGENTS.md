# LoRA Matrix Trainer — Agent Instructions

## Project Overview

Python CLI tool for training Anima character and style LoRA models. Runs kohya-ss training **in-process** (imports `AnimaNetworkTrainer` directly, no subprocess or `accelerate launch`).

## Architecture

- **Entry point**: `scripts/train.py` — unified CLI for character and style training
- **Training engine**: `sd-scripts/anima_train_network.py` (kohya-ss, imported in-process)
- **Core modules**:
  - `scripts/cli_args.py` — argument parser, param parsing
  - `scripts/constants.py` — character/style defaults, model paths, validation limits
  - `scripts/validation.py` — dataset validation (folder structure, image counts, captions; converts non-JPG images to JPG in place) + training plan math: auto step budgets (`calculate_max_steps`), phase plan (`build_training_phases`), checkpoint placement (`relative_keep_points`, `compute_save_interval`)
  - `scripts/coverage_model.py` - pair-coverage model: exact per-pair meet probability for batch composition, min step budget for a coverage target
  - `scripts/dataset_toml.py` — generates `dataset.toml` configs for kohya-ss
  - `scripts/bucket_rebalance.py` — detects dominant aspect-ratio buckets and redistributes via cropping
  - `scripts/zip_training_data.py` — archives training images into a backup zip
  - `scripts/training_chart.py` — per-step metrics collector, ASCII terminal chart, PNG chart generation
- **Utility scripts**: `dedupe_images.py`, `infer_batch.py`, `list_loras.py`, `model_verify.py`, `prompt_generator.py`, `tag_extractor.py`, `setup_env.py`

## Dataset Structure

Each dataset is a single folder containing `img/` and `out/` subdirectories:

```
datasets/<name>/
  img/           ← training images + .txt captions
  out/           ← training output (models, charts, configs)
```

`--dataset` points to the parent folder (e.g., `datasets/emiru/`).

## Dataset Deduplication

Download batches contain the same picture at multiple resolutions plus re-uploads with added captions or edits. Before training, dedupe the download folder:

    uv run python scripts/dedupe_images.py datasets/<name>/downloads/          # dry run
    uv run python scripts/dedupe_images.py datasets/<name>/downloads/ --apply  # delete lower-quality copies

Keeps the highest-quality file per group (pixels, then file size, then name). Detection: dHash pre-filter + normalized pixel MAD with per-block limits + unmatched-edge verification (added text/overlays keep a file distinct).

## Training Types

### Character (`--type character`)

For single-character LoRAs. Compact rank, two-phase LR schedule: an aggressive identity pass, then a slow low-LR shading/detail pass.

| Parameter | Value |
|-----------|-------|
| network_dim | 8 |
| network_alpha | 1 |
| learning_rate | 0.0002 (phase 1 start; phase 2 runs at 1/5 of it = 0.00004) |
| batch_size | 4 |
| max_steps | 1000 total (auto from batch_size: bs=4→1000, bs=3→1350, bs=2→2000, bs=1→4000; split 40/60 into phases) |
| optimizer | AdamW8Bit |
| scheduler | cosine |
| mixed_precision | bf16 |
| timestep_sampling | sigmoid |
| caption_tag_dropout_rate | 0.1 |
| keep_tokens | 1 |
| rebalance_buckets | True |
| compile | False (opt-in `--compile`; per-block torch.compile via triton-windows) |

### Style (`--type style`)

Same as character, with:

| Parameter | Value |
|-----------|-------|
| network_dim | 16 |
| learning_rate | 0.0001 |
| max_steps | 1200 (auto from batch_size: bs=4→1200, bs=3→1600, bs=2→2000, bs=1→3200; single phase) |

**Two-phase character training**: the character budget is split by `build_training_phases()` (in `scripts/validation.py`) into two sequential in-process kohya runs - phase 1 = 40% of the budget at the starting LR (lock in identity), phase 2 = the remainder at LR/5 (slow shading/detail pass). Phase 2 initializes from phase 1's LoRA via `args.network_weights` (kohya's `--network_weights` path, `network.load_weights`), with a fresh optimizer and a fresh cosine schedule over its own steps. `--max-steps` sets the total budget (split 40/60); `--lr` sets the phase 1 LR (phase 2 is always 1/5 of it). Style training is a single phase and unchanged.

**Auto repeats**: single epoch, `repeats = ceil(max_steps × batch_size / num_images)`, where max_steps is the total budget. A single epoch minimizes reshuffle overhead; pair coverage (each image batched with most others at least once) is driven by total exposure `max_steps × batch_size / num_images`, not the epoch split - at default budgets coverage is complete. Coverage stats are reported by `--validate`, logged at training start, and saved in `training_config.json`. Override with `--repeats`.

**Checkpoints**: saved at 50% and 75% of the TOTAL budget plus the final model, so character training keeps `{name}-step00000400` (phase 1 boundary, i.e. phase 1's final model), `{name}-step00000500`, `{name}-step00000750` at bs=4. Kohya's native `save_every_n_steps` does the saving (per-phase stride = GCD of the phase length and its kept points, from `compute_save_interval()`). In multi-phase runs every phase (including the last) trains under a `{name}-phaseN` output name so phase-local step files can never collide with overall-numbered checkpoints; after each phase, non-kept saves are deleted (`_cleanup_extra_checkpoints`), step files are renamed to overall step numbers, and the phase's final model is rolled into the sequence (`_rename_checkpoints_to_total` - last phase's final becomes `{name}.safetensors`).

**Resume**: a phase is complete iff its model file exists in the work dir (phase finals: intermediate phases as `{name}-stepNNNNNNNN`, last phase as `{name}.safetensors`). Completed phases are skipped; the in-flight phase restarts from scratch (kohya state dirs are not saved, `save_state=False`). `job_manifest.json` carries `phase`, `phase_count` and overall `current_step`/`total_steps`.

**Output overwrite protection**: aborts if `{name}.safetensors` already exists at the output path.

**Reproducibility**: writes `training_config.json` artifact after successful training. Contains all effective params (including the `phases` list: steps, learning_rate, init_from_previous per phase), the exact CLI command (`cli_command` field), and training type.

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

Recommended: 12-20 images. `--validate` warns below 10 or above 25 images per folder (15 per outfit folder).
