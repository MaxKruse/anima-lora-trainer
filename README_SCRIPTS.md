# LoRA Trainer - Scripts Quickstart

The shortest path from clone to trained LoRA using only the CLI (`scripts/`).
For the GUI (Anima Studio) and the installer, see [README.md](README.md).
The frozen 1.0 CLI flags and output contracts are in
[docs/contracts.md](docs/contracts.md); supported scope and limits are in
[docs/known-limitations.md](docs/known-limitations.md).

## 1. Prerequisites

- [uv](https://docs.astral.sh/uv/) — provisions Python 3.10+ automatically
- NVIDIA GPU, RTX 30-series or newer, driver installed (`nvidia-smi` must work)

## 2. Clone

```bash
git clone https://github.com/MaxKruse/anima-lora-trainer.git
cd anima-lora-trainer
git submodule update --init sd-scripts   # kohya-ss training engine
```

The `tools/` submodules are private and GUI-only — not needed for scripts.

## 3. Environment (venv + deps)

```bash
uv run python scripts/setup_env.py   # detect GPU -> writes pyproject.toml with the matching CUDA wheels (cu128/cu130)
uv sync                              # creates .venv + installs deps (downloads several GB)
```

No venv activation needed — every command below runs through `uv run`.

## 4. Base models (one-time; gitignored)

All three files live in one repo - [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) - under `split_files/`. Copy them into `models/` (or point `ANIMA_MODELS_DIR` at the folder the app uses):

| File under `models/` | Path in the repo |
|---|---|
| `diffusion_model/anima-base-v1.0.safetensors` | `split_files/diffusion_models/anima-base-v1.0.safetensors` |
| `text_encoder/qwen_3_06b_base.safetensors` | `split_files/text_encoders/qwen_3_06b_base.safetensors` |
| `vae/qwen_image_vae.safetensors` | `split_files/vae/qwen_image_vae.safetensors` |

## 5. Dataset

```
datasets/<name>/
  img/    images + one .txt caption per image (comma-separated tags)
  out/    training output (created automatically)
```

12-20 images recommended; subfolders inside `img/` (e.g. outfits) become separate training subsets.

Optional prep:

```bash
uv run python scripts/dedupe_images.py datasets/<name>/img/   # dry run; add --apply to delete duplicates
uv run python scripts/dedupe_images.py datasets/<name>/img/ --apply --trash   # restorable move to .trash/
uv run python scripts/crop_sweep.py datasets/<name>/img       # even out aspect-ratio buckets (in-place)
```

Video/GIF sources become unique stills in three stages:

```bash
uv run python scripts/unique_frames.py extract     --src <download-dir> --scratch datasets/<name>/.scratch
uv run python scripts/unique_frames.py cluster     --scratch datasets/<name>/.scratch --target 500
uv run python scripts/unique_frames.py materialize --scratch datasets/<name>/.scratch --out datasets/<name>/img
```

## 6. Validate (mandatory)

```bash
uv run python scripts/train.py --type character --dataset datasets/<name>/ --validate
```

Training refuses to start without it. Hard errors (no `img/`, no images, no captions) block; warnings do not.
Side effects: non-JPG images are converted to JPG in place (captions renamed to match), `out/` is created,
and the `.validation.json` gate is written — re-run after moving or renaming a dataset.

## 7. Train

```bash
uv run python scripts/train.py --type character --dataset datasets/<name>/   # -> <Name>-Anima.safetensors
uv run python scripts/train.py --type style   --dataset datasets/<name>/    # -> <Name>-Style-Anima.safetensors
uv run python scripts/train.py --type concept --dataset datasets/<name>/    # -> <Name>-Concept.safetensors
```

| Type | dim | LR | Steps (bs=4) | Schedule |
|---|---|---|---|---|
| `character` | 8 | 0.0002 | 1000 | one Automagic3 run |
| `style` | 16 | 0.0001 | 1600 | one Automagic3 run |
| `concept` | 4 | 0.0002 | 1000 | one Automagic3 run |

Common overrides: `--name`, `--output`, `--lr`, `--bs`, `--max-steps`, `--network-dim`, `--repeats`, `--compile`.
Full list: `--help`.
`uv run lora-train ...` is registered after `uv sync` and takes the same flags as `scripts/train.py`.

`--optimizer automagic3` stays the default. `--optimizer automagic5`
selects the experimental Automagic5 optimizer, intended for a finishing
stage (add a later stage with `"optimizer": "automagic5"` in
`--stage-plan`). `--optimizer adamw` and `adamw8bit` use the scheduler
selected per stage.

Learning rates must stay between 0.00001 and 0.001 (`--lr`, the stage plan's
`learning_rate` and the app/API reject values outside that range). Auto step
budgets scale with batch size and clamp to 600 to 2000 steps; an explicit
`--max-steps` is used as given.

Cancel a running job: `echo > jobs/<Name>.cancel` (e.g. `jobs/Emiru-Anima.cancel`).

## 8. Output (`datasets/<name>/out/`)

- `<Name>.safetensors` — final model
- `<Name>_training_chart.png` — loss/LR chart
- `<Name>_training_config.json` and `training_config.json` - all effective params + the exact CLI command (reproducibility); `schema_version` is 1
- `.work/` — 50% / 75% step checkpoints (`<Name>-step00000NNN.safetensors`), TensorBoard logs, dataset config, image backup zip

Re-running a name aborts if the final model already exists (overwrite protection). Independent run-plan entries skip outputs that already exist.
Resume: an incomplete run restarts from scratch.
