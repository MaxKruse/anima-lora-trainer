# Changelog

All notable changes to Anima Studio are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-12-20

First-run completeness: a fresh install reaches "models ready, environment
ready" entirely in the app. Decisions recorded as ADRs under `docs/adr/`.

### Added

- **Settings page** (new nav tab): dataset and models folder settings with
  resolved paths, download defaults, training defaults, and an About panel
  (app version, engine commit, Python, torch/CUDA, uv.lock hash).
- **Versioned settings store**: `config.json` gains a `schema_version`
  (first: 1) and is owned by the backend through `GET/PUT /api/settings` -
  atomic writes, strict validation (unknown keys/types are 400s), migration
  of hand-written configs, and preservation of keys the app does not own.
  `dataset_dir` changes are flagged `restart_required`; `models_dir` applies
  without a restart.
- **Preflight checks** (`GET /api/preflight`): GPU (nvidia-smi), disk space,
  uv, WebView2 runtime, Python environment (venv + uv.lock sync stamp),
  base models, and datasets-folder writability - each reporting
  ok / warning / blocking with one clear next action.
- **First-run setup checklist**: on first start (no config file, missing
  models) the Datasets page shows the checklist instead of an empty grid -
  dismissible, resumable, never blocking manual navigation. Reachable later
  from Settings → Setup.
- **Base model manager**: `GET /api/models` registry (present / incomplete /
  missing with sizes and the resolved target directory), `GET /api/models/hub`
  for expected sizes/sha256 from the Hugging Face API, and
  `POST /api/models/download` - a resumable, hash-verified downloader running
  as a job with per-file progress (bytes, speed), clean cancel, disk-space
  preflight, and classified error copy (network, moved repo, disk full).
- **Training readiness gate**: `POST /api/train` and the Train page block on
  missing/incomplete base models, an unusable environment, or critically low
  disk - with the setup action shown up front instead of a failure buried in
  the job log.
- **`GET /api/about`**: app version (injected by the shell), sd-scripts
  engine commit, Python version, torch/CUDA stack, uv.lock hash.
- The Download page seeds its rate/max-files defaults and query hint from
  settings; the Train page seeds type/batch-size/default-preset from
  settings on a fresh draft.
- `scripts/train.py` and the app honor `ANIMA_MODELS_DIR` for base model
  resolution; the desktop shell passes `ANIMA_DATA_DIR` and
  `ANIMA_APP_VERSION` to the backend and writes a uv.lock sync stamp after
  the bundled environment sync.

### Changed

- `config.json` is no longer a hand-edited file; the desktop shell keeps
  reading it read-only at startup (dataset dir resolution unchanged).
- Base models for installed builds resolve from the settings/data root
  instead of relying on the runtime root coinciding with the data dir.

## [0.10.0] - earlier

- Workflow: download (Rust sidecar) → prep stages → validate → train
  (Automagic3, independent A/B/C run plans) → live monitoring (SSE logs,
  loss/LR sparklines, cancel). Tauri v2 desktop shell, NSIS per-user
  install, self-contained runtime resources, uv-managed venv, tray, close
  gate while a job runs, backend crash respawn.

[Unreleased]: https://github.com/MaxKruse/anima-lora-trainer/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/MaxKruse/anima-lora-trainer/compare/v0.10.0...v0.11.0