# Changelog

All notable changes to Anima Studio are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Dataset validation now rejects images with extreme aspect ratios whose
  sd-scripts bucket has a side below 16 px or above Anima's 4096 px
  positional-embedding limit, listing the offending files instead of letting
  training crash. Bucket-rebalance crop targets stay inside the same limit.

## [1.0.0-RC6] - 2026-12-25

### Changed

- The Jobs log pane shows the newest line at the top in a flexible, taller
  viewport with a wider right column. Following stays at the top until the
  user scrolls down; "Jump to newest" restores it. Copy log still copies the
  chronological lines.
- Version pinned to `1.0.0-RC6` for the next pre-release installer build;
  this build is not a final release.

### Fixed

- Training checkpoints are saved exactly at 50%, 75% and 100% of the step
  budget. Budgets whose kept positions share no common divisor (for example
  an 850-step stage plan) no longer fall back to saving a checkpoint after
  every step.
- Multi-stage plans save the final stage as the clean
  `out/<Name>.safetensors`; only earlier stages keep the `_stageN` suffix.
- Job logs treat carriage-return progress updates as rewrites of the current
  line, so tqdm progress no longer floods the Jobs log pane with one entry
  per update.

## [1.0.0-RC5] - 2026-12-23

### Changed

- Reworked the Train page around guided plans: an AdamW/AdamW8bit or
  Automagic3 base run plus an optional Automagic5 finishing pass. The form
  now shows the recommended step budget, learning rate and dataset-size
  batch size in the fields, and a training guide explains the rules.
- Learning rates are capped to 0.00001-0.001 in the CLI, API, stage plans
  and Train form. Automatic step budgets are clamped to 600-2000 steps.
- The default Train plan is a real two-stage run: AdamW with cosine decay,
  then an Automagic5 finishing pass at 20% of the steps and 1.5x the base
  learning rate.
- Version pinned to `1.0.0-RC5` for the next pre-release installer build
  after the training UI and guidance rework; this build is not a final
  release.

### Removed

- AutoLithium (`--optimizer autolithium`) is removed from the trainer, CLI,
  API and Train form. Use a two-stage plan with an Automagic5 finishing pass
  instead.

## [1.0.0-RC4] - 2026-12-22

### Added

- AutoLithium (`--optimizer autolithium`, UI: `AutoLithium (auto 2-phase)`)
  in the sd-scripts fork and Train form. One optimizer run now folds in the
  successful Akumi v3 recipe: 60% of the known step budget is an AdamW
  settle phase (warmup and cosine decay to a near-zero floor), then the
  settle state is discarded and a fresh Automagic5-style detail phase starts
  at the launch LR with LR growth capped at 3x. AutoLithium ignores the
  external scheduler, like the other self-adaptive optimizers.

### Changed

- Version pinned to `1.0.0-RC4` for the next pre-release installer build
  after the AutoLithium work; this build is not a final release.

## [1.0.0-RC3] - 2026-12-22

### Changed

- Version pinned to `1.0.0-RC3` for the next pre-release installer build
  after the per-stage optimizer and scheduler work; this build is not a final
  release.

## [1.0.0-RC2] - 2026-12-22

### Added

- Per-stage optimizer and scheduler selection. Each stage picks
  `automagic3`, `automagic5`, `adamw` or `adamw8bit`; AdamW stages also pick
  any kohya-supported scheduler (`constant`, `constant_with_warmup`,
  `linear`, `cosine`, `cosine_with_restarts`, `polynomial`,
  `inverse_sqrt`, `cosine_with_min_lr`, `warmup_stable_decay`) and its
  warmup/decay steps, cycles, power, timescale and min-LR ratio.

### Changed

- Optimizer state carries over between stages while the optimizer type is
  unchanged; switching optimizer starts a fresh optimizer. Each AdamW
  stage's scheduler runs over that stage's own steps and restarts at the
  boundary. Self-adaptive optimizers ignore the scheduler.
- Version pinned to `1.0.0-RC2` for pre-release installer builds; this
  build is not a final release.

## [1.0.0-RC1] - 2026-12-22

### Changed

- Training plans are now sequential stages (`--stage-plan` and the API
  `stages` field) replacing the independent A/B/C `--run-plan` / `runs`
  feature. All stages train the same LoRA in one continuous job: the LoRA
  weights and optimizer state carry over, `max_steps` is the extra steps a
  stage adds, and a later stage's `learning_rate` resets the optimizer's
  live learning rate at the stage boundary. Stage 1 saves
  `out/<Name>.safetensors` and stage N saves `out/<Name>_stageN.safetensors`.
  Saved presets and drafts with the old `runs` shape are converted on load.
- Version pinned to `1.0.0-RC1` for pre-release installer builds; this
  build is not a final release.

## [1.2.0] - 2026-12-22

### Added

- Train > advanced parameters shows an Automagic5 hint to use 60% of the
  default steps (same-settings A/B runs showed Automagic5 moving the LoRA
  weights about 3x further than Automagic3 at the same step count, which
  can wash out colors).

### Changed

- Automagic5 updated to upstream e933fafb (2026-12-21): 1-buffer momentum
  (beta1=0.9, beta2=0.99), step-0 direction seeding (no [0,0] startup spike)
  and the Kahan zero-weight guard across the 4/8/16-bit modes.

## [1.1.0] - 2026-12-21

### Added

- Optional `--optimizer automagic5` on the trainer CLI: the experimental
  Automagic5 self-adapting optimizer (Householder-rotated Adafactor +
  pooled cosine-SNR lr control, vendored from ostris/ai-toolkit into the
  sd-scripts fork). Automagic3 remains the default for all training types.
- Optimizer selectable in the app: Train > advanced parameters offers
  `automagic3` (default) and the experimental `automagic5`, sent as the
  `optimizer` request field (`--optimizer` on both the flat and run-plan
  paths); the per-run plan preview names the selection and saved presets
  carry it.
- Per-mode default step budgets in Settings
  (`training.default_steps_character`, `default_steps_style`,
  `default_steps_concept`); training previews, jobs and the validation marker
  use the configured values.

### Changed

- Default bs=4 step budgets are now 1000 for character, 1600 for style and
  1000 for concept (previously 800 / 1400 / 500).

## [1.0.0] - 2026-12-20

Anima Studio 1.0 is the complete, supportable release for a clean Windows
machine: install, finish setup, get the base models, prepare and validate a
dataset, train a LoRA and find the result without a terminal.

This release closes the 0.11 to 0.15 milestones. See
[docs/whats-new-1.0.md](docs/whats-new-1.0.md) for the user-facing tour and
[docs/known-limitations.md](docs/known-limitations.md) for the scope and
limits.

### Added

- **First-run completeness** (0.11): Settings page and versioned backend
  settings store, preflight checks, first-run setup checklist, base model
  manager with resumable verified downloads and progress, and the training
  readiness gate.
- **Data safety** (0.12): trash-backed deletes with manifest and restore,
  typed-name dataset delete, storage inventory and confirmed cleanup actions,
  crop-sweep restore, and job artifacts under the data root.
- **Persistent state** (0.13): persisted job records and per-job log files,
  job history across backend restarts, backend-owned training presets,
  diagnostics bundle export and job error hints.
- **Release engineering** (0.14): optional sidecars with graceful disable,
  license bundle in the installer and About page, CI, release
  workflow, version/changelog tooling, manual update check, and release
  builds without a build-machine checkout fallback.
- **Hardening and UX** (0.15): OOM retry at a lower batch size, disk-full
  safety, moved-dataset validation reasons, cancellation cleanup, backend
  identity and foreign-listener protection, job progress and dataset last
  activity, performance work for 1,000+ images and long job histories,
  restart/SSE coverage, accessibility and DOM tests, and the clean-VM and
  upgrade checklists.
- **Frozen contracts**: `docs/contracts.md` documents the 1.0 data layout,
  schema versions (`config.json`, `presets.json`, job records,
  `training_config.json`, `job_manifest.json`), CLI flags, API routes and
  SSE shapes.
- **Rule34 credentials**: dataset downloads require the user's own
  rule34.xxx API key and user ID; no shared key is bundled. Settings >
  Download defaults stores them (redacted from diagnostics), the download
  job receives them only through environment variables, and the Download
  page explains how to get a key and how to format tag searches. Setup
  has a Rule34 API key check with the account-page steps. The default
  download rate is 60/min (54 effective) to stay under rule34.xxx's 60
  requests per 60 seconds API limit and its one-key-per-account rule.

### Changed

- Training jobs receive the settings-resolved models directory as
  `ANIMA_MODELS_DIR`.
- Job records left non-terminal by a killed backend are rewritten as
  terminal failed on startup.
- The desktop app is Windows 10/11 x64 only; Linux/macOS are explicitly
  unsupported for the app.
- Installer signing is optional and not required for 1.0: releases publish
  unsigned installers by default and accept the Windows SmartScreen
  warning. Signing secrets can be added later without app changes.

### Fixed

- The coverage model no longer overflows at large image counts with small
  batch sizes (for example 1,000 images at batch size 2).
- Dropped job streams reconnect with the last event cursor instead of
  staying closed.
- Jobs no longer stay starting or running after a spawn failure or an
  unexpected watcher error.
- The Windows desktop shell no longer flashes a console window when it
  runs the startup environment sync, exports diagnostics or invokes
  taskkill; console children are created with `CREATE_NO_WINDOW`.

### Known limitations

- See [docs/known-limitations.md](docs/known-limitations.md). Manual
  clean-VM install, installer verification and the in-place upgrade
  check are tracked in [docs/release-checklist.md](docs/release-checklist.md).

## [0.15.0] - 2026-12-20

Hardening, quality and UX pass: known failure modes fail cleanly, the test
story covers the real user paths, and the rough edges are gone.

### Added

- **OOM retry at a lower batch size**: every training job stores its
  request, and `POST /api/jobs/<id>/retry-lower` reuses the normal gates
  with half the effective batch size without re-validating the dataset.
  The Jobs error panel offers the retry. Spawn failures and unexpected
  watcher errors now finalize jobs as failed instead of leaving them
  starting or running.
- **Disk-full safety**: ENOSPC, Windows error 112 and message shapes are
  classified everywhere; the model downloader keeps the partial and the
  previous verified target; validation, crop sweep, unique frames, trash
  manifests and JSON writes use temp + replace with cleanup; prep CLIs
  print a disk-full hint.
- **Moved-dataset validation state**: a single `validation_marker.py`
  reports valid/missing/moved/changed/invalid/unreadable reasons for
  both the dataset scanner and the training gate; the UI explains a
  moved folder and offers re-validate, and an open dataset that disappears
  shows a notice with Back to datasets.
- **Cancellation**: sidecar jobs write job-id cancel files, cooperative
  Python children get the full grace window while non-cooperative
  sidecars are killed sooner, and each prep stage cleans up on cancel
  (unique frames removes partial outputs, crop sweep rolls back, dedupe
  finishes its trash manifest). Explicit model-download cancel removes
  the current `.part` while errors keep it for resume. The Jobs page
  confirms cancel through ConfirmDialog.
- **Backend identity and port conflict handling**: `GET /api/health`
  reports service/version/pid/project_root/data_dir; the desktop shell
  adopts an existing backend only when both folders match, shows the
  identity of another Anima backend instead of adopting it silently,
  and shows a port-conflict page for any foreign listener. The close
  gate ignores foreign listeners.
- **Job progress and dataset activity**: base-model download progress is
  parsed into `Job.progress`; job rows show stage, elapsed and failure
  reason without expanding plus progress bars (indeterminate for prep);
  dataset cards show image counts, validation state and last activity.
- **Performance**: single-walk dataset scans with precomputed
  fingerprints, reusable tag coverage, a faster coverage model (with a
  large-repeat fallback fixing an overflow at 1,000 images, batch size
  2), `GET /api/jobs?include_curves=false` for list polling, 120-tile
  dataset grid pages and 50-row Jobs pages.
- **SSE and restart coverage**: reconnect/backoff with cursor replay,
  50 ms log batching with a 2,000-line cap, a real-process restart test
  that kills the backend mid-training and verifies history, logs,
  presets, settings and a new job, and SSE tests for Last-Event-ID,
  `?after=`, dropped streams, 2,000-line volume and ring caps.
- **Release verification**: `docs/release-checklist.md` clean-VM and
  upgrade checklist, a non-GPU clean-install workflow test, a 0.10.0
  data-root upgrade compatibility test, and a route inventory mapping
  every `/api` route to covering tests.
- **Accessibility and UX**: a happy-dom + Testing Library harness with
  dialog, lightbox, Settings, Train, Download and PrepPanel keyboard/focus
  tests; labeled form controls; Cancel-focused dialogs with focus
  restore; a token contrast test (all text tokens >= 4.5:1); global
  reduced-motion CSS; shared `LoadingState`, warning notices and
  ConfirmDialog everywhere (no native confirm prompts remain).

### Fixed

- `scripts/coverage_model.py` no longer raises `OverflowError` for large
  datasets at small batch sizes (for example 1,000 images, batch size 2).
- Job records left non-terminal by a killed backend are rewritten as
  terminal failed on the next startup, so history stays stable.
- Jobs dropped their stream on the first error; they now reconnect with
  the last event cursor and bounded backoff.

## [0.14.0] - 2026-12-20

Release engineering and distribution: the app builds from a clean public
clone, releases can be published from a tag, licenses ship with
the installer, and the About page can check for updates.

### Added

- **Optional sidecars** (`GET /api/capabilities`): the download and enhance
  components depend on private `tools/` submodules and are optional. When
  absent, `POST /api/download` and the `enhance` prep stage answer 503
  with actionable copy instead of 500, and the UI disables only those
  features. `build.ps1` skips missing sidecar sources and gains
  `-PreflightOnly` for CI.
- **License bundle** (`licenses/`): MIT for Anima Studio, Apache-2.0 for
  `sd-scripts`, MIT for the first-party sidecars. Bundled as installer
  resources, required by build preflight, and reported by `GET /api/about`
  and Settings > About.
- **CI and release workflows**: `.github/workflows/ci.yml` runs ruff,
  pytest, frontend typecheck/build/tests, desktop `cargo test`, version
  sync, and the build preflight on Windows. `.github/workflows/release.yml`
  builds the installer on a version tag, signs it optionally with
  Authenticode when PFX secrets are configured (`app/desktop/sign.ps1`),
  writes `SHA256SUMS.txt` and
  release notes, and publishes the GitHub release. `docs/release.md`
  documents the secrets and process.
- **Version tooling**: `scripts/version.py` checks and bumps
  `Cargo.toml`, `Cargo.lock` and `tauri.conf.json` atomically and extracts
  changelog sections for release notes; `tests/test_version_sync.py`
  enforces sync.
- **Manual update check**: `GET /api/update-check` compares the app
  version with the latest GitHub release (cached 10 minutes, failures
  degrade to a readable error), and Settings > About shows the result
  with an Open release page action backed by allowlisted
  `POST /api/open-url`. There is no auto-updater (ADR 0005).
- **Release decisions** ([ADR 0005](docs/adr/0005-release-scope-and-decisions.md)):
  Windows 10/11 x64 only for 1.0, optional private sidecars, manual update
  notice, and frozen app and CLI contracts.

### Changed

- Release builds no longer fall back to `C:\Dev\anima-lora-trainer`.
  Resolution is `ANIMA_ROOT` -> CWD unless it is itself a bundled resource
  candidate -> bundled resources -> debug-only default; an installed app
  launched from its own folder stays on the self-contained bundled path.
- `build.ps1` now fails when the Tauri build exits non-zero instead of
  reporting a possibly stale installer.
- The signing integration test is opt-in (`ANIMA_RUN_SIGN_TEST=1`) so
  default test runs do not raise Windows certificate-trust prompts.

## [0.13.0] - 2026-12-20

Persistent state, history and diagnostics: nothing important is lost on
app restart, and support requests can be answered with a zip.

### Added

- **Persisted job history**: every job writes a record under the jobs dir
  (metadata, status transitions, final runs/curves, error tail, log file).
  The Jobs page survives backend restarts - completed, failed, cancelled
  and interrupted jobs come back from disk with readable logs; a record
  left non-terminal is labelled interrupted. The manifest scan keeps
  covering runs started outside the backend. Retention: 200 records /
  500 MB, oldest evicted first, live jobs never.
- **Per-job log files**: streamed output tees to
  `<jobs>/logs/<job-id>.log` (8 MB cap, tail-preserving truncation);
  `GET /api/jobs/<id>/log` serves the readable tail for live and
  disk-rebuilt jobs.
- **Backend-owned training presets**: `GET/PUT /api/presets`, stored in
  `<data>/presets.json` instead of the WebView profile; a localStorage
  stash migrates once. The working draft stays local.
- **Diagnostics bundle**: `POST /api/diagnostics/export` (Settings →
  About) and the backend error page's Export button (via
  `python -m app.backend.diagnostics`) write a zip with system facts,
  the redacted config, recent backend logs and the newest job records
  with log tails - never datasets, images, captions or weights.
- **Job error hints**: the Jobs error panel shows one actionable hint
  for the common failure shapes (CUDA OOM, disk full, missing base
  models, download failures) above the raw tail.

## [0.12.0] - 2026-12-20

Data safety and lifecycle: destructive operations are explicit,
reversible where practical, and disk usage is visible. The trash
mechanism is recorded as ADR 0004.

### Added

- **Trash-backed deletes** (`scripts/trash.py`, ADR 0004): dedupe drops,
  dataset deletion and crop-sweep restores land in restorable `.trash/`
  batches with a manifest; `restore_batch` moves them back without ever
  overwriting. The app's dedupe stage always runs with `--trash`; the CLI
  keeps its destructive default and gains `--trash` / `--trash-dir`.
- **Dataset deletion**: `DELETE /api/datasets/<name>` behind a typed-name
  confirmation and a `GET .../delete-plan` listing what will be freed;
  the folder moves to the datasets root's trash, and stale job records
  and the last-dataset UI hint are dropped.
- **Storage panel** on the dataset detail page: per-area disk usage
  (`img/`, `downloads/`, `out/` results, `out/.work/`, `.scratch/`,
  `.trash/`), the total, and free space on the data drive.
- **Cleanup actions** with confirmation dialogs (counts + bytes first,
  freed-bytes feedback): delete downloads/, delete .scratch/, delete
  checkpoints, delete out/.work/ for finished runs, and a bulk "clean
  finished work dirs". The protected result files (final models, training
  configs, validation markers) are never touched.
- **Restore originals**: the dataset page undoes a crop sweep - originals
  move back from `.scratch/fullres/`, the replaced crops go to `.trash/`.
- **Destructive-stage confirmations** in the prep panel: the crop sweep
  states what it replaces and where the originals go; an applied dedupe
  scans first (`GET .../dedupe-plan`) and shows the duplicate count and
  bytes moving to `.trash/`.

### Changed

- Job artifacts (cancel files, stale job JSON) move from the repo root to
  `<data root>\jobs\` for installed builds (`ANIMA_DATA_DIR/jobs`); the
  repo's `jobs/` stays the dev default.
- The Download page disclosure matches the new dedupe behavior:
  duplicates move to `.trash/`, they are not deleted.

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

[Unreleased]: https://github.com/MaxKruse/anima-lora-trainer/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/MaxKruse/anima-lora-trainer/compare/v0.15.0...v1.0.0
[0.15.0]: https://github.com/MaxKruse/anima-lora-trainer/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/MaxKruse/anima-lora-trainer/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/MaxKruse/anima-lora-trainer/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/MaxKruse/anima-lora-trainer/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/MaxKruse/anima-lora-trainer/compare/v0.10.0...v0.11.0
