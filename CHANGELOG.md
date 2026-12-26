# Changelog

All notable changes to Anima Studio are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-26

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
- **Training engine**: sequential stage plans with per-stage optimizer and
  scheduler settings (CLI/API), Automagic3 by default and the optional
  Automagic5 finishing optimizer, bounded learning rates, auto step budgets
  clamped to 600-2000 steps, checkpoints at 50/75/100 percent of the budget
  and clean final-stage output naming.
- **Streamlined app workflow**: a New dataset action that creates `img/` and
  `out/` and opens the folder; downloads into new or existing datasets with
  only dataset, query and max files in the UI (plus rule34 meta-tag
  guidance); a fixed recommended Train plan with automatic batch size,
  2% AdamW warmup and a 50-step Automagic5 finisher; a Jobs list with
  progress, Open folder, Cancel and OOM retry; and a smaller Settings page.
  The Train page has no hyperparameter controls; default step budgets and
  the default type remain editable in Settings, while per-stage settings
  are CLI/API only.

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
- The app UI no longer exposes dataset prep, storage/cleanup, LoRA listing,
  training presets or job logs; those backend routes and CLI tools remain
  available for compatibility and advanced use.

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
- Validation rejects images with extreme aspect ratios whose bucket side
  would be below 16 px or above Anima's 4096 px positional-embedding limit,
  listing the offending files instead of letting training crash.
- Training checkpoints are saved at the exact kept steps, and multi-stage
  plans save the final stage as `out/<Name>.safetensors`.
- WebView2 no longer replays a stale `index.html` after an in-place upgrade:
  the HTML shell is served with `Cache-Control: no-store` and the shell
  navigates with a fresh cache-busting URL on every launch.

### Known limitations

- See [docs/known-limitations.md](docs/known-limitations.md). Manual
  clean-VM install, installer verification and the in-place upgrade
  check are tracked in [docs/release-checklist.md](docs/release-checklist.md).

[1.0.0]: https://github.com/MaxKruse/anima-lora-trainer/releases/tag/v1.0.0
