# Studio App (`app/`) - Agent Instructions

Standalone GUI for the whole workflow: dataset download (Rust downloader sidecar), dataset prep pipeline, training, and live job monitoring. Web UI + JSON API on **127.0.0.1:10200** (port 10000+ = local dev servers); an optional Tauri v2 desktop shell wraps the same backend.

Read the focused docs before changing an area:

- `docs/backend.md` - backend modules, job lifecycle, SSE contract, API routes
- `docs/frontend.md` - pages, shared helpers, UX contracts, frontend checks
- `docs/prep.md` - prep stages, preflight rules, chained pipeline behavior
- `docs/sidecars.md` - optional sidecar binaries, capabilities and downloader behavior
- `docs/desktop.md` - Tauri supervisor, bundled install, data root, logging

## Layout

- **Backend** (`app/backend/`): `main.py` builds the FastAPI app; routes live in `routers/` (`capabilities_api`, `datasets_api`, `training`, `prep`, `download`, `jobs_api`, `settings_api`, `models_api`, `presets_api`, `diagnostics_api`); request bodies in `schemas.py`; dataset path guard in `paths.py`; dataset scan in `datasets.py`; job manager in `jobs.py` with the `Job` record/stream helpers in `job_runtime.py`, startup disk reconciliation in `job_scan.py`, persisted job records + retention in `job_records.py`, and size-capped per-job log files in `job_logs.py`; UTF-8 stdio fix in `stdio.py`; the versioned settings store in `settings.py`, the setup checks + training gate in `preflight.py`, the base model registry/hub metadata in `base_models.py`, the resumable downloader CLI in `model_download.py`, the About facts in `about.py`, the storage inventory + cleanup actions in `storage.py`, the typed-name dataset delete in `dataset_delete.py`, the backend-owned training presets in `presets.py`, the support diagnostics bundle in `diagnostics.py`, and optional sidecar capability detection in `capabilities.py`. Trash batches come from `scripts/trash.py` (shared with the CLIs).
- **Frontend** (`app/web/`): Vite + React 19 + TypeScript + Tailwind v4, bun toolchain. Pure helpers in `lib/` (tested by `bun test`), shared components in `components/`, pages in `pages/`. Design tokens and shared component classes are in `src/index.css`.
- **Desktop shell** (`app/desktop/`): Tauri v2 under `src-tauri/`; see `docs/desktop.md`.
- **Sidecar binaries** (`app/bin/`, gitignored): optional components built from the private `tools/` submodules (download -> `rust34-downloader`, enhance -> `rust-image-resizer`); see `docs/sidecars.md`. `GET /api/capabilities` is the backend source of truth for which build includes them.

## Core contracts

- **Jobs**: one GPU at a time. `Job.status` is `starting|running|completed|failed|cancelled`; terminal jobs publish status and their terminal snapshot before `finished_at`, and log lines stream only over SSE (`id: <seq>`, resumable via `Last-Event-ID`; snapshots carry no log tail). There is intentionally no `GET /api/jobs/<id>` route (the 0.13 `GET /api/jobs/<id>/log` serves log text only): clients seed from `GET /api/jobs` plus SSE replay. Cancel writes `jobs/<name>.cancel` files, then force-kills after a grace period.
- **Job history** (0.13): every job writes a persisted record (`<jobs>/<job-id>.json` via `job_records.write_record`) at spawn and finalize; startup loads records (non-terminal => interrupted, labelled) and the manifest scan covers only what records miss (`job_scan` + `Coverage`). Streamed lines tee to `jobs/logs/<job-id>.log` (`job_logs`, 8 MB cap, tail-preserving). Retention: 200 records / 500 MB, oldest evicted first with their logs, live jobs protected via `keep_ids`.
- **Presets** (0.13): training presets live in the backend (`GET/PUT /api/presets`, `<data base>/presets.json`); the frontend migrates a localStorage stash once. The working draft stays in localStorage.
- **Settings**: `config.json` (app data root) is versioned (`schema_version`) and owned by the backend - the single writer at runtime; the desktop shell reads it read-only at startup (docs/adr/0001). `PUT /api/settings` validates strictly (400s on unknown keys/types), writes atomically, preserves keys the app does not own, and flags `restart_required` (only `dataset_dir`). Models resolve per call: `ANIMA_MODELS_DIR` env > settings > `ANIMA_DATA_DIR/models` > repo (docs/adr/0003); `scripts/train.py` honors the same variable.
- **Readiness gate**: `POST /api/train` and the Train page block on the blocking preflight checks among disk/env/models (`preflight.train_gate_blockers`); a missing GPU stays a warning. Base model downloads are `models` jobs (one at a time, cancel via `jobs/<job-id>.cancel`, partial files resume).
- **Optional sidecars** (0.14): a clean public clone builds and runs without the private `tools/` submodules. `GET /api/capabilities` returns `{"sidecars": {"download": bool, "enhance": bool}, "missing": [...], "sidecars_dir": "..."}` based on `config.BIN_DIR`; `POST /api/download` (dry run and real) and the `enhance` prep stage answer 503 with actionable copy when their sidecar is absent (no job spawned), while other prep stages, validation and training still work. The frontend disables only on an explicit false - a loading or failed capabilities request leaves features enabled.
- **Validation**: marker in `out/.validation.json` with a dataset fingerprint; image/caption edits make it stale. `POST /api/datasets/<name>/validate` accepts `training_type` and `batch_size`; the Train page gates Start on a validated dataset.
- **Training**: Automagic3 only, one phase per run; independent A/B/C runs via `--run-plan`; no optimizer, scheduler or strategy controls.
- **Data safety** (0.12): destructive app operations are trash-backed or confirmed with counts/bytes. Trash batches live under `.trash/` (`scripts/trash.py`: manifest + `restore_batch`, never overwrite; docs/adr/0004) - dedupe drops, dataset deletion and replaced crops. Cleanup actions (downloads, .scratch, checkpoints, finished work dirs) are confirmed deletes that never touch the protected result files (finals, training configs, validation markers at `out/` root). Job artifacts (cancel files, stale job JSON) live in `ANIMA_DATA_DIR/jobs` when the shell hands over the data root, else the repo's `jobs/` - `config.JOBS_DIR` and `scripts/train.py` resolve the same rule.
- **Naming**: `scripts/naming.py` owns the LoRA name, run label, dataset name and plan-label rules; the frontend mirrors them in `app/web/src/lib/naming.ts` and `tests/test_naming_parity.py` fails on drift.
- **Release scope and licensing** (0.14, docs/adr/0005): Anima Studio 1.0 supports Windows 10/11 x64 only; Linux/macOS are unsupported for the app (the CLI may run elsewhere but is unsupported for the app). The private sidecars stay optional components: release builds bundle them when present and carry `licenses/SIDECARS_LICENSE.txt` (MIT, first-party MaxKruse works). `licenses/` holds the three required license texts (app MIT, sd-scripts Apache-2.0, sidecars MIT); `build.ps1` requires them in preflight and `tauri.conf.json` bundles the folder as `licenses` resources. `GET /api/about` reports `licenses`: `app`, `engine`, `sidecars`, `dir`, `files` (missing folder -> empty `files`).
- **Frontend state**: pages Datasets / Download / Train / Jobs; drafts persist in localStorage (`anima-studio:train-draft`, `anima-studio:download-draft`; training presets moved to the backend in 0.13, `anima-studio:train-presets` is only read once for migration); polling pauses while the page is hidden; validation chips come from `components/ValidationChip.tsx` + `lib/validation.ts`.
  Since 0.11 there is also a Settings page (settings, setup checklist, base
  model manager, About) and a first-run setup panel on the Datasets page
  (dismissal sticky in `anima-studio:setup-dismissed`); the setup checklist
  and its tone live in `components/SetupChecklist.tsx` + `lib/setup.ts`.

## Verify

- Frontend: `cd app/web && bunx tsc --noEmit && bun run build && bun test ./src`
- Backend lint: `uvx ruff@0.17.8 check app/ scripts/`
- Backend tests: `uv run python -m pytest tests/test_backend_jobs.py tests/test_backend_api_e2e.py tests/test_backend_datasets.py tests/test_naming_parity.py tests/test_backend_settings.py tests/test_backend_settings_api.py tests/test_backend_preflight.py tests/test_backend_models.py tests/test_backend_about.py tests/test_backend_storage.py tests/test_backend_dataset_delete.py tests/test_backend_prep_safety.py tests/test_backend_capabilities.py tests/test_backend_job_records.py tests/test_backend_job_logs.py tests/test_backend_presets.py tests/test_backend_diagnostics.py tests/test_licensing.py tests/test_trash.py tests/test_crop_sweep.py tests/test_jobs_dir.py` (stubbed train.py, no GPU, no network)
- Full Python suite: `uv run python -m pytest -q`
- Release tooling tests: `uv run python -m pytest tests/test_version_sync.py tests/test_workflows.py tests/test_sign_ps1.py` (version sync, workflow contracts, and sign.ps1 with a throwaway certificate; the signing test skips outside Windows or without signtool)
- Desktop-shell E2E: `uv run python tests/e2e_desktop_shell.py` (needs `cargo build --release` in `src-tauri/`; pops the app window for ~30s, kills only processes it started)

## App Versioning

The desktop app's version lives in three files that must stay in sync (`tests/test_version_sync.py` enforces it):

- `app/desktop/src-tauri/Cargo.toml` - `version` (crate version)
- `app/desktop/src-tauri/Cargo.lock` - the `anima-studio` package's `version` (only that entry)
- `app/desktop/src-tauri/tauri.conf.json` - `version` (what the NSIS bundle carries: installer filename `Anima Studio_<version>_x64-setup.exe` + the uninstall entry)

Bump all three atomically with `uv run --no-project python scripts/version.py bump X.Y.Z` (stdlib only, preserves formatting) and verify with `uv run --no-project python scripts/version.py check [--expect X.Y.Z]` (a leading `v` is accepted for tags). `scripts/version.py notes X.Y.Z` prints the `## [X.Y.Z] - date` CHANGELOG section body for GitHub release notes and fails when the section is missing. Bump plus changelog entry land in one commit before building or tagging; CI and the tag-triggered release workflow (build, signing, secrets, publishing) are documented in [docs/release.md](../docs/release.md).

Convention: semver - minor for features, patch for fixes. Build: `powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1` (web frontend with bun, sidecars with cargo when their optional `tools/` sources are present, then `tauri build`); `-PreflightOnly` validates the build inputs and exits 0/1 without building anything; the installer lands in `app/desktop/src-tauri/target/release/bundle/nsis/`. Upgrades install in place (NSIS `currentUser` installs into `%LOCALAPPDATA%\Anima Studio`), which doubles as the app's data root (see `docs/desktop.md`): the installer only overwrites the files it installed, leaving the data subdirs (`datasets/`, `models/`, `logs/`, `venv/`, `EBWebView/`, `config.json`) alone; uninstalling removes the installed files and leaves the non-empty data dir behind. The Tauri `identifier` no longer determines any data location - it is just the app's identity (single-instance, bundle metadata).
