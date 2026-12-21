# Roadmap to 1.0

Status: working document. Current release: **0.13.0**. Target: **1.0.0**.

This document is the plan for what Anima Studio needs before it can be called
1.0.0. It is a brainstorm turned into milestones: what 1.0 promises, what is
missing today, the work streams that close the gap, and what is explicitly out
of scope. Checkboxes track completion; update them as work lands.

## 1. What 1.0 means

v1.0 is not "more features". It is the point where the app is complete and
trustworthy for someone who did not build it, on a clean Windows machine.

The promise of 1.0:

> A user on a fresh Windows PC with an NVIDIA GPU and a driver can install the
> app, finish setup (environment, base models), download or import a dataset,
> prep it, validate it, train a LoRA, and find the result - without reading a
> README, editing `config.json`, or opening a terminal.

Consequences of that promise:

- **No hidden repo dependency.** Release builds must not fall back to
  `C:\Dev\anima-lora-trainer` or rely on a pre-existing checkout.
- **No manual file surgery.** Base models, dataset location, defaults and
  presets are handled inside the app. `config.json` becomes an implementation
  detail, not a user-facing file.
- **No irreversible surprises.** Destructive prep stages and deletes are
  confirmed, recoverable where practical, and their disk cost is visible.
- **State survives.** Restarting the app or the backend does not erase job
  history, logs or presets.
- **Supportable.** A user can produce a diagnostics bundle without knowing
  where logs live.
- **Freezable contracts.** After 1.0, the app data layout, `config.json`
  schema, `training_config.json`, preset format and CLI flags are versioned
  contracts: breaking them requires a migration.

## 2. Current baseline (0.10.0)

What already exists, so the milestones only list the gap.

- **Workflow**: Download (Rust sidecar) -> prep stages (extract, cluster,
  materialize, dedupe, crop, enhance) -> validate -> train (Automagic3,
  independent A/B/C run plans) -> live monitoring (SSE logs, loss/LR
  sparklines, cancel). One GPU, one job at a time.
- **Pages**: Datasets, Dataset detail (prep, validation, image grid,
  lightbox caption editor, trained LoRAs), Download, Train (runs, advanced,
  presets, live preview), Jobs. No Settings page and no onboarding flow.
- **Backend**: FastAPI on `127.0.0.1:10200`, routes listed in
  `app/docs/backend.md`. Jobs live in memory; startup reconciles uncovered
  manifests from disk as read-only failed entries.
- **Desktop shell**: Tauri v2, NSIS per-user install, self-contained runtime
  resources (scripts, sd-scripts, backend, web dist, sidecars, uv project
  files), `uv`-managed venv in the data dir, single instance, tray, close gate
  while a job runs, backend crash respawn with backoff.
- **Data root**: `%LOCALAPPDATA%\Anima Studio` holds `datasets/`, `models/`,
  `logs/`, `venv/`, `config.json`, `EBWebView/`. `config.json`
  (`dataset_dir`) is only editable by hand.
- **Base models**: three files under `models/` (diffusion model, text
  encoder, VAE, ~5.4 GB total), downloaded manually from
  `circlestone-labs/Anima` on Hugging Face. `scripts/train.py`
  (`missing_base_models`) fails fast listing the exact paths.
- **Jobs and logs**: backend stdout/stderr tee'd to
  `<data>\logs\backend-<epoch>-gen<N>.log` (last 10 kept) and
  `<data>\logs\env-setup.log`. Job artifacts go to `<repo>/jobs/` (a
  backend constant), not the data root. No per-job log persistence and no
  job history across restarts.
- **Presets**: stored in WebView `localStorage`
  (`anima-studio:train-presets`), lost if the WebView profile is cleared.
- **Sidecars**: `rust34-downloader` and `rust-image-resizer` built from
  private submodules under `tools/`, copied to gitignored `app/bin/`.
- **Release**: `app/desktop/build.ps1` builds frontend, sidecars and the NSIS
  installer locally. No CI, no installer signing, no update check, no
  changelog, no license/NOTICE bundle.
- **Tests**: `pytest` suite in `tests/` (backend, training math, naming
  parity, desktop-shell E2E via a stubbed run), `bun test` for frontend
  helpers, `tsc` and `bun run build`.

## 3. Milestones

Milestones are ordered by user impact. Versions are proposals; bumping
`Cargo.toml` and `tauri.conf.json` together in one commit is required for
each release. Sizes are rough: S = days, M = 1-2 weeks, L = more.

### 0.11 - First-run completeness (L)

> **DONE** - shipped as 0.11.0 (2026-12-20); decisions 4-6 recorded as
> ADRs 0001-0003. Remaining: the two acceptance items below need a
> clean-VM verification pass.

Goal: a fresh install reaches "models ready, environment ready" entirely in
the app.

#### Settings page and settings store

- [x] Define a versioned `config.json` schema (`schema_version` first).
  Keys to support:
  - `dataset_dir` (existing)
  - `models_dir` (optional override; default `<data root>\models`)
  - `download`: `rate_limit`, `max_files`, `default_query_mode` (mirror
    current download defaults: 2400/min, 1000 files)
  - `training`: default `type`, default `batch_size`, default `preset`
  - `ui`: last selected dataset, last active page (optional)
- [x] Backend owns reading/writing settings through `GET /api/settings` and
      `PUT /api/settings` (atomic write, schema validation, reject unknown
      keys or unknown key types with clear 400s). The desktop shell reads the
      same file at startup for `dataset_dir` and env wiring.
- [x] Settings page in the nav: dataset folder picker, models folder, download
      limits, default training type/batch size, About section (app version,
      engine commit, Python, torch/CUDA versions).
- [x] Migration: existing hand-written `config.json` without
      `schema_version` is accepted as version 1; never overwrite keys the app
      does not own.
- [x] Tests: settings round-trip, invalid input, atomic write, shell still
      resolves `dataset_dir` from the same file.

#### First-run checks and onboarding

- [x] Preflight checks surfaced in a first-run panel (and reachable later
      from Settings -> Diagnostics):
  - NVIDIA GPU present and driver version (`nvidia-smi`, fallback warning)
  - free disk space on the data drive (threshold at least ~15 GB for env +
        models; warn below, block only if critically low)
  - `uv` found (existing `find_uv` logic), with the existing install page as
        the fallback
  - WebView2 present (OS check)
  - env synced (venv exists and matches `uv.lock` hash)
  - base models present and size-verified
  - dataset dir writable
- [x] Each check reports ok / warning / blocking with one clear next action.
- [x] Gate training Start on models and env readiness with an inline link
      to the setup action instead of a failure that only shows up in the job
      log.
- [x] First-run flow: on first start (no config, no models) show a setup
      checklist instead of an empty Datasets page. Dismissible, resumable,
      never blocks manual navigation.
- [ ] Acceptance: clean VM, install -> setup checklist all green, no terminal.
      (Deferred to the manual clean-reinstall pass in
      `docs/release-checklist.md`.)

#### Base model manager

- [x] Backend model registry: `GET /api/models` returns the three expected
      files (paths from `scripts/constants.py`), present/missing state, sizes,
      expected sizes/hashes, target directory.
- [x] Fetch from Hugging Face `circlestone-labs/Anima` into the models dir
      with live progress. Proposed approach: `huggingface_hub` as a uv
      dependency, or a small resumable HTTP client if depending on the hub
      client for only three files is undesired. Decide before implementing.
- [x] Progress reporting as a job (reuse job records + SSE): one or both
      files shown per-file with downloaded/total bytes and speed; cancel
      stops cleanly; partial files resume; finished files are verified
      (size first, sha256 from the hub metadata when available; on mismatch
      re-download and report).
- [x] Disk-space preflight before download; failure copy for no network,
      proxy/DNS failure, 404/repo moved, hash mismatch, disk full.
- [x] Models folder resolved to the data root for installed builds (and
      `ANIMA_MODELS_DIR` or equivalent for dev/CLI overrides) so training
      finds what the manager downloaded. `scripts/train.py` keeps its fail-fast
      check and README instructions.
- [x] Manual fallback: users can still place files by hand; Settings shows
      the expected paths and a "re-check" button.
- [x] Tests: mocked hub listing/download (no network in CI), resume logic,
      verification failure, cancel, missing-dir creation.
- [ ] Acceptance: on a clean VM the model download finishes or reports a
      precise, actionable error; training start never fails on missing models
      without the UI saying so first. (Deferred to the manual clean-reinstall
      pass in `docs/release-checklist.md`.)

### 0.12 - Data safety and lifecycle (M)

> **DONE** - shipped as 0.12.0 (2026-12-20); the trash mechanism recorded
> as ADR 0004. Remaining: the acceptance item below needs a manual
> delete/cleanup/restore pass.

Goal: destructive operations are explicit, reversible where practical, and
disk usage is visible.

#### Destructive operations

- [x] Dedupe `--apply` in the app sends deleted duplicates to the Windows
      Recycle Bin (or an in-dataset `.trash/` folder that can be restored)
      instead of unlinking. CLI behavior stays backward compatible; add the
      safe mode as a flag and use it from the backend. Update
      `app/docs/prep.md` and tests.
- [x] Crop sweep: expose the existing originals in `.scratch/fullres/` with
      a "Restore originals" action on the dataset detail page; report where
      originals live before running.
- [x] Data-safety confirmations show counts and bytes before a stage starts
      when it deletes or moves files.
- [x] `DELETE /api/datasets/<name>`: requires the typed dataset name to
      confirm, sends the whole folder to the trash, removes stale job and
      validation references, and lists what will be freed first. Path guard
      via `paths.check_dataset_name` / `dataset_dir`.

#### Storage inventory and cleanup

- [x] Dataset detail shows disk usage per area: `img/`, `downloads/`,
      `out/` (final model, checkpoints), `out/.work/`, `.scratch/`, and total;
      plus free space on the data drive.
- [x] Cleanup actions with explicit confirmation and freed-bytes feedback:
  - delete `downloads/` (after prep)
  - delete `.scratch/`
  - delete checkpoints in `.work/` (keep the final model and
    `training_config.json`)
  - delete `out/.work/` entirely for a finished run
  - "clean all finished work dirs" bulk action
- [x] Never delete the final `.safetensors`, `training_config.json`, or
      validation markers as part of automated cleanup.
- [x] Move `jobs/` artifacts (cancel files, job JSON) out of the repo root
      into `<data root>\jobs\` so installed builds never write into their
      install dir; keep repo-root mode working for dev when the env var is
      absent.
- [x] Tests: trash/restore behavior, cleanup never removes protected files,
      size accounting matches fixture directories, delete route guarded.
- [ ] Acceptance: every delete/move the app performs is either trash-backed,
      confirmed with counts, or derivable from an existing backup; storage
      view matches the filesystem. (Deferred to the manual clean-reinstall
      pass in `docs/release-checklist.md`.)

### 0.13 - Persistent state, history and diagnostics (M)

> **DONE** - shipped as 0.13.0 (2026-12-20). Remaining: the acceptance item
> below needs a restart round-trip and a broken-run diagnostics pass.

Goal: nothing important is lost when the app restarts, and a support request
can be answered with a zip file.

#### Persistent jobs and logs

- [x] Persist a job record per job under `<data root>\jobs\` (metadata,
      status transitions, progress/average series, error tail, log file path)
      and a per-job log file (size-capped, rotated on job start).
- [x] Jobs page history survives backend restarts: show finished, failed,
      cancelled and interrupted jobs from disk with their logs readable;
      interrupted jobs are clearly labelled (reuse `job_scan` behavior).
- [x] Keep the SSE contract unchanged; disk records are the seed for the
      list after restart.
- [x] Retention: keep the last N job records and cap total jobs storage (e.g.
      500 MB) with oldest-first eviction; never evict running jobs.

#### Persistent presets

- [x] Move training presets from `localStorage` to the backend
      (`GET/PUT /api/presets`, stored in `<data root>\presets.json`),
      migrated once from `localStorage` on first load; keep the current
      client validation and drafting behavior.
- [x] Tests for preset CRUD, migration, and invalid preset rejection.

#### Diagnostics

- [x] "Export diagnostics" in Settings/About and on the backend error page:
      writes a zip to the data dir (or offers a download) containing:
  - app version, engine commit (`sd-scripts` revision), uv lock hash
  - OS build, GPU name, driver version, total/free disk, RAM
  - `config.json` with any secrets redacted (currently none, keep the hook)
  - recent backend logs, `env-setup.log` (last 10 each)
  - last N job records and their log tails
  - no datasets, images, captions or model weights
- [x] Job error panel: detect common failures in the error tail and show a
      short hint (CUDA OOM -> lower batch size, disk full -> free space,
      missing model -> Settings, download failure -> retry hint) while
      keeping the raw tail expandable.
- [x] Tests: bundle contents, redaction, size caps, missing files tolerated.
- [ ] Acceptance: after restarting the app mid-history, previous jobs and
      presets are still listed; a fresh install with a broken training run
      produces a diagnostic bundle without the terminal. (Deferred to the
      manual clean-reinstall pass in `docs/release-checklist.md`; the
      automated restart test is green.)

### 0.14 - Release engineering and distribution (L)

> **DONE** - implemented as 0.14.0 (2026-12-20). Remaining for the release:
> the acceptance item below needs a clean public clone build and a tag
> release (unsigned installers are acceptable; no certificate is required).

Goal: 1.0 can be released from a tag, reproducible, and legally
distributable.

- [x] CI (e.g. GitHub Actions) running on PRs: backend ruff + pytest,
      frontend `tsc` + `build` + `bun test`, desktop `cargo test`, and
      `build.ps1` dry-run for resource preflight. (0.14: `.github/workflows/ci.yml`.)
- [x] Release workflow on a version tag:
      - build sidecars and installer (see sidecar decision below)
      - sign the installer (Authenticode; pick the certificate/trusted-signing
        option early, since it has lead time and cost) - optional from 1.0:
        unsigned installers are published by default and users accept the
        SmartScreen warning; signing secrets can be added later
      - publish installer + `SHA256SUMS` + changelog to a GitHub release
      (0.14: `.github/workflows/release.yml` + `app/desktop/sign.ps1` +
      `docs/release.md`; Authenticode PFX via optional secrets; releases
      publish unsigned installers without certificates.)
- [x] Sidecar sourcing decision and execution: either make the `tools/`
      repos public (preferred for a reproducible build), or CI builds them
      with a scoped token and publishes binaries, or the downloader becomes
      an optional component that is disabled gracefully when its binary is
      missing instead of returning a 500. Pick one path, document build
      requirements for contributors. (0.14: optional components -
      `GET /api/capabilities`, 503s with actionable copy, build script
      skips absent private sources.)
- [x] Remove the `C:\Dev\anima-lora-trainer` last-resort runtime root from
      release builds (compile-time gate in `runtime.rs`); installed builds
      must resolve bundled resources or fail with the existing error page.
      (0.14: `runtime.rs` resolves `ANIMA_ROOT` -> CWD unless it is a
      bundled candidate -> bundled resources -> debug-only default; release
      builds compile no default and fail to the error page; tests cover
      install/dev styles; `build.ps1` fails on non-zero tauri exit.)
- [x] Update check: at minimum check the latest GitHub release version from
      the About page and show a link. Auto-update via the Tauri updater plugin
      only if the update signing key and release cadence are committed to;
      otherwise document manual updates through the installer. (0.14:
      `update_check.py` + `GET /api/update-check`, cached 10 min,
      failure-tolerant; Settings -> About check, current/latest, release
      page link via allowlisted `POST /api/open-url`; manual only, no
      auto-updater - ADR 0005; `tests/test_backend_update_check.py`.)
- [x] Changelog (`CHANGELOG.md`, Keep a Changelog style) generated from or
      maintained alongside conventional commits; version bump script or test
      that keeps `Cargo.toml`, `Cargo.lock` and `tauri.conf.json` in sync.
      (0.14: `scripts/version.py` check/bump/notes + `tests/test_version_sync.py`.)
- [x] Licensing: include the MIT license of this repo, the Apache-2.0 notice
      for `sd-scripts`, and the licenses of bundled sidecar binaries in the
      installer/Resources and About page; confirm redistribution rights for
      the sidecars. (0.14: `licenses/` bundle - app MIT, sd-scripts
      Apache-2.0, sidecars MIT first-party works; bundled as resources,
      listed by `GET /api/about` and shown in Settings -> About.)
- [x] Upgrade check: installing 1.0 over 0.10 leaves `datasets/`, `models/`,
      `venv/`, `config.json` and logs intact (covered by the E2E below).
      (0.15: `tests/test_upgrade_compat.py` builds a 0.10-era data root and
      verifies config migration, datasets/markers/models/venv/logs/jobs
      read paths; the real NSIS in-place upgrade remains manual in
      `docs/release-checklist.md`.)
- [ ] Acceptance: clean clone with public access builds everything; tagging
      produces an installer and release notes without manual file
      copying; installed app never references the build machine's checkout.
      (Deferred: the release workflow runs from the pushed tag; signing is
      optional and the 1.0 installer is unsigned by design. See
      `docs/release.md` and `docs/release-checklist.md`.)

### 0.15 - Hardening, quality and UX pass (M)

> **DONE** - shipped as 0.15.0 (2026-12-20). The README user-facing pass is
> part of the 1.0 documentation cut; manual clean-VM and upgrade checks live
> in `docs/release-checklist.md`.

Goal: known failure modes are handled, the test story covers the real user
paths, and rough edges are gone.

#### Hardening and failure cases

- [x] OOM: surface the hint, let the user retry with a lower batch size
      without re-running validation; never leave a job stuck in running.
      (0.15: `/api/jobs/<id>/retry-lower`, training request persisted on
      the job record, spawn/watcher failures terminalize.)
- [x] Disk full mid-download, mid-prep, mid-train: clear error, no corrupt
      state, cleanup hints. (0.15: ENOSPC/winerror 112/text shapes classified
      everywhere; downloader keeps `.part` and the previous verified target;
      validation, crop sweep, unique frames, trash manifests and `write_json`
      write via temp + replace with cleanup; prep CLIs print a disk-full hint.)
- [x] Paths with spaces, non-ASCII characters, and long paths on Windows;
      dataset folder moved externally while the app runs (marker becomes
      stale, UI explains and offers re-validate). (0.15:
      `scripts/validation_marker.py` is the single staleness source shared
      by the scanner and training gate, with moved/changed/invalid/unreadable
      reasons; moved-folder UI notice + Back to datasets; re-validate
      rewrites the marker path; `tests/test_paths.py` covers spaces,
      non-ASCII and >260-char Windows paths with `LongPathsEnabled`.)
- [x] Port `10200` in use: adopted backend vs. foreign listener; never
      silently talk to an unrelated process (show which root it belongs to).
      (0.15: `/api/health` identity payload; shell adopts only matching
      `project_root` + `data_dir`; "already running" page shows both roots;
      foreign listeners get the port-conflict page; close gate ignores them.)
- [x] Cancel during each prep stage and during model download; cancel
      confirmation and cancel cleanup (temp files, partial model files).
      (0.15: job-id cancel files for sidecars + per-kind grace; shared
      `scripts/cancel.py`; per-stage cleanup for extract/cluster/materialize,
      crop sweep rollback, dedupe trash manifest finish; explicit
      model-download cancel removes the current `.part` while errors keep it;
      Jobs page ConfirmDialog; `tests/test_cancel.py` plus stage tests.)
- [x] Restart tests: kill the backend during a job, reopen the app, verify
      history, logs and state. (0.15: `tests/test_backend_restart.py` kills the
      real backend process mid-training on isolated temp dirs and verifies the
      interrupted job, persisted log/record, presets, settings, validated
      dataset and a new completed job; `load_records` rewrites non-terminal
      records as terminal failed.)
- [x] SSE reconnect and replay under dropped connections; large log volume
      without starving the UI. (0.15: `tests/test_backend_sse.py` covers
      `Last-Event-ID`/`?after=` replay, done, 2000-line volume and ring caps;
      Jobs reconnects with bounded backoff via `lib/jobStream.ts` +
      `lib/useJobStream.ts` and batches logs every 50ms with a 2000-line cap.)

#### Testing and performance

- [x] Clean-VM E2E script (or documented manual release checklist) covering
      install -> env -> models -> import/prep -> validate -> tiny training
      run -> result -> diagnostics export. GPU-dependent steps can be a
      manual checklist on a release machine; the rest automated.
      (0.15: `docs/release-checklist.md` manual clean-VM checklist +
      `tests/test_clean_vm_workflow.py` automated non-GPU happy path;
      GPU/installer/env-sync steps are manual with an automated test map.)
- [x] Upgrade test 0.10.0 -> 1.0.0 preserving data.
      (0.15: `tests/test_upgrade_compat.py` + Rust resolver test; real NSIS
      upgrade is manual in the release checklist.)
- [x] Performance: dataset grid and polling with 1,000+ images; dataset scan
      and validation timing; Jobs page with many rows. (0.15:
      `scan_dataset` walks `img/` once and passes the precomputed fingerprint
      to `validation_state`; `validate_dataset` reuses tag coverage; the
      coverage model skips zero-coefficient ranges with identical values;
      `GET /api/jobs?include_curves=false` (default true) is used by the list
      poll, shrinking 200 x 400-point history from ~3.5 MB to ~71 KB;
      ImageGrid renders 120-tile pages with Show more and resets on
      filter/name change; Jobs renders 50-row pages extended to include the
      open job; `tests/test_performance.py`, `lib/grid.test.ts`.)
- [x] Backend API tests for every new route (settings, models, presets,
      delete dataset, diagnostics, jobs history) and for destructive ops.
      (0.15: `tests/test_api_route_coverage.py` pins an inventory of all 38
      `/api` routes to covering tests; missing file/open/cancel/models/health
      route tests were added; destructive ops stay covered.)
- [x] Frontend `bun test` coverage for new pure helpers; lightbox, dialogs
      and settings form keyboard/focus behavior. (0.15: happy-dom +
      Testing Library harness preloaded by `bunfig.toml`/`src/test/setup.ts`;
      component/page tests for ConfirmDialog, Lightbox, Settings, Train,
      Download, PrepPanel, fields/Feedback and CSS/contrast helpers.)

#### UX polish

- [x] Audit every empty state, error box and confirmation dialog for
      consistent wording and the shared component classes. (0.15: shared
      `LoadingState` replaces ad-hoc loading text, `Notice` warning class is
      shared, and every confirmation uses `ConfirmDialog` - no native
      confirmation prompts remain.)
- [x] Dataset cards show image count, validation state, last activity.
      (0.15: `scan_dataset` adds `last_activity` from the single `img/` walk
      plus downloads/out/.scratch/root mtimes; the cards render it via
      `lib/time.ts` `formatRelativeTime` in a `<time>` with full datetime
      title; `tests/test_backend_datasets.py`, `lib/time.test.ts`.)
- [x] Job rows show stage, elapsed and failure reason without expanding;
      progress visibility during model download and long prep stages.
      (0.15: `job_progress.py` parses `[models]` progress lines into
      `Job.progress` (view, record, SSE snapshots); Jobs rows use
      `jobStageLabel`/`jobFailureReason`/`jobProgress`, with numeric progress
      for model download and train and a reduced-motion-safe indeterminate
      bar for other active jobs; `tests/test_job_progress.py`,
      `tests/test_backend_jobs.py`, `lib/jobs.test.ts`.)
- [x] Accessibility pass: labels for form controls, focus order in dialogs,
      contrast of the color tokens, reduced-motion safe animations. (0.15:
      `useId` + `htmlFor` fields/SelectField, aria-labels on remaining
      controls, Cancel-focused trapped dialogs with focus restore, a token
      contrast test (all text tokens >= 4.5:1, no token changes needed),
      global reduced-motion CSS and base focus-visible outlines.)
- [x] In `README.md`: user-facing install/requirements/how to get help
      (no file layout or design rationale). Update `app/AGENTS.md` and
      `app/docs/*` for every new module, route and invariant. (1.0 docs cut:
      README rewritten; `docs/contracts.md` adds `schema_version: 1` to
      presets, job records, `training_config.json` and `job_manifest.json`;
      `docs/known-limitations.md`, `tests/test_contracts_docs.py`; training
      jobs now receive the settings-resolved `ANIMA_MODELS_DIR`.)

### 1.0.0 - Cut

Release checklist:

- [x] All 0.11-0.15 items complete or explicitly deferred with an entry in
      "Known limitations". (All code, test, CI and documentation items are
      complete; the manual clean-reinstall acceptance passes are deferred to
      `docs/release-checklist.md` and listed in
      `docs/known-limitations.md`.)
- [ ] Clean-VM E2E passes; upgrade test passes; all test suites green.
      (Automated suites and the 0.10 upgrade compatibility test are green;
      the manual clean-VM and in-place upgrade pass awaits the RC reinstall
      using `docs/release-checklist.md`.)
- [ ] Installer verified on a fresh machine (SmartScreen warning expected
      for the unsigned 1.0 installer, first-run env setup, tray, close gate,
      uninstall leaving data behind). (Pending the clean-reinstall pass on
      the fresh machine; no signing certificate is required. Optional
      signing can be enabled later with the PFX secrets.)
- [x] Contracts frozen and documented: app data layout, `config.json`
      schema, `training_config.json`, preset format, CLI flags, job artifact
      schema. Any future change gets a migration path. (`docs/contracts.md`
      + `schema_version: 1` on config, presets, job records,
      `training_config.json` and `job_manifest.json`; legacy files still
      load; `tests/test_contracts_docs.py`.)
- [x] Changelog and "What is new in 1.0" written; known limitations listed.
      (`CHANGELOG.md`, `docs/whats-new-1.0.md`,
      `docs/known-limitations.md`.)
- [ ] Version bumped to 1.0.0 in `Cargo.toml`, `Cargo.lock` and
      `tauri.conf.json` in one commit; tag created from the release build.
      (Version bumped in one commit; local 1.0.0 RC installer built. The
      local `v1.0.0` tag and the release workflow run are deferred until
      after the clean-reinstall sign-off.)
- [x] License/NOTICE bundle present in the installer. (`licenses/` is
      bundled and verified in the built RC installer resources.)

## 4. Out of scope for 1.0

Explicit non-goals, so scope does not creep:

- Multi-GPU, parallel jobs, or a job queue beyond the existing sequential
  run plans. One GPU, one job at a time stays.
- Optimizer, scheduler or strategy UI. Automagic3 only stays.
- Linux/macOS builds (unless the Windows-only decision below is reversed,
  which would be a much larger release).
- Image generation / LoRA preview / inference in the app. A separate consumer
  owns that; 1.0 ships training and result management.
- Cloud training, dataset sharing or hosting, new download sources.
- Captioning (stays with external tools) and model merging.
- Telemetry or crash upload by default. Diagnostics stay local and
  user-triggered.
- Training resume from checkpoints (restart-from-scratch behavior is
  documented and stays).
- Public server mode; the backend remains localhost-only.

## 5. Open decisions

Decide these before the milestone that needs them; record each outcome in a
short ADR under `docs/` (or a section here).

1. ~~**Windows-only for 1.0?**~~ - decided in 0.14: yes, Windows 10/11 x64
   only; Linux and macOS are explicitly not supported for the app in 1.0.
   See [ADR 0005](adr/0005-release-scope-and-decisions.md).
2. ~~**Downloader component**~~ - decided in 0.14: sidecars stay optional
   components (the `tools/` repos stay private); release builds bundle them
   when their sources are present, clean public clones build without them
   and download/enhance disable gracefully. Both are first-party MIT works
   of the project owner; `licenses/SIDECARS_LICENSE.txt` confirms
   redistribution rights. See [ADR 0005](adr/0005-release-scope-and-decisions.md).
3. ~~**Update mechanism**~~ - decided in 0.14: manual "update available"
   notice only - About checks the latest GitHub release and links to its
   release page; no Tauri auto-updater for 1.0. See
   [ADR 0005](adr/0005-release-scope-and-decisions.md).
4. ~~**Config ownership**~~ - decided in 0.11: backend is the single writer
   of a versioned `config.json`, shell reads it read-only at startup;
   `dataset_dir` changes need a restart, `models_dir` does not. See
   [ADR 0001](adr/0001-config-ownership.md).
5. ~~**Model download implementation**~~ - decided in 0.11: small direct
   downloader as a job (exact progress/resume/cancel semantics, one
   injectable HTTP layer for network-free tests); sizes/hashes come from
   the hub API, never hardcoded. See [ADR 0002](adr/0002-model-download-implementation.md).
6. ~~**Model storage**~~ - decided in 0.11: one default (`<data root>\models`
   installed, `<repo>\models` dev) plus the `models_dir` setting and
   `ANIMA_MODELS_DIR` override. See [ADR 0003](adr/0003-model-storage.md).
7. ~~**Frozen contract set at 1.0**~~ - decided in 0.14: freeze both the app
   contracts and the CLI plus `training_config.json` reproducibility
   contract at 1.0; breaking changes require a migration or deprecation
   window. See [ADR 0005](adr/0005-release-scope-and-decisions.md).

## 6. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Unsigned installer triggers SmartScreen | Users abort at install | Accepted for 1.0: unsigned installers ship with the SmartScreen warning; signing is optional via PFX secrets if procurement happens later |
| Private sidecar submodules block CI and third-party builds | Cannot release from a clean environment | Pick the sidecar decision early (0.14), publish binaries or make the component optional |
| First-run downloads (uv, torch, models) fail on slow or flaky networks | Users never reach training | Resumable downloads, clear errors, retry without data loss, progress visible |
| Hugging Face repo layout or access changes | Model manager breaks | Size/hash checks, manual-placement fallback, precise error messages |
| Destructive prep stages lose user images | Trust damage | Trash-backed deletes, restore path, confirmations with counts |
| Scope creep delays 1.0 forever | Never ships | Freeze feature scope after 0.13; later ideas go to the post-1.0 backlog |
| Data created by 0.10 users breaks under 1.0 | Lost datasets/jobs/config | Explicit migration for `config.json`, jobs dir and presets; upgrade E2E |

## 7. Post-1.0 backlog (ideas only, not commitments)

- LoRA result browser with metadata editing, tags preview and export presets.
- Training run comparison view (A/B/C config diffs and curve overlays).
- Preset import/export as files.
- Optional Linux/macOS support.
- In-app caption editing tools beyond the existing lightbox.
- Multiple download sources behind the same sidecar contract.

## 8. Tracking

- Check items as they land in the same PR/commit that completes them.
- Every milestone release bumps the app version (see `app/AGENTS.md`,
  "App Versioning") and adds a changelog entry.
- Update `app/AGENTS.md` and the focused docs when a milestone adds routes,
  modules or invariants; this file tracks scope, not design rationale.
