# LoRA Matrix Trainer — Agent Instructions

## Project Overview

Python CLI tool for training Anima character and style LoRA models. Runs kohya-ss training **in-process** (imports `AnimaNetworkTrainer` directly, no subprocess or `accelerate launch`).

## Architecture

- **Entry point**: `scripts/train.py` — unified CLI for character and style training
- **Training engine**: `sd-scripts/anima_train_network.py` (kohya-ss, imported in-process). The `sd-scripts/` submodule is the **MaxKruse/sd-scripts fork** (branch `automagic3`, based on kohya-ss v0.12.3): it vendors `library/automagic3.py` (the Automagic3 optimizer from ostris/ai-toolkit, MIT) and registers it in `library/optimizer.py` (`get_optimizer` branch + `is_self_adaptive_optimizer` dummy-scheduler guard in `get_scheduler_fix`)
- **Core modules**:
  - `scripts/cli_args.py` — argument parser, param parsing
  - `scripts/constants.py` — character/style/concept defaults + concept strategy table (`CONCEPT_STRATEGIES`), model paths, validation limits
  - `scripts/validation.py` — dataset validation (folder structure, image counts, captions; converts non-JPG images to JPG in place) + training plan math: auto step budgets (`calculate_max_steps`, `calculate_concept_steps`), phase plan (`build_training_phases`), checkpoint placement (`relative_keep_points`, `compute_save_interval`)
  - `scripts/coverage_model.py` - pair-coverage model: exact per-pair meet probability for batch composition, min step budget for a coverage target. `plan_for_repeats(num_images, batch_size, repeats, max_steps)` is the single math path from a (repeats, budget) plan to coverage stats; `plan_coverage` derives the auto repeats and delegates
  - `scripts/dataset_toml.py` — generates `dataset.toml` configs for kohya-ss
  - `scripts/bucket_rebalance.py` — detects dominant aspect-ratio buckets and redistributes via cropping
  - `scripts/zip_training_data.py` — archives training images into a backup zip
  - `scripts/training_chart.py` — per-step metrics collector, ASCII terminal chart, PNG chart generation
  - `scripts/util.py` — shared atomic `write_json` (tmp file + rename)
- **Utility scripts**: `dedupe_images.py`, `list_loras.py`, `tag_extractor.py`, `setup_env.py`, `unique_frames.py`, `crop_sweep.py`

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

For single-character LoRAs. Compact rank, two-phase LR schedule: an aggressive identity pass, then a slow low-LR shading/detail pass.

| Parameter | Value |
|-----------|-------|
| network_dim | 8 |
| network_alpha | 1 |
| learning_rate | 0.0002 (phase 1 start; phase 2 runs constant at 1/5 of it = 0.00004) |
| batch_size | 4 |
|max_steps|1000 total (auto from batch_size: bs=4→1000, bs=3→1350, bs=2→2000, bs=1→4000; split 75/25 into phases)|
| optimizer | Automagic3 (self-adapting LR; `--optimizer AdamW8Bit` opts back into the two-phase plan) |
| scheduler | cosine (for AdamW8Bit runs; Automagic3 owns its own LR) |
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
| learning_rate | 0.0001 (phase 1 start; phase 2 runs constant at 1/10 of it = 0.00001) |
| max_steps | 1200 total (auto from batch_size: bs=4→1200, bs=3→1600, bs=2→2000, bs=1→3200; split 50/50 into phases) |

### Concept (`--type concept`)

For concept LoRAs (a pose/composition concept, e.g. `datasets/trap_doms_girl/`). Same defaults as style (dim=16, start LR 0.0001) but **single-phase**: one strategy per run, and the default run **sweeps all three strategies** (one LoRA each, to compare what works). Strategies live in `CONCEPT_STRATEGIES` (constants.py); budgets are bs=4 values scaled with the character budget factors (exposure held constant, `calculate_concept_steps()`):

|Strategy|Budget (bs4)|kohya schedule|
|---|---|---|
|`constant`|400|`constant` @ 0.0001|
|`cosine-floor`|600|`cosine_with_min_lr`, `min_lr_ratio=0.5` (floor at half the start LR)|
|`cosine-restarts`|800|`cosine_with_restarts`, `num_cycles=4`|

The strategy owns the schedule: `--scheduler` is rejected for concept; `--max-steps` only applies to a single `--strategy` run (rejected for a sweep); `--strategy` is rejected for non-concept types. A sweep trains into numbered run dirs - `out/sweep-1/<Name>-Concept-Sweep1`, `out/sweep-2/...-Sweep2`, `out/sweep-3/...-Sweep3` (sweep number = strategy order in `CONCEPT_STRATEGIES`; identity recorded in each run's `training_config.json` under `params.strategy`) - each with its own `.work`, chart and config; a single `--strategy` run stays flat in `out/` like character/style. Re-running a sweep skips strategies whose final model already exists (instead of aborting). The Studio app generalizes this mechanism into user-defined **run plans** (`--run-plan <json>`): any list of per-run overrides (optimizer/scheduler/max_steps/learning_rate/strategy, labels A/B/C...) trains sequentially into `out/run-N/<Name>-<Label>`, completed runs are skipped on re-run, and a one-run plan stays flat like a single run. The CLI concept sweep default is unchanged. Concept names derive with a `-Concept` suffix (`trap_doms_girl` → `TrapDomsGirl-Concept`).

**Two-phase training (character and style)**: the budget is split by `build_training_phases()` (in `scripts/validation.py`) into two sequential in-process kohya runs. Character: phase 1 = 75% of the budget at the starting LR with cosine (lock in identity), phase 2 = 25% constant at LR/5 (slow shading/detail pass). Style: phase 1 = 50% with `cosine_with_min_lr` annealing from the starting LR down to a floor of 1/10 of it, phase 2 = 50% at a constant 1/10 LR. Phase 2 initializes from phase 1's LoRA via `args.network_weights` (kohya's `--network_weights` path, `network.load_weights`), with a fresh optimizer and a fresh schedule over its own steps. `--max-steps` sets the total budget (split 75/25 for character, 50/50 for style); `--lr` sets the phase 1 LR (phase 2 is always 1/5 of it for character, 1/10 for style). Each phase carries its own `"scheduler"` (and style phase 1 a `"min_lr_ratio"`) in the plan; `--scheduler` overrides the per-phase strategy: any non-cosine scheduler is applied verbatim to all phases.

**Automagic3 optimizer (`--optimizer Automagic3`)**: self-adapting LR (vendored from ostris/ai-toolkit, MIT) and the **default optimizer for character/style runs**. The optimizer owns the schedule: character/style runs collapse to a single constant-LR phase over the whole budget (`build_training_phases(optimizer=...)`; both run entries go through `_plan_phases`), and concept runs reject it (strategies own the schedule; enforced in `_check_concept_args` and the plan builder). In the fork, `get_optimizer` registers it with `fused=False` by default (kohya clips grads + skips nan steps between backward and step; the fused backward-hook path bypasses both - opt in via `--optimizer_args fused=True`), and `get_scheduler_fix` returns the dummy scheduler so no LR scheduler overwrites the adapted lr; `_apply_group_votes`/`load_state_dict` mirror the adapted lr onto `param_groups[i]["lr"]` so TensorBoard logs the live value. Covered by `tests/test_automagic3_optimizer.py` (registration, scheduler guard, group-lr mirror, CPU adaptation).

**Auto repeats**: single epoch, `repeats = ceil(max_steps × batch_size / num_images)`, where max_steps is the total budget. A single epoch minimizes reshuffle overhead; pair coverage (each image batched with most others at least once) is driven by total exposure `max_steps × batch_size / num_images`, not the epoch split - at default budgets coverage is complete. Coverage stats are reported by `--validate`, logged at training start, and saved in `training_config.json`. Override with `--repeats`.

**Checkpoints**: saved at 50% and 75% of the TOTAL budget plus the final model. With the 75/25 character split, the phase 1 boundary coincides with the 75% checkpoint: at bs=4 character keeps `{name}-step00000500`, `{name}-step00000750` (= phase 1 final), `{name}-step00001000` and the final model; style (50/50) has its boundary at 50% (`{name}-step00000600` = phase 1 final at bs=4). Kohya's native `save_every_n_steps` does the saving (per-phase stride = GCD of the phase length and its kept points, from `compute_save_interval()`). In multi-phase runs every phase (including the last) trains under a `{name}-phaseN` output name so phase-local step files can never collide with overall-numbered checkpoints; after each phase, non-kept saves are deleted (`_cleanup_extra_checkpoints`), step files are renamed to overall step numbers, and the phase's final model is rolled into the sequence (`_roll_phase_final` - last phase's final becomes `{name}.safetensors`; if the phase end is a kept checkpoint position the step file is already in place, so the redundant phase final is dropped).

**VAE**: image-only 2D Qwen-Image VAE by default (sd-scripts #2382, `library/qwen_image_autoencoder_kl_2d.py`). The official 3D causal Conv3d weights are converted on load (kernel `weight[:, :, -1]`, temporal `time_conv` dropped - 44.6M vs 126.9M params). For single-image inputs the conversion is numerically exact (verified against the real weights: max latent diff 4.6e-6 in float32; in bf16 the diff is pure conv-kernel rounding, mean 1.9e-5). ~2x faster VAE encode and ~1/3 VAE peak VRAM. `--no-qwen-image-vae-2d` restores the 3D VAE (with `vae_chunk_size=64` + `vae_disable_cache=True` tuning, which are no-ops on the 2D VAE). The 2D VAE hard-rejects T>1 inputs - fine here, training only ever encodes 4D image batches.

**Resume**: a phase is complete iff its model file exists in the work dir (phase finals: intermediate phases as `{name}-stepNNNNNNNN`, last phase as `{name}.safetensors`). Completed phases are skipped; the in-flight phase restarts from scratch (kohya state dirs are not saved, `save_state=False`). `job_manifest.json` carries `phase`, `phase_count` and overall `current_step`/`total_steps`.

**Output overwrite protection**: aborts if `{name}.safetensors` already exists at the output path.

**Reproducibility**: writes `training_config.json` artifact after successful training. Contains all effective params (including the `phases` list: steps, learning_rate, init_from_previous per phase), the exact CLI command (`cli_command` field), and training type.

## Studio App (`app/`)

Standalone GUI for the whole workflow: dataset download (Rust downloader sidecar), dataset prep pipeline, training, and live job monitoring. Web UI + JSON API on **127.0.0.1:10200** (port 10000+ = local dev servers); an optional Tauri v2 desktop shell wraps the same backend.

- **Backend** (`app/backend/`, run `uv run --with fastapi --with uvicorn -m app.backend.main` from the repo root):
  - `config.py` - paths (PROJECT_ROOT = repo root; DATASETS_DIR honors `ANIMA_DATASETS_DIR`, defaulting to the repo's `datasets/`; JOBS_DIR, FRONTEND_DIST, BIN_DIR) + host/port
  - `datasets.py` - dataset scan (image/caption/tag counts, LoRAs + chart in `out/`, `downloads/` + `.scratch/` status), image listing, caption read, static file serving with traversal guard. A folder counts as a dataset once it has `img/` or `downloads/` - so a download-only dataset appears in the tab immediately and stays visible through prep/captioning
  - `jobs.py` - job manager: spawns `scripts/train.py` (train jobs) or sidecar processes (download/prep); rings stdout into memory (3000 lines); polls `job_manifest.json` + the **current run's** TensorBoard dir for step/loss/lr (never a latest-file search - the work dir holds timestamped dirs from earlier runs); SSE event queue; cancel (graceful cancel file → 20s grace → `taskkill /F /T` tree kill); `Job.on_finish` callback chains prep stages; the manifest poller stops at finalize, so terminal jobs go quiet (no 1 Hz status flood for the rest of the backend's life); `_finalize` does one last manifest refresh, so fast runs (every phase already complete) still report their runs; `scan_disk_jobs` surfaces runs interrupted by a backend restart as read-only failed/interrupted entries - never as "running" (the shell's close gate minimizes instead of closing while any job reports running)
  - `main.py` - FastAPI app; JSON API under `/api`, built frontend served at `/`. `POST /api/download` auto-chains the prep pipeline on successful download (extract → cluster → materialize → dedupe on `img/`, non-eager preflight) and then opens `datasets/<name>/img/` in the file manager; the `/api/prep` eager preflight accepts stages whose prerequisites are produced by an earlier stage of the same chain (e.g. `materialize` → `dedupe` with `img/` target)
  - `stdio.py` - `force_utf8_stdio()`, called at `main.py` import: the desktop app spawns the backend without a console, so piped stdio falls back to the locale codepage (cp1252) and the CLI layer's ✓/⚠ glyphs raise UnicodeEncodeError (was the validate endpoint's 500); also sets `PYTHONIOENCODING=utf-8` for job children (train/prep) so their piped output survives too
- **API**: `GET /api/datasets[/<name>]` (+`/images`, `/caption`, `/file?p=`, `POST /validate`), `GET /api/defaults` (effective training params for one planned run - type/dataset/batch/strategy/optimizer/max_steps/learning_rate/scheduler; same functions the run uses, incl. the Automagic3 single-phase collapse; the Train page pre-fills and previews every run with it), `POST /api/train` (validation-gated, rejects when a train job already runs - one GPU; accepts an optional `runs[]` plan serialized to `--run-plan` for A/B/C... comparison runs, 400s on plan/flat-field conflicts), `POST /api/download` (rust34-downloader → `datasets/<name>/downloads/`; no caption files by default; on completion the prep chain extract → cluster → materialize → dedupe(`img/`, applied) auto-runs and then `datasets/<name>/img/` opens in the file manager), `POST /api/datasets/<name>/open[?p=]` (open the dataset root or a subfolder in Explorer), `POST /api/prep` (chained stage pipeline, stages auto-advance on success and stop on failure; preflights all stages up front - the post-download chain instead prefights each stage at start, since earlier stages produce its prerequisites), `GET /api/jobs[/<id>[/stream]]` + `POST /api/jobs/<id>/cancel`
- **Frontend** (`app/web/`, Vite + React 19 + TS + Tailwind v4, bun toolchain): pages Datasets / Download / Train / Jobs; dataset detail has image grid + lightbox with captions, trained-LoRA section with the training chart, validation report, and the prep pipeline panel; job view has live log tail + loss and LR sparklines over the SSE stream (the LR curve is the primary feedback for self-adapting optimizers). The Train page is a run-plan editor: an A/B/C... list of runs (per-run optimizer / scheduler / max steps / lr / strategy, each with a live phase-plan preview from /api/defaults) plus named presets persisted in localStorage (key `anima-studio:train-presets`); switching to concept seeds the three strategy runs. The Datasets tab polls every 3s (a dataset appears the moment its `downloads/` or `img/` folder exists) and the dataset detail polls its status + image list every 3s (tracks prep stages landing and the user's own file deletions/captioning outside the app; the lightbox drops itself if its image was deleted). Design tokens ported from the clipmaker dark theme (`index.css`).
  - Verify: `cd app/web && bunx tsc --noEmit && bun run build`; backend lint: `uvx ruff check app/` (pre-existing BLE001/S110 warnings in the job-manager exception paths are accepted); backend job tests: `uv run python -m pytest tests/test_backend_jobs.py tests/test_backend_api_e2e.py` (stubbed train.py, no GPU); desktop-shell E2E: `uv run python tests/e2e_desktop_shell.py` (needs `cargo build --release` in `src-tauri/`; pops the app window for ~30s, kills only processes it started).
- **Sidecar binaries** (`app/bin/`, gitignored; built from the `tools/` submodules): `rust34-downloader.exe` and `rust-image-resizer.exe`. The repos (on E:) are tracked as submodules under `tools/` with local-path URLs; `protocol.file.allow=always` is set in the repo's local git config. Rebuild: `cargo build --release` inside the submodule, copy `target/release/*.exe` to `app/bin/`. The downloader routes MP4s from query results through the `ws-cdn-video` CDN with a trailing `?post_id` (the `api-cdn-mp4` image CDN throttles videos to ~200KB/s vs ~11MB/s on the video CDN - the old query-mode path made video-heavy runs take hours), skips already-downloaded files on re-runs by content name (the `NNNNNNNN_` sequence prefix shifts between runs, so a path-existence check re-downloaded them), and writes `<output>/download_job.json` (live status + downloaded/skipped/failed counts, `completed` on finish - never written in `--dryrun`). A directory is never a valid file-list input: input mode only switches to file mode for an existing *file*, so a bare query that shares its name with a query folder from a previous run still parses as a query.
- **Prep stages** (each stage is a tracked job; see `POST /api/prep` for preflights):
  - `extract` / `cluster` / `materialize` - `scripts/unique_frames.py` (`downloads/` → `.scratch/` → `img/`)
  - `dedupe` - `scripts/dedupe_images.py` on `downloads/` or `img/` (`--apply` optional)
  - `crop` - `scripts/crop_sweep.py` on `img/`
  - `enhance` - `rust-image-resizer` on `img/` with `--codec jpeg --jpeg-quality 8` (JPEG, not the tool's AVIF default - training wants JPG, an AVIF pass would force a second conversion at validate time)
- **Desktop shell** (`app/desktop/`, Tauri v2 under `src-tauri/`): manages the backend through a supervisor in `main.rs`. Startup flow: probe `/api/health` first - if a backend already listens on `:10200` (manual run, or left over from a force-killed instance) the app **adopts** it instead of fighting for the port - quitting then leaves that process alone. Otherwise resolve the runtime root (`ANIMA_ROOT` env → CWD if it holds `scripts/train.py` + `pyproject.toml` + `uv.lock` → **bundled resources** → `C:\Dev\anima-lora-trainer` last-resort fallback for dev machines), require **uv** (PATH scan, then `%USERPROFILE%\.local\bin` / `.cargo\bin`; missing → dedicated page with winget/PowerShell install instructions + Retry, never a crash loop), then spawn the backend, wait for `/api/health` (child exit detected via the shell event stream closing), navigate the window to `http://127.0.0.1:10200`, and watch the child: a crash is respawned with 2/4/8s backoff, up to `MAX_FAILED_STARTS` (3) starts that don't stay healthy ≥30s; after that the webview shows an error page with a **Retry** button (`retry_backend` command, needs `withGlobalTauri: true` in `tauri.conf.json`).
- **Self-contained install**: `tauri.conf.json` bundles the runtime as resources (`scripts/`, `sd-scripts/`, `app/backend/`, `app/web/dist/`, `app/bin/`, `pyproject.toml`, `uv.lock`, placed under the resource dir; resource paths are relative to `src-tauri/`, so the repo root is `../../../`). Bundled root → the shell owns the environment: `uv sync --project <root> --frozen` into `<app data>\venv` (`UV_PROJECT_ENVIRONMENT`) before every start - first run downloads the PyTorch/CUDA stack (~3-4 GB, one-time; setup page streams uv's output live, log at `<app data>\logs\env-setup.log`, 30-minute cap, quit-safe via `SYNC_CHILD` + taskkill) - then `uv run --frozen -m app.backend.main` (frozen: the installed lock is never rewritten). Dev roots (ANIMA_ROOT / CWD / default) keep the old behavior: plain `uv run -m app.backend.main` maintains the repo's own `.venv`. Gotcha: the install dir itself passes the CWD check (bundled resources include all three markers), so an installed app launched from its own dir takes the CWD branch and runs dev-style - `.venv` in the install dir - while the bundled sync path (venv in the data dir) only applies when launched with a different CWD. Both venvs stay inside the unified folder; keeping one canonical venv means matching whichever branch real launches hit. `build.ps1` preflights every resource source before `tauri build`. The 5.4 GB base models are **not** bundled: `scripts/train.py` (`missing_base_models`) fails fast listing the exact absolute paths that are missing - the user must place them per README Model Setup. Each backend generation's stdout/stderr plus supervisor lifecycle markers (start/healthy/exit/respawn) are tee'd to `%LOCALAPPDATA%\Anima Studio\logs\backend-<epoch>-gen<N>.log` (last 10 kept) - the first place to look when the app misbehaves after a training run; nothing else is persisted. Window close **quits** the app (backend torn down via `RunEvent::Exit` → `teardown_child` → `taskkill /F /T`, since a plain kill orphans the Python child holding the port) - unless a job is starting/running, in which case close is refused (`ExitRequested` → `prevent_exit` + **minimize**): the window stays in the taskbar, never in the tray. The tray icon (Show/Quit, left-click restores a minimized window) exists only as the force-quit path while jobs run. Single instance, placeholder start page in `app/desktop/public/index.html`. Build: `bunx @tauri-apps/cli build` (NSIS, per-user install); dev: `cargo run` in `src-tauri/`.

- **Dataset location**: the shell resolves it from the config file `%LOCALAPPDATA%\Anima Studio\config.json` (key `dataset_dir`; relative paths resolve against the config dir) and hands it to the backend as `ANIMA_DATASETS_DIR`; default `%LOCALAPPDATA%\Anima Studio\datasets`. The backend (`config.py`) honors the variable and falls back to the repo's `datasets/` when it is absent (manual runs).
- **App data root**: everything the app writes lives under `%LOCALAPPDATA%\Anima Studio` - the same folder the NSIS installer uses (productName) - so install and user data are unified: `datasets/`, `logs/`, `config.json`, `venv/` (the bundled runtime's environment), `EBWebView/` (WebView2 cache; WebView2 appends its own `EBWebView` level inside the webview's `data_directory`, so the live profile is `EBWebView/EBWebView/`). The shell computes it in `app_data_dir()` (`main.rs`) from `LOCALAPPDATA`; Tauri's identifier-based app data dir (`%LOCALAPPDATA%\xyz.mkruse.anima-studio`) is deliberately unused. The window is therefore created programmatically in `main.rs` (`tauri.conf.json` has `"windows": []`) so its webview can carry an absolute `data_directory`: Tauri otherwise forces the WebView2 cache into the identifier's data dir, and the config only accepts relative paths under `%LOCALAPPDATA%\<window label>`. The base models (`models/`, resolved by `scripts/train.py` relative to the runtime root) also live in that folder for installed builds - place them per README Model Setup.

## App Versioning

The desktop app's version lives in two files that must be bumped together, in one commit, before building:

- `app/desktop/src-tauri/Cargo.toml` - `version` (crate version; `Cargo.lock` follows on the next cargo build)
- `app/desktop/src-tauri/tauri.conf.json` - `version` (what the NSIS bundle carries: installer filename `Anima Studio_<version>_x64-setup.exe` + the uninstall entry)

Convention: semver - minor for features, patch for fixes. Build: `powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1` (web frontend with bun, sidecars with cargo, then `tauri build`); the installer lands in `app/desktop/src-tauri/target/release/bundle/nsis/`. Upgrades install in place (NSIS `currentUser` installs into `%LOCALAPPDATA%\Anima Studio`), which doubles as the app's data root (see App data root above): the installer only overwrites the files it installed, leaving the data subdirs (`datasets/`, `models/`, `logs/`, `venv/`, `EBWebView/`, `config.json`) alone; uninstalling removes the installed files and leaves the non-empty data dir behind. The Tauri `identifier` no longer determines any data location - it is just the app's identity (single-instance, bundle metadata).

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
