# Anima Studio 1.0 contracts

Status: frozen for 1.0. This is the reference for data, CLI and API
contracts that users, saved commands and integrations rely on. Module
sources and the focused docs are linked per section; the narrative backend
reference is [app/docs/backend.md](../app/docs/backend.md). User-facing
limits are in [known-limitations.md](known-limitations.md).

## 1. Versioning and compatibility policy

The app version is semver, stored in three files that must agree
(`app/desktop/src-tauri/Cargo.toml`, `Cargo.lock` for `anima-studio`, and
`tauri.conf.json`) and checked by [scripts/version.py](../scripts/version.py),
[tests/test_version_sync.py](../tests/test_version_sync.py) and
[release.md](release.md). Minor releases add features, patches fix bugs,
majors may break contracts.

Frozen artifacts carry their own `schema_version`, currently 1 for all of
them: `config.json`, `presets.json`, persisted job records,
`training_config.json` and `job_manifest.json` (constants and tests in
section 8). CLI flags, the backend API/SSE shapes and the validation marker
have no version field; flags and API shapes follow the semver rule, and
the validation marker's `dataset` + `fingerprint` pair is its staleness
contract.

Compatibility rules:

- Adding a field is allowed without a schema bump. Readers ignore unknown
  fields (config, presets, job records, manifests) and tolerate missing
  fields with the documented defaults or `null` (for example old job
  records without `request`/`progress`).
- A breaking change needs a `schema_version` bump plus a read-time
  migration, or a documented deprecation window. Existing data and saved
  `cli_command` values must keep working or be migrated automatically.
- Unknown keys in `config.json` are preserved on every write, and the
  interrupted job-record rewrite preserves unknown fields too. `presets.json`
  and the training artifacts are regenerated whole, so readers ignore extras.
- API request bodies are strict (`extra="forbid"` in most schemas): unknown keys are 422s, not silently dropped. Responses are additive.
- CLI flags are additive. Removing or renaming a flag needs a deprecation window; the flags and defaults below are the 1.0 contract.

## 2. App data layout

The installed app lives in `%LOCALAPPDATA%\Anima Studio` (per-user NSIS
install) and that same folder is the data root. The installer overwrites
only the files it installed; uninstalling removes installed files and
leaves the non-empty data folder behind ([app/docs/desktop.md](../app/docs/desktop.md)).

Data root contents:

| Path | Contents |
| --- | --- |
| `datasets/` | Datasets root (default; configurable by `dataset_dir` in settings). Holds one folder per dataset and a root `.trash/` for deleted datasets. |
| `models/` | Base models when `models_dir` is unset: `diffusion_model/`, `text_encoder/`, `vae/` (see [model storage](adr/0003-model-storage.md)). |
| `logs/` | `backend-<epoch>-gen<N>.log` (supervisor tee, last 10 kept) and `env-setup.log` (uv sync output, 30-minute cap). |
| `venv/` | Installed-build Python environment plus `.anima-sync-stamp` (sha256 of the bundled `uv.lock`). |
| `jobs/` | `<job-id>.json` records, `logs/<job-id>.log`, and `*.cancel` cancel files. Also holds stale legacy `job-*.json` artifacts until startup sweeps them. |
| `config.json` | Settings store (section 3). |
| `presets.json` | Training presets (section 4). |
| `diagnostics/` | `diagnostics-<YYYYmmdd-HHMMSS>.zip` support bundles. |
| `EBWebView/` | WebView2 cache; the live profile is `EBWebView/EBWebView/`. |

Installed vs dev checkout and environment variables:

- Installed build: runtime root is the bundled resource root under the
  install folder (`scripts/`, `sd-scripts/`, `app/backend/`,
  `app/web/dist/`, `app/bin/`, `licenses/`, `pyproject.toml`, `uv.lock`);
  the shell runs `uv sync --project <root> --frozen` into
  `<data root>\venv` and then `uv run --frozen -m app.backend.main`.
  Dev checkout (`ANIMA_ROOT` or CWD holding `scripts/train.py` +
  `pyproject.toml` + `uv.lock`, not a bundled candidate): plain `uv run`
  maintains the repo's own `.venv` and the repo's `models/`, `datasets/`
  and `jobs/` are the manual-run defaults.
- `ANIMA_ROOT`: explicit runtime root override (dev).
- `ANIMA_DATA_DIR`: app data root passed by the shell to the backend and
  inherited by jobs. Selects the jobs dir, the `config.json`/`presets.json`
  location and the `<ANIMA_DATA_DIR>/models` fallback.
- `ANIMA_DATASETS_DIR`: datasets root, resolved by the shell from
  `config.json` and fixed at backend startup.
- `ANIMA_MODELS_DIR`: models directory override, highest precedence in
  `config.models_dir()`; the shell does not set it globally, the backend
  hands the resolved path to each training job.
- `ANIMA_CONFIG`: explicit `config.json` path (tests/special setups).
- `ANIMA_APP_VERSION`: app version injected by the shell for `/api/health`,
  `/api/about` and diagnostics.
- `UV_PROJECT_ENVIRONMENT`: venv the installed shell uses (and preflight
  checks); dev falls back to `<repo>/.venv`.
- `ANIMA_STUDIO_JOB_ID`: set by the job manager on every job child; the
  child uses it for `<jobs>/<job-id>.cancel` and records it as
  `studio_job_id` in `job_manifest.json`.
- `RULE34_API_KEY` / `RULE34_USER_ID`: passed only to the dataset download
  child by `POST /api/download` (from settings), never in its command line
  or persisted job record. The downloader also accepts them from the
  environment or `--api-key` / `--user-id` for standalone CLI use.

Dataset folder layout:

| Path | Contents |
| --- | --- |
| `img/` | Training images and matching `.txt` captions; optional `.tags` files. Immediate subfolders are training subsets. |
| `downloads/` | Downloader output plus `download_job.json` (live status). |
| `out/` | Results: `<Name>.safetensors` final models, `<Name>_training_chart.png`, `<Name>_training_config.json` and `training_config.json`, `.validation.json`, and `.work/`. |
| `out/.work/` | Work dir for a training job: `dataset.toml`, `job_manifest.json`, `.tb_logs/phase1/`, `training-data.zip`, checkpoints `<Name>-step<8 digits>.safetensors` (50%, 75%, 100% of the budget), and the work-dir final model. All stages of a stage plan share this one work dir; earlier stage LoRAs are saved as `<Name>_stage1.safetensors`, `<Name>_stage2.safetensors`, ..., and the final stage model as `<Name>.safetensors` |
| `.scratch/` | `unique_frames`: `frames/`, `index.csv`, `survivors.csv`, `manifest.csv`, `contact_sheet.png`. `crop_sweep`: `crops.csv`, `fullres/` (originals), `dropped/`. |
| `.trash/` | Restorable `batch-<YYYYmmdd-HHMMSS>-<hex6>/` folders with `manifest.json` (section 6). |

Optional sidecar binaries live in `app/bin/`: `rust34-downloader.exe`
(`download`) and `rust-image-resizer.exe` (`enhance`), built from the
private `tools/` submodules. A build without them answers 503 for those
features ([app/docs/sidecars.md](../app/docs/sidecars.md)). `licenses/`
holds `ANIMA_STUDIO_LICENSE.txt` (MIT), `SD_SCRIPTS_LICENSE.txt`
(Apache-2.0) and `SIDECARS_LICENSE.txt` (MIT), bundled with the installer
([licenses/README.md](../licenses/README.md)).

## 3. config.json (schema_version 1)

Source: [app/backend/settings.py](../app/backend/settings.py),
[app/backend/config.py](../app/backend/config.py),
[app/backend/routers/settings_api.py](../app/backend/routers/settings_api.py),
[ADR 0001](adr/0001-config-ownership.md).

Location order: `ANIMA_CONFIG` > `ANIMA_DATA_DIR/config.json` >
`%LOCALAPPDATA%\Anima Studio\config.json` > no writable location (GET
returns defaults, PUT answers 400). A hand-written file without
`schema_version` is read as version 1; a newer integer version is preserved
on save, and a missing/malformed version is written as 1.

Owned keys and defaults (`settings.DEFAULTS`):

| Key | Type | Default | Validation |
| --- | --- | --- | --- |
| `dataset_dir` | string or null | `null` | PUT: non-empty string; relative resolves against the config dir; change needs restart |
| `models_dir` | string or null | `null` | PUT: non-empty string; relative resolves against the config dir; applies immediately |
| `download.rate_limit` | integer | `60` | >= 1; rule34.xxx API keys are limited to 60 requests per 60 seconds, so the default 60/min with 6 headroom loads 54/min |
| `download.max_files` | integer | `1000` | >= 1 |
| `download.default_query_mode` | string | `"auto"` | one of `auto`, `user`, `query`, `file` |
| `download.rule34_api_key` | string or null | `null` | null or 16-256 ASCII letters/digits (trimmed; empty clears; stored in `config.json`, redacted from diagnostics) |
| `download.rule34_user_id` | string or null | `null` | null or 1-20 ASCII digits (trimmed; empty clears) |
| `training.default_type` | string | `"character"` | one of `character`, `style`, `concept` |
| `training.default_batch_size` | integer | `4` | >= 1 |
| `training.default_preset` | string or null | `null` | non-empty string (trimmed) or null |
| `training.default_steps_character` | integer | `1000` | >= 1; bs=4 step budget, scaled for other batch sizes and clamped to 600-2000 |
| `training.default_steps_style` | integer | `1600` | >= 1; bs=4 step budget, scaled for other batch sizes and clamped to 600-2000 |
| `training.default_steps_concept` | integer | `1000` | >= 1; bs=4 step budget, scaled for other batch sizes and clamped to 600-2000 |
| `ui.last_dataset` | string or null | `null` | string or null |
| `ui.last_page` | string or null | `null` | string or null |

API: `GET /api/settings` answers `{"schema_version", "settings",
"resolved": {"dataset_dir", "models_dir"}, "config_path",
"config_exists", "config_error"}`. `PUT /api/settings` takes a partial
object of owned keys only; unknown top-level or nested keys and wrong types
are 400s, sections must be objects, and `dataset_dir`/`models_dir` cannot be
null in a PUT. It merges section patches, writes atomically, preserves keys
the app does not own (including unknown keys inside sections), creates the
owned directories, and returns the GET view plus
`"restart_required": ["dataset_dir"]` only when `dataset_dir` changed.
Changing `dataset_dir` needs an app restart (the datasets root is fixed at
startup); `models_dir` re-resolves per call. The backend is the single
writer at runtime; the desktop shell reads the file read-only at startup.
Env overrides win over stored values as listed in section 2.

## 4. presets.json (schema_version 1)

Source: [app/backend/presets.py](../app/backend/presets.py),
[app/backend/schemas.py](../app/backend/schemas.py),
[app/backend/routers/presets_api.py](../app/backend/routers/presets_api.py).

Location: next to `config.json` (settings config base); a dev run with no
config location uses `<repo>/presets.json`. File shape:

    {"schema_version": 1, "presets": [Preset, ...]}

`Preset` is `{"name": string, "type": "character" | "style" | "concept",
"advanced": object, "stages": [object, ...]}`. The API GET/PUT shape is only
`{"presets": [...]}`; `schema_version` is not exposed through the API.
Validation: `name` 1-128 characters and unique (duplicates and blank names
are 400s), `type` is the literal choice, `advanced` is a dict, `stages` is a
list of dicts, and unknown top-level or preset keys are 422s (schemas use
`extra="forbid"`). PUT replaces the whole list and writes atomically.
Reading tolerates a missing/corrupt file (empty list), a file without
`schema_version` (treated as version 1) and unknown extra fields (ignored).

The frontend no longer exposes presets or reads the old localStorage stash
`anima-studio:train-presets`; the backend route and file contract remain
available for compatibility. The working draft stays in localStorage
(`anima-studio:train-draft`). Details: [app/docs/frontend.md](../app/docs/frontend.md).

## 5. training_config.json, job_manifest.json and validation marker

Source: [scripts/train.py](../scripts/train.py),
[scripts/validation.py](../scripts/validation.py),
[scripts/validation_marker.py](../scripts/validation_marker.py),
[tests/test_train_phase_wiring.py](../tests/test_train_phase_wiring.py).

`training_config.json` is written after a successful training job as
`out/<Name>_training_config.json` and, for compatibility, as
`out/training_config.json` (same content; one config per job, including a
multi-stage chain). Top-level fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | integer | `1` (`TRAINING_CONFIG_SCHEMA_VERSION`) |
| `lora_name` | string | Output model stem |
| `training_type` | string | `character`, `style` or `concept` |
| `training_images` | string | Absolute `img/` path the run used |
| `output_dir` | string | Directory the result was written to |
| `cli_command` | string | Exact command reconstructed from `sys.argv` (path separators normalized to `/`, space arguments double-quoted) - the reproducibility field |
| `training_completed_at` | string | Local `YYYY-MM-DD HH:MM:SS` |
| `params` | object | Effective parameters (below) |

`params` fields: `training_type`, `network_dim`, `network_alpha`,
`learning_rate`, `batch_size`, `max_steps` (total budget across all stages),
`max_steps_auto` (bool), `phases` (one entry per stage: `{steps,
learning_rate, optimizer, scheduler, lr_warmup_steps, lr_decay_steps,
lr_scheduler_num_cycles, lr_scheduler_power, lr_scheduler_timescale,
lr_scheduler_min_lr_ratio, init_from_previous}`, where `steps` is that stage's
extra steps, `learning_rate` its configured rate, and `init_from_previous` is
true after the first stage), `optimizer` (`Automagic3`, `Automagic5`, `AdamW`
or `AdamW8bit`), `scheduler`, `resolution`, `compile`, `mixed_precision`,
`timestep_sampling`, `gradient_checkpointing`, `cache_latents`,
`qwen_image_vae_2d`, `cache_text_encoder`, `caption_tag_dropout_rate`,
`keep_tokens`, `repeats`, `repeats_auto`, `coverage_pair_meet_probability`,
`coverage_expected_partners_seen`, `coverage_min_steps_for_95pct` (nullable),
`rebalance_buckets`, `bucket_dominance_threshold`,
`bucket_rebalance_max_aug`, `bucket_rebalance_seed`.

Outputs and naming: a single-stage job writes `out/<Name>.safetensors`,
`out/<Name>_training_chart.png` and the configs; checkpoints kept are at
50%, 75% and 100% of the total budget in the work dir, and the final stage
model is copied from the work dir to `out/`. A stage plan trains one LoRA
continuously through all stages (weights always carry over; optimizer state
carries over while the optimizer type is unchanged and starts fresh when it
changes):
earlier stages save `out/<Name>_stageN.safetensors` (1-based N), and the final
stage saves `out/<Name>.safetensors`; every completed stage output is copied
to `out/` even when a later stage fails. The job aborts if its final stage
output already exists (exit 1). An incomplete job restarts from scratch
(`save_state=False`; no checkpoint resume). Auto repeats:
`ceil(max_steps * batch_size / num_images)` with `max_steps` the total; auto
steps scale from the bs=4 defaults by `{4: 1.0, 3: 1.35, 2: 2.0, 1: 4.0}`
(unknown batch sizes use 1.0) and clamp to 600-2000 (`AUTO_STEPS_MIN` /
`AUTO_STEPS_MAX`); manual step values are not clamped. Full training-type
defaults are in the root [AGENTS.md](../AGENTS.md).

`job_manifest.json` (written by `scripts/train.py` in the work dir at start,
every 20 steps and in the final block; `schema_version: 1`):

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | integer | `1` (`JOB_MANIFEST_SCHEMA_VERSION`) |
| `jobId` | string | LoRA or run name |
| `studio_job_id` | string or null | `ANIMA_STUDIO_JOB_ID` when started by the app |
| `status` | string | `running`, `completed`, `failed` or `cancelled` |
| `params` | object | Training params (all params except `output_dir`) |
| `output_dir` | string | Work dir |
| `phase` | integer | Active stage index (0-based; `0` for a single-stage job) |
| `phase_count` | integer | Stage count (`1` for a single-stage job) |
| `current_step` | integer | Latest reported step |
| `total_steps` | integer | Budget |
| `avg_loss` | number or null | Latest average loss |
| `exit_code` | integer | Terminal exit code (`-1` on cancel) |
| `error` | string | Present on failure |

The validation marker lives at `out/.validation.json` (no `schema_version`;
earlier markers without `fingerprint`/`dataset` are invalid):

| Field | Type | Meaning |
| --- | --- | --- |
| `dataset` | string | Resolved abs POSIX path of the dataset `img/` |
| `fingerprint` | string | sha256 over sorted `(relative path, size, mtime_ns)` entries under `img/` |
| `validated_at` | string | Local `YYYY-MM-DD HH:MM:SS` |
| `total_images`, `total_captions` | integer | Counts |
| `tags_count` | integer | Images with a `.tags` file |
| `tags_covered` | bool | `.tags` coverage threshold met |
| `num_subsets` | integer | Number of subsets |
| `subsets` | list | `{folder, images, captions}`; `folder` is `.` or a relative subfolder |
| `params` | object | `{max_steps, batch_size}` used for the auto budget |
| `warnings` | list of string | Non-blocking validation warnings |

Staleness states from `validation_state` (order of evaluation): `missing`
(no marker; not stale, not valid), `unreadable` (IO/JSON error), `invalid`
(non-object or missing/blank `dataset`/`fingerprint`, including legacy
markers), `moved` (resolved `img` path differs after case-insensitive
Windows/POSIX normalization), `changed` (fingerprint differs), otherwise
valid. Only `valid` passes `check_validation` and `POST /api/train`;
re-validating rewrites the marker and clears staleness.

## 6. Job artifacts and streaming

Source: [app/backend/job_records.py](../app/backend/job_records.py),
[app/backend/job_runtime.py](../app/backend/job_runtime.py),
[app/backend/job_logs.py](../app/backend/job_logs.py),
[app/backend/jobs.py](../app/backend/jobs.py),
[app/backend/routers/jobs_api.py](../app/backend/routers/jobs_api.py),
[app/backend/job_scan.py](../app/backend/job_scan.py).

Persisted record at `<jobs>/<job-id>.json` (`schema_version: 1`):

| Field | Type | Notes |
| --- | --- | --- |
| `schema_version` | integer | `1` |
| `id` | string | `train-<8hex>`, `prep-<8hex>`, `download-<8hex>`, `models-<8hex>` (disk-rebuilt ids start `disk-` and are not persisted) |
| `kind` | string | `train`, `prep`, `download` or `models` |
| `label` | string | Display label; interrupting adds `(interrupted)` |
| `dataset` | string | Dataset name, or `""` for models |
| `training_type` | string | Training type or `""` |
| `lora_names` | list of string | Cancel-file stems for training (the base name); `[]` otherwise |
| `command` | list of string | Full argv |
| `request` | object or null | Saved `TrainRequest` (training only) |
| `progress` | object or null | Model download progress `{label, done_bytes, total_bytes, speed_bytes_per_s, percent}` |
| `status` | string | `starting`, `running`, `completed`, `failed` or `cancelled` |
| `started_at`, `finished_at` | epoch seconds / null | `finished_at` is set after the terminal publish |
| `transitions` | list of `[status, epoch]` | Starts with `starting`; interruption appends `interrupted` |
| `runs` | list of object | Manifest runs: `{name, status, phase, phase_count, step, total, avg_loss, updated, work_dir}` |
| `loss`, `lr` | list of `[step, value]` | Final curves |
| `exit_code` | integer or null | Process exit code |
| `error` | string or null | Failure tail (last 5 lines) or explicit message |
| `chain` | object or null | `{id, stages, index, error}` for prep chains |
| `log_file` | string or null | `logs/<job-id>.log` |

Lifecycle: one GPU / one training at a time; models downloads are one at a
time. A terminal job publishes its status and terminal snapshot before
`finished_at` is set. Records are written at spawn and finalize. At
startup, non-terminal records become interrupted failures (same timestamp
on later restarts; the on-disk record is rewritten with `status: "failed"`,
`finished_at`, interrupted error/label/transition, preserved `request` and
`log_file`, preserved unknown fields, and `schema_version` kept or set to
1). The manifest scan adds read-only entries only for runs the records do
not cover. Every streamed line is tee'd to `<jobs>/logs/<job-id>.log`, capped
at 8 MB with the tail preserved (oldest half dropped at a line boundary
behind `[... earlier output truncated ...]`). Retention: 200 records and
500 MB total jobs dir, oldest evicted first with their logs; live jobs are
protected, cancel files are never touched, and orphan logs are only evicted
as a last resort for the size cap.

Cancel files: training writes `<lora-name>.cancel` for the base output
(all stages run under that one name); prep, dataset download and
base-model jobs write `<job-id>.cancel` (children see `ANIMA_STUDIO_JOB_ID`).
The watcher waits 20s for cooperative Python children and at most 2s for
the Rust sidecars, then tree-kills. Cancel returns false for terminal and
disk jobs; manual CLI runs never cancel. The trainer removes its cancel
file when it finishes and clears a stale one at start; `scripts/train.py`
and `scripts/cancel.py` resolve the jobs dir as `ANIMA_DATA_DIR/jobs` else
`<repo>/jobs`.

SSE (`GET /api/jobs/{job_id}/stream`): events are `id: <seq>` plus
`data: <json>`; shapes are `{"seq", "type": "log", "line"}`,
`{"seq", "type": "status", "view"}` and a final
`{"type": "done", "status"}` without an id. `Last-Event-ID` wins over
`?after=`; a malformed header keeps `after`, negative cursors clamp to 0.
Replay emits retained events with id equal to `seq`, then `done` once the
job is terminal; reconnecting past the end emits only `done`. Rings hold
5000 events and 3000 log lines (oldest dropped; a cursor before the ring
sees a seq gap, never duplicates). Snapshots never carry a log tail. Log
text is available separately from `GET /api/jobs/<job_id>/log?tail=`
(1-5000, default 500; `source` is `memory` for live jobs and `file` for
disk-rebuilt jobs, with `missing: true` when the file is gone).

Job view (list and SSE `view`): `id`, `kind`, `label`, `dataset`,
`training_type`, `request`, `progress`, `status`, `started_at`,
`finished_at`, `runs`, `loss`, `lr`, `exit_code`, `error`, `disk_job`,
`chain`, `event_count` (monotonic SSE sequence). `GET /api/jobs` accepts
`include_curves` (default `true`); `include_curves=false` returns empty
`loss`/`lr` arrays and keeps every other field. Curves are decimated to at
most 400 sampled points plus the last point. SSE status snapshots still
carry curves except the 1 Hz non-curve ticks.

API route inventory (all 39 routes, pinned by
[tests/test_api_route_coverage.py](../tests/test_api_route_coverage.py)):

| Area | Routes and contracts |
| --- | --- |
| Health and capabilities | `GET /api/health` identity (`ok`, `service: "anima-studio"`, `version`, `pid`, `project_root`, `data_dir`, `datasets_dir`, `jobs_dir`; no torch/secrets); `GET /api/capabilities` sidecar snapshot `{sidecars, missing, sidecars_dir}`. |
| Datasets (read, edit, validate) | `GET /api/datasets` list; `POST /api/datasets` (`{name}` matching `DATASET_NAME_PATTERN`, creates `img/` and `out/`, 409 when it exists); `GET /api/datasets/{name}` scan; `GET /api/datasets/{name}/images`; `GET /api/datasets/{name}/file?p=`; `GET /api/datasets/{name}/caption?p=`; `POST /api/datasets/{name}/caption?p=` (`{caption}`, empty deletes); `POST /api/datasets/{name}/validate` (`{training_type, batch_size}`, rewrites the marker, answers `{valid, warnings, validation}`); `GET /api/datasets/{name}/storage`; `POST /api/datasets/{name}/open?p=`. |
| Dataset lifecycle | `GET /api/datasets/{name}/cleanup-plan?target=`; `POST /api/datasets/{name}/cleanup` (409 active/unfinished, 404 nothing to clean); `GET /api/datasets/{name}/delete-plan`; `DELETE /api/datasets/{name}` (typed `confirm_name`, moves the folder to datasets-root `.trash`, 409 while referenced); `GET /api/datasets/{name}/dedupe-plan?target=`; `POST /api/datasets/{name}/restore-originals` (replaced crops go to `.trash`). |
| Training, prep, download | `GET /api/defaults` one-phase plan preview (learning_rate outside 0.00001-0.001 is 400); `POST /api/train` validation/readiness/one-GPU gated, optional plan-level `optimizer` (`automagic3`/`automagic5`/`adamw`/`adamw8bit`, forwarded as `--optimizer`), per-stage `stages[]` with steps, LR, optimizer, scheduler and scheduler parameters (out-of-range `lr`/stage `learning_rate` and unknown optimizers are 422s), stores the request for retry; `POST /api/jobs/{job_id}/retry-lower` half batch size for a failed OOM train job (`{job_id, batch_size, previous_batch_size}`, 404/400/409); `POST /api/prep` chained stages, eager preflight, sidecar stages 503 when absent; `POST /api/download` any dataset name (`DATASET_NAME_PATTERN`; an existing dataset gets the files under its `downloads/`, 409 while a job for it runs; `per_minute` and `max_files` default to the settings download values), 503 without the downloader, 400 with API-key instructions when `download.rule34_api_key`/`rule34_user_id` are missing, passes them to the downloader as environment variables, chains prep on success. |
| Jobs | `GET /api/jobs?include_curves=`; `GET /api/jobs/{job_id}/log?tail=`; `POST /api/jobs/{job_id}/cancel` (409 when not running); `GET /api/jobs/{job_id}/stream` SSE replay/live stream. |
| Settings, models, presets | `GET /api/settings` and `PUT /api/settings` (section 3, `restart_required`); `GET /api/preflight` eight checks (gpu, disk, uv, webview2, env, models, datasets, rule34) plus `ready`, `train_ready`, `train_blockers`; missing rule34 credentials are a warning with action `rule34-credentials`, not a training blocker, and are reported OK when the download sidecar is absent; `GET /api/about` app version, engine commit, Python, torch, `uv_lock`, `licenses`; `GET /api/update-check` `{current_version, latest_version, update_available, url, published_at, notes, checked_at, error}` (10-minute cache, failures 200 with `error`); `POST /api/open-url` strict `{url}`, allowlist `https://github.com/MaxKruse/anima-lora-trainer/releases` and subpaths plus the exact `https://rule34.xxx/index.php?page=account&s=options` page, no credentials/whitespace/`..`/`%2e`/backslash, answers `{opened: url}`, 400 otherwise; `GET /api/models` registry; `GET /api/models/hub` sizes/sha256 (cached, nulls offline); `POST /api/models/download` disk preflight then `models` job (409 if present/running); `GET /api/presets` and `PUT /api/presets` (section 4, strict shape 422s, duplicate/blank names 400). |
| Diagnostics | `POST /api/diagnostics/export` builds the support bundle, answers `{path, bytes}` under `<data>/diagnostics/`. |

Key cross-cutting contracts (detail in
[app/docs/backend.md](../app/docs/backend.md)):

- Health identity is used by the desktop shell to adopt only a backend with
  the same `project_root` and `data_dir`; other listeners get the
  port-conflict page.
- Validation requires `valid` from the marker contract; the Train page and
  `POST /api/train` share the readiness gate (`disk`, `env`, `models`
  blocking checks; GPU stays a warning).
- Destructive operations are trash-backed or confirmed with counts/bytes:
  dataset deletion moves the folder to `<datasets root>/.trash/batch-*/`;
  cleanup targets never include the protected result files at `out/` root
  (final models, training configs, validation markers). A trash batch
  contains `manifest.json` with `{created, base, entries: [{rel, bytes,
  is_dir}]}`; `restore_batch` never overwrites (conflicts stay in trash and
  are reported).
- Diagnostics bundles contain `facts.json`, redacted `config.json`, the
  last 10 `logs/backend-*.log`, `logs/env-setup.log`, and the newest 20 job
  records with log tails (1 MB per log); never datasets, images, captions
  or weights. `python -m app.backend.diagnostics` builds the same zip
  without the server.
- Update checking is manual only (no auto-updater); failures degrade to an
  error string with the releases page as `url`.

## 7. CLI flags contract

Source: [scripts/train.py](../scripts/train.py),
[scripts/cli_args.py](../scripts/cli_args.py),
[scripts/constants.py](../scripts/constants.py),
[scripts/naming.py](../scripts/naming.py). Entry point: `uv run
python scripts/train.py` or the `lora-train` console script.

`scripts/train.py` flags:

| Flag | Default | Semantics |
| --- | --- | --- |
| `--type`, `-t` | required | `character`, `style` or `concept` |
| `--dataset`, `-d` | none | Required outside `--help` (missing: exit 1); resolved to an absolute POSIX path |
| `--validate` | off | Validate the dataset and exit: 0 valid (warnings allowed), 1 hard errors |
| `--name`, `-n` | derived from dataset folder | Output stem; derivation is `CamelCase` + `-Anima` / `-Style-Anima` / `-Concept` |
| `--output`, `-o` | `<dataset>/out` | Output base directory |
| `--stage-plan` | none | JSON sequential stages (see below); conflicts with `--max-steps` and `--lr`/`--learning-rate` |
| `--network-dim` | 8 / 16 / 4 by type | Integer >= 1 |
| `--alpha`, `-a` | `1` | Finite positive float |
| `--learning-rate`, `--lr` | 0.0002 / 0.0001 / 0.0002 | Float in [0.00001, 0.001] (launch LR of the selected optimizer); outside values exit 1 |
| `--batch-size`, `--bs` | `4` | Integer >= 1 |
| `--max-steps`, `--ss` | auto from type and batch size | Integer >= 1 |
| `--optimizer` | `automagic3` | Optimizer: `automagic3`, `automagic5` (experimental, finishing-pass optimizer), `adamw` or `adamw8bit` (case-insensitive; any other type exits 2) |
| `--resolution` | `768` | Dataset bucket resolution; clamped to 768-1024 in `dataset.toml` |
| `--repeats`, `-r` | auto | Integer >= 0; overrides `ceil(max_steps * batch_size / num_images)` |
| `--mixed-precision` | `bf16` | Mixed precision value passed through |
| `--timestep-sampling` | `sigmoid` | Timestep sampling value passed through |
| `--caption-dropout` | `0.1` | Caption tag dropout rate |
| `--keep-tokens` | `1` | Keep first N tokens from caption shuffle |
| `--no-gradient-checkpointing` | off | Disable gradient checkpointing |
| `--no-cache-latents` | off | Disable latent caching |
| `--no-qwen-image-vae-2d` | off | Use the 3D causal VAE instead of the image-only 2D VAE |
| `--cache-text-encoder` | off | Enable text encoder caching (also freezes the encoder and disables caption shuffle/dropout in `dataset.toml`) |
| `--no-rebalance-buckets` | off | Disable bucket rebalancing (on by default) |
| `--bucket-dominance-threshold` | `0.20` | Dominant bucket share that triggers rebalancing |
| `--bucket-rebalance-max-aug` | `64` | Maximum augmented crops |
| `--bucket-rebalance-seed` | `42` | RNG seed for rebalance crops |
| `--compile` | off | Opt-in per-block `torch.compile` |

Stage plans: `{"stages": [{"max_steps"?: integer, "learning_rate"?: number,
"optimizer"?: string, "scheduler"?: string, ...scheduler parameters}]}`.
At least one stage is required; every entry is an object; only those fields
(no labels) are allowed. All stages train the same LoRA continuously in one
job. The LoRA weights always carry over; optimizer state carries over while
the optimizer type is unchanged and starts fresh when it changes. `max_steps`
is the number of *extra* steps that stage
adds on top of the previous stage (missing: the type/batch-size default
budget); it must be a positive integer. `learning_rate` is optional, a finite
number in [0.00001, 0.001] (bools are rejected); when set on a later stage it resets the
optimizer's live learning rate to that value at the stage boundary, and when
omitted the stage inherits the previous stage's configured rate. A stage may
set `optimizer` to `automagic3`, `automagic5`, `adamw` or `adamw8bit` and
(for AdamW stages) `scheduler` to one of `constant`,
`constant_with_warmup`, `linear`, `cosine`, `cosine_with_restarts`,
`polynomial`, `inverse_sqrt`, `cosine_with_min_lr` or
`warmup_stable_decay`. Scheduler parameters are `lr_warmup_steps` and
`lr_decay_steps` (whole steps, or a fraction of the stage's steps),
`lr_scheduler_num_cycles`, `lr_scheduler_power`, `lr_scheduler_timescale` and
`lr_scheduler_min_lr_ratio`. Optimizer and scheduler inherit from the previous
stage when omitted; scheduler parameters use their defaults (`0`, `0`, `1`,
`1`, none, and `0.1`/`0.0` for the min-lr schedulers) unless set. Self-adaptive
optimizers ignore the scheduler. Each AdamW stage's scheduler runs over that
stage's own steps and restarts at the stage boundary. `constant` does not
accept a non-zero warmup. Flat `--max-steps` or `--lr` together with
`--stage-plan` is ambiguous and exits 1. Earlier stages save
`out/<Name>_stageN.safetensors` (1-based N); the final stage saves
`out/<Name>.safetensors`. Stage plan parse/validation errors exit 1
with `ERROR: ...`.

Naming rules ([scripts/naming.py](../scripts/naming.py)):
`LORA_NAME_PATTERN = [A-Za-z0-9_-]{1,64}` for API-supplied LoRA names, and
`DATASET_NAME_PATTERN = [A-Za-z0-9_ -]{1,64}` for new dataset folders.
Existing dataset folders are accepted as-is by the path guard; only the
download flow restricts new names. The frontend mirrors these patterns
([tests/test_naming_parity.py](../tests/test_naming_parity.py)).

Exit codes and gates: argparse usage errors exit 2. Missing `--dataset`,
missing base models (listed as absolute paths from `ANIMA_MODELS_DIR` or the
repo `models/`), an unvalidated/stale dataset, an existing output model, or
a failed/cancelled training run exits 1. `--validate` exits 1 on hard errors
(`img/` missing, no images, no captions) and 0 otherwise. Training refuses
to start until `check_validation` passes (section 5). Overwrite protection: a
job aborts when its final stage output exists at its output path
(`<Name>.safetensors` for a single stage and for a stage plan). Resume: a job is complete iff the final stage output
exists; an incomplete job restarts from scratch (manifest status
`running`/`failed`/`cancelled` logs a restart message).

Utility CLI contracts ([README_SCRIPTS.md](../README_SCRIPTS.md)):
`dedupe_images.py <dir> [--apply] [--trash] [--trash-dir DIR]
[--hash-threshold 32] [--mad 6.0] [--block-mad 10.0] [--block-edge 0.05]
[--aspect-tol 0.01] [--verbose]` is a dry run by default; `--apply` deletes,
`--apply --trash` moves drops to a restorable `TrashBatch` (default
`<dir>/../.trash`); not-a-directory exits 2 and a cancel exits 0.
`unique_frames.py extract --src DIR --scratch DIR [--min-long-edge 768]
[--thumb 384]`, `cluster --scratch DIR [--target 500] [--thresholds
8,12,...]` plus `--dark-mean`, `--min-contrast`, `--dim-p50`,
`--dim-contrast`, and `materialize --scratch DIR --out DIR [--sheet-cols
20]` plus the luma flags. `crop_sweep.py <img> [--seed 42] [--dims
768,1024,1280]` replaces images in place and restores via
`restore_originals`. [scripts/trash.py](../scripts/trash.py) is the shared
library (no CLI): `TrashBatch.add(src, base)` / `finish()` and
`restore_batch(batch_dir, base=None)` returning
`{restored, already, conflicts, missing, removed}` without ever
overwriting. `scripts/version.py check|bump|notes`, `scripts/setup_env.py`,
`scripts/list_loras.py`, `scripts/tag_extractor.py`,
`scripts/swap_metadata.py` and `scripts/zip_training_data.py` are
documented in README_SCRIPTS.

## 8. Frozen list

Every row is a 1.0 contract; tests that pin it are listed so a change
cannot silently drift. [tests/test_contracts_docs.py](../tests/test_contracts_docs.py)
checks the version constants and documentation links.

| Contract | Version | Source | Tests |
| --- | --- | --- | --- |
| App data layout, env wiring | frozen with app version | [config.py](../app/backend/config.py), [desktop.md](../app/docs/desktop.md) | [test_paths.py](../tests/test_paths.py), [test_backend_config.py](../tests/test_backend_config.py), [test_upgrade_compat.py](../tests/test_upgrade_compat.py) |
| config.json | `schema_version: 1` (`app.backend.settings.SCHEMA_VERSION`) | [settings.py](../app/backend/settings.py) | [test_backend_settings.py](../tests/test_backend_settings.py), [test_backend_settings_api.py](../tests/test_backend_settings_api.py), [test_upgrade_compat.py](../tests/test_upgrade_compat.py) |
| presets.json | `schema_version: 1` (`app.backend.presets.SCHEMA_VERSION`) | [presets.py](../app/backend/presets.py) | [test_backend_presets.py](../tests/test_backend_presets.py) |
| Job record | `schema_version: 1` (`app.backend.job_records.SCHEMA_VERSION`) | [job_records.py](../app/backend/job_records.py) | [test_backend_job_records.py](../tests/test_backend_job_records.py), [test_backend_restart.py](../tests/test_backend_restart.py), [test_backend_sse.py](../tests/test_backend_sse.py) |
| training_config.json | `schema_version: 1` (`scripts.train.TRAINING_CONFIG_SCHEMA_VERSION`) | [train.py](../scripts/train.py) | [test_train_phase_wiring.py](../tests/test_train_phase_wiring.py) |
| job_manifest.json | `schema_version: 1` (`scripts.train.JOB_MANIFEST_SCHEMA_VERSION`) | [train.py](../scripts/train.py) | [test_train_phase_wiring.py](../tests/test_train_phase_wiring.py), [test_backend_jobs.py](../tests/test_backend_jobs.py) |
| Validation marker staleness | no schema_version (`dataset`, `fingerprint`) | [validation_marker.py](../scripts/validation_marker.py) | [test_validation_marker.py](../tests/test_validation_marker.py), [test_validation_dataset.py](../tests/test_validation_dataset.py) |
| CLI flags and `--stage-plan` | frozen with app version | [cli_args.py](../scripts/cli_args.py), [train.py](../scripts/train.py) | [test_cli_args.py](../tests/test_cli_args.py), [test_stage_plan.py](../tests/test_stage_plan.py), [test_stage_training.py](../tests/test_stage_training.py), [test_train_phase_wiring.py](../tests/test_train_phase_wiring.py) |
| Backend API (39 routes) | frozen with app version | [main.py](../app/backend/main.py), [routers/](../app/backend/routers/) | [test_api_route_coverage.py](../tests/test_api_route_coverage.py) |
| SSE streaming | frozen with app version | [jobs_api.py](../app/backend/routers/jobs_api.py), [job_runtime.py](../app/backend/job_runtime.py) | [test_backend_sse.py](../tests/test_backend_sse.py) |
| Trash batches | frozen with app version | [trash.py](../scripts/trash.py) | [test_trash.py](../tests/test_trash.py), [test_backend_dataset_delete.py](../tests/test_backend_dataset_delete.py) |
| Naming rules | frozen with app version | [naming.py](../scripts/naming.py), [naming.ts](../app/web/src/lib/naming.ts) | [test_naming_parity.py](../tests/test_naming_parity.py) |
| App version | semver | [version.py](../scripts/version.py) | [test_version_sync.py](../tests/test_version_sync.py) |
