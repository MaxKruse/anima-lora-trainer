# Studio backend (`app/backend/`)

FastAPI app serving the built frontend at `/` and the JSON API under `/api`.
Run from the repo root:

    uv run --with fastapi --with uvicorn -m app.backend.main

The static mount (`app/backend/web_static.py`) sends `Cache-Control: no-store`
for the HTML shell so an in-place upgrade never replays the previous
`index.html` (and its old hashed assets) from WebView2's cache. Hashed
`assets/` keep their default cache headers.

The frozen 1.0 contracts (data layout, schema versions, CLI flags, API/SSE
shapes, trash batches) are in
[../../docs/contracts.md](../../docs/contracts.md); user-facing limits are
in [../../docs/known-limitations.md](../../docs/known-limitations.md).

## Module map

- `main.py` - builds the FastAPI app, CORS allow-list (`http://tauri.localhost`
  and the local backend origins), validation-error handler (non-finite floats
  echoed as strings so 422 responses stay serializable), startup disk
  reconciliation, static mount, and the `/api/health` identity payload (0.15).
- `schemas.py` - Pydantic request bodies (`ValidateRequest`, `CaptionRequest`,
  `StageSpec`, `TrainRequest`, `DownloadRequest`, `PrepRequest`,
  `OpenUrlRequest`). Numeric fields reject non-finite / non-positive values;
  name patterns come from `scripts/naming.py`.
- `paths.py` - `check_dataset_name` (traversal guard used by every route that
  accepts a dataset name) and `dataset_dir` (guard + 404).
- `routers/datasets_api.py` - dataset list/status/images/file/caption/validate/open.
- `routers/training.py` - `/defaults` preview and `/train` start plus
  stage-plan argument construction and the readiness gate.
- `routers/prep.py` - prep command construction, preflight rules and the
  chained prep runner (`_start_prep_chain`). Sidecar-dependent stages answer
  503 when their component is not in this build.
- `routers/download.py` - download start; on success chains
  extract -> cluster -> materialize -> dedupe(`img/`, applied) and opens `img/`.
  Answers 503 (no job spawned) when the downloader sidecar is absent, for both
  dry runs and real runs. Answers 400 with the rule34 account-page URL and
  setup steps when `download.rule34_api_key`/`download.rule34_user_id` are
  missing (Settings > Download defaults). The credentials are passed to the
  downloader child as `RULE34_API_KEY`/`RULE34_USER_ID` environment variables
  via `start_sidecar(..., extra_env=...)`; they never appear in the command
  line or persisted job record.
- `routers/capabilities_api.py` - `GET /capabilities`: the optional sidecar
  snapshot (0.14).
- `routers/jobs_api.py` - `/jobs` list, cancel, SSE stream.
- `routers/settings_api.py` - `/settings` (GET/PUT), `/preflight`, `/about`.
- `routers/models_api.py` - `/models` registry, `/models/hub` metadata,
  `/models/download` job start with the disk preflight.
- `datasets.py` - dataset scan, image listing, caption read/write, safe
  dataset-relative path resolution. `scan_dataset` walks `img/` once
  (`scripts.dataset_fingerprint.img_tree_scan` +
  `fingerprint_entries`) to build the validation fingerprint and the
  image/caption/tag counts in the same pass, then passes that fingerprint
  into `validation_state`. It caches image dimensions keyed by
  `(path, mtime_ns, size)` because the grid polls every 3s. `scan_dataset`
  reports `validated`, `validation_stale` and `validation_stale_reason`
  (`moved` / `changed` / `invalid` / `unreadable`; `null` when valid or
  never validated) from `scripts/validation_marker.py`, with `validation`
  carrying the raw marker dict (0.15). It also reports `last_activity`
  (epoch seconds, 0.15): the newest mtime across the same single `img/`
  walk (`img_tree_scan` tracks files and directories), `downloads/`
  directory mtime plus `download_job.json` (no recursive walk of download
  trees), the `out/` directory with `.validation.json`,
  `training_config.json` and every LoRA's model, chart and config,
  `.scratch/` with its key artifacts (`index.csv`, `survivors.csv`,
  `manifest.csv`, `crops.csv`, `fullres`, `frames`), and the dataset root
  directory, which is always a candidate so an existing dataset never
  returns `null`. External edits to an image or caption move the value.
- `scripts/validation_marker.py` (stdlib only, shared by the scanner and
  `scripts/validation.check_validation`) - reads
  `<dataset>/out/.validation.json` and returns
  `ValidationState(valid, stale, reason, marker)`: no marker is
  `missing` (not validated, not stale); unreadable JSON is `unreadable`;
  non-object JSON or a marker without the dataset path or fingerprint
  (including legacy markers) is `invalid`; a resolved `img` path that
  differs from the stored one after POSIX + case-insensitive Windows
  normalization is `moved`; a different fingerprint is `changed`. Callers
  that already walked `img/` pass the current `fingerprint` so the tree is
  not walked twice (the default still computes it). The
  marker format written by `write_validation_marker` is unchanged, so
  re-validating after a move rewrites the path and clears staleness.
  `validate_dataset` checks `.tags` coverage once and hands the result to
  the marker writer instead of rescanning the folders; the validation
  coverage math in `scripts/coverage_model.py` skips zero-coefficient
  ranges in its polynomial tables (`_poly_rows`), so large datasets
  validate without scanning the zero regions. Validation also rejects
  images whose bucket (mirrored from kohya's `select_bucket` with
  `bucket_no_upscale=True`) has a side outside 16-4096 px, before writing
  a marker (`scripts/bucket_guard.py`).
- `storage.py` - per-area disk usage (`dataset_storage`) and the cleanup
  actions with their confirmation data (`cleanup_plan`/`run_cleanup`):
  downloads, .scratch, checkpoints, finished work dirs. Protected result
  files (finals, training configs, validation markers) sit at `out/`
  root, outside every target.
- `dataset_delete.py` - the typed-name dataset delete: plan listing,
  trash-backed folder move, stale job-record purge.
- `jobs.py` - job manager: spawn, poll, finalize, cancel, disk wrappers.
  Training children receive the settings-resolved models directory as
  `ANIMA_MODELS_DIR` at spawn (so `scripts/train.py` finds what the app's
  model manager downloaded; a models-folder change applies without a
  restart).
  A failed spawn is finalized terminal failed at once; an unexpected
  watcher error finalizes failed too, so no job stays starting/running.
  `cancel_job` writes `<job-id>.cancel` for sidecar jobs (prep stages,
  dataset download, models) and the `<lora-name>.cancel` files for training;
  `cancel_grace_for(job)` returns the full `_GRACE_AFTER_CANCEL` for
  cooperative Python children and at most 2s for the Rust sidecars that
  cannot observe the file (0.15).
- `job_progress.py` - parses the model downloader's progress lines
  (`[models] <label> <done>/<total> (<speed>/s, <pct>%)` and the no-total
  variant, plus the final `[models] <label>: done (<size>)` and
  `already present (...) - skipped` lines, which complete at 100 percent)
  into `{label, done_bytes, total_bytes, speed_bytes_per_s, percent}`.
  Labels may contain spaces; non-matching lines return `None`.
- `job_runtime.py` - `Job` record (event ring, log ring, condition
  variable, status transitions), stream reader, tree killer, JSON reader,
  curve decimation.
- `job_errors.py` - failure classification shared by the retry route and
  the Jobs UI: `is_oom_error` (CUDA/torch out-of-memory shapes) and
  `JobSpawnError` (a process that could not start; the job is terminal).
- `job_records.py` - persisted job records (0.13): every job writes
  `<jobs>/<job-id>.json` with `schema_version: 1` (metadata, the saved
  training `request` when present, status transitions, final
  runs/curves, error tail, log file path); startup loads them into the
  registry (non-terminal records surface as interrupted; legacy records
  without `schema_version` load as version 1, and the interrupted rewrite
  preserves unknown fields and keeps/sets `schema_version`); retention caps
  record count + jobs-dir size, oldest first, never live jobs.
- `job_logs.py` - per-job log files: streamed lines tee'd to
  `<jobs>/logs/<job-id>.log`, size-capped (the tail survives: past the
  cap the oldest half is dropped line-aligned behind a marker).
- `job_scan.py` - startup reconciliation: dead `job-*.json` artifacts
  (legacy scheme) and read-only interrupted job entries from manifests
  the records do not cover.
- `presets.py` - backend-owned training presets (0.13):
  `<data base>/presets.json` next to `config.json`, atomic writes, file
  shape `{"schema_version": 1, "presets": [...]}` (the API exposes only
  `presets`; a missing version is read as 1 and unknown extra fields are
  ignored).
- `diagnostics.py` - the support bundle (0.13): facts, redacted config,
  recent backend logs, newest job records + log tails; also a CLI
  (`python -m app.backend.diagnostics`) for when the backend will not
  start.
- `platform_open.py` - open a folder in Explorer/Finder/xdg-open; `open_url`
  opens an allowlisted Anima Studio release page or the exact rule34 account
  options page (`https://rule34.xxx/index.php?page=account&s=options`) in the default browser
  (`browser_open` is module-level and injectable for tests).
- `stdio.py` - `force_utf8_stdio()` called at `main.py` import for consoles
  coding mismatches; also sets `PYTHONIOENCODING=utf-8` for job children.
- `settings.py` - the versioned `config.json` store (schema_version, strict
  validation, atomic writes, legacy migration, unknown-key preservation).
  The backend is the single writer at runtime (docs/adr/0001).
- `preflight.py` - the eight setup checks (gpu/disk/uv/webview2/env/models/
  datasets/rule34) and the training gate (`train_gate_blockers`). The rule34
  check warns, with action `rule34-credentials`, when the download sidecar
  is present but `download.rule34_api_key`/`rule34_user_id` are not set; it
  is OK when the downloader is not included in the build and never blocks
  training.
- `base_models.py` - the base model registry, hub metadata (cached), and
  the error classification shared by the downloader. `classify_error`
  recognizes disk full via `errno 28`, Windows `winerror 112`
  (`ERROR_DISK_FULL`) and the disk-full message shapes; the copy tells the
  user to free space and notes that partial downloads are kept for resume.
- `model_download.py` - the resumable downloader CLI run as a job
  (`python -m app.backend.model_download`; docs/adr/0002). A failed write to
  `<target>.part` (for example ENOSPC) leaves the existing target untouched,
  keeps the partial for resume and exits non-zero with the classified
  disk-full error. The target is replaced only after size and hash
  verification; verification failures still delete the partial. Network and
  write errors keep `.part` for resume; a cancel request removes the `.part`
  being downloaded (completed files stay) and exits 0 with
  `[models] cancel requested - partial download removed`.
- `about.py` - the About facts (app version, engine commit, Python,
  torch/CUDA, uv.lock hash, and the `licenses` block: `app`, `engine`,
  `sidecars` identifiers, the `licenses/` folder and its files), computed
  once and cached.
- `update_check.py` - manual update notice (0.14, docs/adr/0005): compares
  `about.about()["app_version"]` with the latest GitHub release of
  `MaxKruse/anima-lora-trainer` via the GitHub releases API (module-level
  `http_get_json`, short timeout, `User-Agent: Anima-Studio`). Semver with
  optional leading `v`, prerelease below release, build metadata ignored;
  unparsable versions never report an update. Results (including failures)
  are cached for 10 minutes (`reset_cache` for tests). Release notes truncate
  at 4000 chars; network/HTTP/JSON/payload failures become an `error` string
  with the releases page as the URL fallback. Read-only, no auto-updater.
- `capabilities.py` - optional sidecar capability detection (0.14): maps the
  component ids `download` -> `rust34-downloader` and `enhance` ->
  `rust-image-resizer` to platform-aware files in `config.BIN_DIR`, and builds
  the `GET /api/capabilities` snapshot. The backend is the source of truth for
  what a build includes; the check reads `config.BIN_DIR` per call so tests
  can monkeypatch it.

## Job lifecycle and contracts

- `Job.status` is `starting | running | completed | failed | cancelled`.
  Terminals publish their status and terminal snapshot **before**
  `finished_at` is set; readers (the SSE loop, the Jobs UI) key on
  `finished_at != None` and must never observe finished-but-running.
- Terminal fields are written under the Job condition lock; `view()` snapshots
  under the same (re-entrant) lock.
- Before computing the failure error tail, `_finalize` joins the stdout reader
  (timeout 2s) so fast exits still report the real last lines.
- Snapshot JSON carries no log tail. Log lines stream over SSE only.
- `stream_lines` treats a carriage return as a rewrite of the current line
  (tqdm progress bars) and emits only that line's final text at `\n` or EOF;
  CRLF counts as one line break. Rewritten progress updates therefore never
  flood the log ring, SSE events or persisted log file.
- SSE events use `id: <seq>`; a reconnect resumes after the last delivered
  event via `Last-Event-ID` (the `after=<seq>` query is the fallback: a
  malformed header keeps `after`, a negative cursor clamps to 0, and a valid
  `Last-Event-ID` wins over `?after=`). Streams replay the event ring from
  cursor 0 on first open, then continue live; every retained event has an id
  equal to its `seq`, ids strictly increase, and a finished job emits all
  retained events and then a final `{"type":"done","status":...}` event with
  no id. Reconnecting past the end emits only that done event. The ring caps
  (`_LOG_CAP` 3000 lines, `_EVENT_CAP` 5000 events) drop the oldest entries:
  a cursor from before the retained ring gets what remains (a seq gap, never
  duplicates). `tests/test_backend_sse.py` covers replay, reconnect cursor
  fallbacks, a 2000-line log volume and the ring caps.
- There is intentionally **no** `GET /api/jobs/<id>` route. Clients seed from
  the `/api/jobs` list plus SSE replay. The one exception is
  `GET /api/jobs/<id>/log` (0.13): log text only - the in-memory ring for
  live jobs, the persisted log file for disk-rebuilt ones - because
  historical jobs have no ring to replay.
- Cancellation (0.15): training writes `jobs/<lora-name>.cancel` files (the
  base output name; all stages run under that one name) because
  `scripts/train.py` polls those; prep stages, the dataset downloader and the
  model downloader get
  `jobs/<job-id>.cancel` (children receive `ANIMA_STUDIO_JOB_ID`). Prep and
  model-download Python scripts poll it through `scripts/cancel.py` (the
  same jobs dir rule as `scripts/train.py`); the Rust download and enhance
  sidecars cannot. The watcher waits `cancel_grace_for(job)`: the full
  `_GRACE_AFTER_CANCEL` (20s) for cooperative Python children and at most 2s
  for non-cooperative sidecars, returning early once the process exits, then
  tree-kills. Cancel returns false for terminal and disk jobs. An explicit
  model-download cancel removes the current `.part`; a cancelled prep stage
  stops the chain and sets `chain_error` to `prep <stage> cancelled`; a
  cancelled download never starts the post-download chain. Per-stage cleanup
  is in docs/prep.md. The jobs dir is
  `ANIMA_DATA_DIR/jobs` when the shell hands over the data root (installed
  builds never write into their install dir), else the repo's `jobs/` for
  dev; `config.JOBS_DIR` binds once at startup and `scripts/train.py`
  resolves the same rule from the inherited env. It holds cancel files,
  the persisted job records and `logs/` (0.13).
- **Persistence (0.13)**: every job writes a record at spawn and rewrites
  it at finalize (`job_records.write_record`); a record left non-terminal
  at startup means the process died with the backend - it surfaces as an
  interrupted failed entry, labelled like the manifest-scan ones, and the
  non-terminal record on disk is rewritten as that terminal failed state
  (interrupted error, `finished_at`, interrupted transition; `request` and
  `log_file` preserved), so a later restart reads the same timestamp. The
  manifest scan (`job_scan`) keeps covering runs the records do not
  describe (CLI training, legacy installs) and skips covered ones via
  `Coverage`. Retention: `MAX_JOB_RECORDS` (200) records, `MAX_JOBS_BYTES`
  (500 MB) total, oldest evicted first with their logs; live jobs are
  protected via `keep_ids`. Every streamed line is tee'd to
  `logs/<job-id>.log` (`job_logs.JobLogWriter`, 8 MB cap, tail-preserving).
- **Live job progress** (0.15): `Job.progress` holds the latest parsed base
  model download progress; `view()` includes it as `progress` and persisted
  records write/load it (old records without it or with a non-dict value
  load as `null`). For `kind == "models"` jobs the `_spawn` log sink parses
  every line through `job_progress.parse_model_progress`; on a match it
  sets `job.progress` under the job lock and emits a status snapshot, so
  SSE details update live. Progress lines arrive about every 2 seconds, so
  there is no event storm. Other job kinds never set it.
- **Restart (0.15)**: `tests/test_backend_restart.py` launches the real
  backend as a separate OS process on a free port with isolated temp dirs
  (`ANIMA_DATA_DIR`, `ANIMA_DATASETS_DIR`, `ANIMA_CONFIG`,
  `ANIMA_MODELS_DIR`, a stub venv and `scripts/train.py` under a throwaway
  root), kills the process tree mid-training, starts a second backend on the
  same dirs and port and verifies the interrupted job (failed, interrupted
  label/error, `finished_at`, no job starting/running for the desktop close
  gate), its persisted log lines and rewrites on-disk record, surviving
  presets, settings and validated dataset, and that a new job starts and
  completes. Process cleanup runs in `finally` on Windows (`taskkill /F /T`)
  and POSIX (descendants killed first: job children start their own
  session).
- `scan_disk_jobs` surfaces manifests left at `running` as interrupted
  `failed` entries, never as running: the desktop shell's close gate minimizes
  instead of closing while any job reports starting/running.
- Polling work is cached: known manifest paths are reused until a run finishes,
  and parsed TensorBoard curves are reused until the events file stat changes.
- **Requests and spawn failures** (0.15): training jobs store their
  `TrainRequest` payload as `request` on the job view and persisted record
  (old records and non-dict values read back as `null`). When
  `subprocess.Popen` raises, `_spawn` finalizes the job as failed at once
  (`failed to start job: <e>`, status transitions, terminal snapshot,
  `finished_at`, persisted record and retention), starts no
  reader/watcher/poller thread, leaves `_process` unset and raises
  `JobSpawnError`. `POST /api/train`, `/api/download` and
  `/api/models/download` translate it into a 500 detail; the failed job
  stays visible in `/api/jobs` and history. Prep chains catch it and fail
  the chain without advancing stages. An unexpected exception in the
  process watcher finalizes the job failed with the exception text.
- Failure tails are the last stdout/stderr lines of the process, so a
  disk-full message printed by training or a prep CLI reaches `error`
  unchanged; the Jobs page `errorHint` matches the same shapes
  (docs/frontend.md).

## API routes

- `GET /api/health` - cheap identity payload polled by the desktop shell
  (0.15): `{"ok": true, "service": "anima-studio", "version": "<ANIMA_APP_VERSION
  or dev>", "pid": <os.getpid()>, "project_root": "...", "data_dir":
  "<ANIMA_DATA_DIR or null>", "datasets_dir": "...", "jobs_dir": "..."}`. No
  torch/about imports and no secrets. The shell adopts a backend already on
  port 10200 only when `project_root` and `data_dir` match its own runtime
  root and app data dir; the close gate ignores non-Anima answers.
  `tests/test_backend_health.py` covers the payload.
- `GET /api/capabilities` - optional sidecar availability (0.14):
  `{"sidecars": {"download": bool, "enhance": bool}, "missing": [component...],
  "sidecars_dir": "<app/bin>"}`. `missing` lists component ids in stable order
  (`download`, then `enhance`). A missing binary is not an error: download and
  the `enhance` prep stage answer 503 (Service Unavailable) with copy that the
  component is not included in this build, other prep stages, validation and
  training still work, and a release build includes it when the sidecar
  sources are available. No job is spawned on a 503.
- `GET /api/datasets`, `GET /api/datasets/<name>` (+ `/images`, `/file?p=`),
  `GET|POST /api/datasets/<name>/caption?p=`, `POST /api/datasets/<name>/validate`
  (accepts `training_type` and optional `batch_size`; stores both in the marker;
  re-validating a moved folder rewrites the stored path and clears staleness),
  `POST /api/datasets/<name>/open[?p=]`
- Data safety (0.12): `GET /api/datasets/<name>/storage` (per-area usage +
  drive free space), `GET .../cleanup-plan?target=` + `POST .../cleanup`
  (downloads / scratch / checkpoints / work / all-work; 409 while a job
  references the dataset or a run is unfinished, 404 when there is nothing
  to clean), `GET .../delete-plan` + `DELETE /api/datasets/<name>` (typed
  `confirm_name` required; the folder moves to the datasets root's `.trash`
  batch and stale job records are dropped), `POST
  .../restore-originals` (undo a crop sweep), `GET .../dedupe-plan?target=`
  (duplicate count + bytes for the prep confirmation). Trash batches come
  from `scripts/trash.py` (docs/adr/0004).
- `GET /api/defaults` - effective one-phase Automagic3 plan for
  type/dataset/batch with optional max_steps/learning_rate overrides
  (learning_rate outside 0.00001-0.001 is a 400); unset steps resolve from
  the `training.default_steps_<type>` settings (scaled for the batch size and
  clamped to 600-2000) instead of `scripts.constants`.
- `POST /api/train` - validation-gated, one GPU; optional `optimizer`
  (`automagic3`/`automagic5`/`adamw`/`adamw8bit`, unset keeps the trainer
  default) forwarded as `--optimizer` on both the flat and the `stages[]`
  path; learning rates outside 0.00001-0.001 (flat `lr` and per-stage
  `learning_rate`) and unknown optimizers are 422s; the plan serializes
  to `--stage-plan` for sequential continuation stages with per-stage
  max_steps/learning_rate/optimizer/scheduler/scheduler parameters; stages
  without steps receive the settings-derived budget, and a flat single stage
  always passes `--max-steps`. Flat/plan
  conflicts are 400s. Dataset validation writes the same
  settings-derived budget into the validation marker.
  Also readiness-gated: missing/incomplete base models, an unusable
  environment or critically low disk answer 400 with the concrete
  conditions before any job starts. The validated request is stored on the
  job (`request` in the view and record) for OOM retry.
- `POST /api/jobs/<id>/retry-lower` (0.15) - retry a failed OOM training
  job with half the effective batch size (`max(1, effective // 2)`;
  effective = saved request `batch_size` when positive, else the training
  type default from `scripts.constants`). The saved request is reused and
  validated through the same dataset-exists, validation-marker, readiness,
  request-conflict and one-GPU gates as `POST /api/train`; validation is
  not re-run and the marker is not rewritten. 404 for a missing job; 400
  when the job is not a failed train job, did not fail with an
  out-of-memory error, has no saved request, is already at batch size 1,
  or fails the request/gates; 409 while another training job is active.
  Response: `{"job_id", "batch_size", "previous_batch_size"}`. The new job
  stores its request so repeated retries keep lowering.
- `POST /api/download` - dataset name must match `DATASET_NAME_PATTERN` and have
  no existing data; requires configured rule34 API credentials (400 with help
  otherwise); chains prep on completion as described above.
- `POST /api/prep` - chained stages, eager all-stage preflight. The `enhance`
  stage needs the optional `rust-image-resizer` sidecar and answers 503 when
  it is absent; the other stages are unaffected.
- `GET /api/jobs`, `GET /api/jobs/<id>/stream`, `POST /api/jobs/<id>/cancel`,
  `GET /api/jobs/<id>/log?tail=` (0.13: readable tail for live and
  disk-rebuilt jobs). `GET /api/jobs` accepts `include_curves=false` to
  keep every job field while returning empty `loss`/`lr` arrays (the list
  poll uses it); the default `include_curves=true` keeps the curves and
  SSE status snapshots still carry them.
- `GET/PUT /api/presets` - backend-owned training presets (0.13): PUT
  replaces the whole list (strict shape, 422s; duplicate names, 400s),
  stored at `<data base>/presets.json` with `schema_version: 1` (the API
  shape stays `{"presets": [...]}`). The frontend no longer exposes presets
  or migrates a localStorage stash.
- `POST /api/diagnostics/export` - the support bundle (0.13): facts,
  redacted config, recent backend logs, newest job records + log tails
  under `<data>/diagnostics/`; datasets/images/captions/weights never
  enter. `python -m app.backend.diagnostics` builds the same zip without
  the server (the shell's error page calls it).
- `GET /api/settings`, `PUT /api/settings` - the versioned config.json
  store. PUT takes a partial update of the owned keys (`dataset_dir`,
  `models_dir`, `download`, `training`, `ui`), rejects unknown keys and
  wrong types with 400s, writes atomically, preserves keys the app does
  not own, and answers with `restart_required` (currently only
  `dataset_dir`: the datasets root is fixed at startup).
- `GET /api/preflight` - the setup checks (`ok`/`warning`/`blocking` with
  one next action each) plus `ready`, `train_ready` and `train_blockers`.
- `GET /api/about` - app version (`ANIMA_APP_VERSION`, injected by the
  shell), sd-scripts engine commit, Python, torch/CUDA, uv.lock hash.
- `GET /api/update-check` - manual update notice (0.14): JSON with
  `current_version`, `latest_version`, `update_available`, `url`,
  `published_at`, `notes`, `checked_at`, `error`. Dev/unparsable current
  versions never offer an update; offline or malformed responses answer 200
  with `error` set (never a 500). Cached for 10 minutes.
- `POST /api/open-url` - body `OpenUrlRequest {url}` (strict); opens only
  allowlisted `https://github.com/MaxKruse/anima-lora-trainer/releases...`
  URLs or the exact `https://rule34.xxx/index.php?page=account&s=options`
  page in the default browser and returns `{"opened": url}`. Any other URL
  (http, other hosts, traversal) answers 400 without calling the opener.
- `GET /api/models` - the three base files under the resolved models dir
  (`present`/`incomplete`/`missing`, sizes, `downloading` flag);
  `GET /api/models/hub` - expected sizes/sha256 from the hub API (cached
  10 min, nulls offline); `POST /api/models/download` - disk preflight
  then a `models` job running the resumable downloader.
- Route inventory (0.15): `tests/test_api_route_coverage.py` enumerates
  every registered `/api` route (method + path template) from
  `app.backend.main.app.routes` and compares it with an explicit
  inventory mapping each route to the test files that cover it. A new
  route without an inventory entry, or a mapping whose file no longer
  references the route's literal path fragments, fails that test.

## Settings and environment wiring

- `config.json` lives in the app data root and is owned by the backend
  (docs/adr/0001-config-ownership.md). The desktop shell reads it
  read-only at startup and hands the backend `ANIMA_DATASETS_DIR`,
  `ANIMA_DATA_DIR` and `ANIMA_APP_VERSION`.
- `config.DATASETS_DIR` is bound once at startup: `ANIMA_DATASETS_DIR`
  env, else the settings `dataset_dir`, else the repo's `datasets/`.
  Changing the setting needs an app restart (the API says so).
- `config.models_dir()` re-resolves per call (docs/adr/0003):
  `ANIMA_MODELS_DIR` env (dev/CLI override - the shell never sets it) >
  settings `models_dir` > `ANIMA_DATA_DIR/models` > the repo's `models/`.
  `scripts/train.py` honors the same variable, so the fail-fast check
  and the training run agree; the job manager passes the resolved
  directory to training jobs as `ANIMA_MODELS_DIR` at spawn, so a
  settings change applies without a restart.
- The env preflight compares `<venv>/.anima-sync-stamp` (written by the
  shell after a bundled `uv sync`) against the sha256 of `uv.lock`; a
  stamp-less venv (dev) is checked by existence only.

## Naming rules

`scripts/naming.py` owns `PLAN_RUN_LABELS`, `LORA_NAME_PATTERN`,
`RUN_LABEL_PATTERN`, `DATASET_NAME_PATTERN`. The frontend mirrors the values in
`app/web/src/lib/naming.ts`; `tests/test_naming_parity.py` fails if they drift.
Existing dataset folders are accepted as-is by the traversal guard; only the
download flow restricts new folder names.

## Paths

Spaces and non-ASCII characters are supported in the datasets root, model and
settings paths, existing dataset folder names, and image/caption paths. Route
parameters are percent-encoded by the frontend, and commands pass paths as
single argv entries (no shell). Long paths on Windows (over 260 characters,
including trash moves that lengthen a path) depend on the OS:
`LongPathsEnabled` must be set where Python/OS need it. `tests/test_paths.py`
covers these paths end to end and skips the long-path case when the
filesystem cannot create such paths.
