# Studio backend (`app/backend/`)

FastAPI app serving the built frontend at `/` and the JSON API under `/api`.
Run from the repo root:

    uv run --with fastapi --with uvicorn -m app.backend.main

## Module map

- `main.py` - builds the FastAPI app, CORS allow-list (`http://tauri.localhost`
  and the local backend origins), validation-error handler (non-finite floats
  echoed as strings so 422 responses stay serializable), startup disk
  reconciliation, static mount, and `/api/health`.
- `schemas.py` - Pydantic request bodies (`ValidateRequest`, `CaptionRequest`,
  `RunSpec`, `TrainRequest`, `DownloadRequest`, `PrepRequest`). Numeric fields
  reject non-finite / non-positive values; name and label patterns come from
  `scripts/naming.py`.
- `paths.py` - `check_dataset_name` (traversal guard used by every route that
  accepts a dataset name) and `dataset_dir` (guard + 404).
- `routers/datasets_api.py` - dataset list/status/images/file/caption/validate/open.
- `routers/training.py` - `/defaults` preview and `/train` start plus run-plan
  argument construction.
- `routers/prep.py` - prep command construction, preflight rules and the
  chained prep runner (`_start_prep_chain`).
- `routers/download.py` - download start; on success chains
  extract -> cluster -> materialize -> dedupe(`img/`, applied) and opens `img/`.
- `routers/jobs_api.py` - `/jobs` list, cancel, SSE stream.
- `datasets.py` - dataset scan, image listing, caption read/write, safe
  dataset-relative path resolution. It caches image dimensions keyed by
  `(path, mtime_ns, size)` because the grid polls every 3s.
- `jobs.py` - job manager: spawn, poll, finalize, cancel, disk wrappers.
- `job_runtime.py` - `Job` record (event ring, log ring, condition variable),
  stream reader, tree killer, JSON reader, curve decimation.
- `job_scan.py` - startup reconciliation: dead `job-*.json` artifacts and
  read-only interrupted job entries from manifests.
- `platform_open.py` - open a folder in Explorer/Finder/xdg-open.
- `stdio.py` - `force_utf8_stdio()` called at `main.py` import for consoles
  coding mismatches; also sets `PYTHONIOENCODING=utf-8` for job children.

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
- SSE events use `id: <seq>`; a reconnect resumes from `Last-Event-ID`
  (the `after=<seq>` query remains as a fallback). Streams replay the event
  ring from cursor 0 on first open, then continue live; finished jobs emit a
  final `{"type":"done","status":...}` event.
- There is intentionally **no** `GET /api/jobs/<id>` route. Clients seed from
  the `/api/jobs` list plus SSE replay.
- Cancellation writes `jobs/<lora-name>.cancel` files, waits a grace period
  (`_GRACE_AFTER_CANCEL`, 20s), then tree-kills the process. Cancel names cover
  the base output and every run-plan label.
- `scan_disk_jobs` surfaces manifests left at `running` as interrupted
  `failed` entries, never as running: the desktop shell's close gate minimizes
  instead of closing while any job reports starting/running.
- Polling work is cached: known manifest paths are reused until a run finishes,
  and parsed TensorBoard curves are reused until the events file stat changes.

## API routes

- `GET /api/health`
- `GET /api/datasets`, `GET /api/datasets/<name>` (+ `/images`, `/file?p=`),
  `GET|POST /api/datasets/<name>/caption?p=`, `POST /api/datasets/<name>/validate`
  (accepts `training_type` and optional `batch_size`; stores both in the marker),
  `POST /api/datasets/<name>/open[?p=]`
- `GET /api/defaults` - effective one-phase Automagic3 plan for
  type/dataset/batch with optional max_steps/learning_rate overrides.
- `POST /api/train` - validation-gated, one GPU; optional `runs[]` plan
  serialized to `--run-plan` for independent A/B/C runs with per-run
  max_steps/learning_rate; flat/plan conflicts and duplicate labels are 400s.
- `POST /api/download` - dataset name must match `DATASET_NAME_PATTERN` and have
  no existing data; chains prep on completion as described above.
- `POST /api/prep` - chained stages, eager all-stage preflight.
- `GET /api/jobs`, `GET /api/jobs/<id>/stream`, `POST /api/jobs/<id>/cancel`.

## Naming rules

`scripts/naming.py` owns `PLAN_RUN_LABELS`, `LORA_NAME_PATTERN`,
`RUN_LABEL_PATTERN`, `DATASET_NAME_PATTERN`. The frontend mirrors the values in
`app/web/src/lib/naming.ts`; `tests/test_naming_parity.py` fails if they drift.
Existing dataset folders are accepted as-is by the traversal guard; only the
download flow restricts new folder names.
