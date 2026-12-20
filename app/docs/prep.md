# Prep stages

Each stage is a tracked job (stdout is streamed to the Jobs page). Stage
commands are built in `app/backend/routers/prep.py`:

- `extract` / `cluster` / `materialize` - `scripts/unique_frames.py`
  (`downloads/` -> `.scratch/` -> `img/`). `cluster` takes `cluster_target`.
- `dedupe` - `scripts/dedupe_images.py` on `downloads/` or `img/`
  (`--apply` optional for manual runs).
- `crop` - `scripts/crop_sweep.py` on `img/`.
- `enhance` - `rust-image-resizer` on `img/` with
  `--codec jpeg --jpeg-quality 8` (JPEG, not the tool's AVIF default: training
  wants JPG and an AVIF pass would force a second conversion at validate time).

## Chaining and preflight

- `POST /api/prep` preflights all requested stages up front (eager) and stops
  if any prerequisite is missing.
- A stage may rely on outputs of an earlier requested stage:
  `extract` satisfies `cluster` (`index.csv`), `cluster` satisfies
  `materialize` (`survivors.csv`), `materialize` satisfies `dedupe(img/)`, and
  `materialize` satisfies `crop`/`enhance` (`img/`).
- Stages auto-advance on success and stop on failure; chain failures are
  visible on the job row (`chain_error`).
- The post-download chain (`routers/download.py`) runs
  `extract -> cluster -> materialize -> dedupe(img, apply=True)` with
  non-eager per-stage preflight, then opens `datasets/<name>/img/`. Its dedupe
  stage deletes duplicate images and the Download page discloses that.
- Manual dedupe from the Dataset detail panel defaults to `dedupe_apply=false`
  (dry run) so destructive deletion is an explicit opt-in.
