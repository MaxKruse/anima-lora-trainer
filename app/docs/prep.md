# Prep stages

Each stage is a tracked job (stdout is streamed to the Jobs page). Stage
commands are built in `app/backend/routers/prep.py`:

Dataset folder layout (`.scratch/`, `.trash/` batches and their manifest)
is part of the frozen contracts in
[../../docs/contracts.md](../../docs/contracts.md).

- `extract` / `cluster` / `materialize` - `scripts/unique_frames.py`
  (`downloads/` -> `.scratch/` -> `img/`). `cluster` takes `cluster_target`.
- `dedupe` - `scripts/dedupe_images.py` on `downloads/` or `img/`
  (`--apply` optional for manual runs). The app always passes
  `--trash --trash-dir <dataset>/.trash`: applying moves the duplicates
  into a restorable trash batch instead of unlinking (ADR 0004), and
  even the dry run gets the flag so its report matches what applying
  does. The CLI default (`--apply` alone) stays destructive.
- `crop` - `scripts/crop_sweep.py` on `img/`. Originals move to
  `<dataset>/.scratch/fullres/`; `restore_originals(img)` (exposed as
  `POST /api/datasets/<name>/restore-originals` and the dataset page's
  Restore-originals action) moves them back and parks the replaced crops
  in `.trash/`.
- `enhance` - `rust-image-resizer` on `img/` with
  `--codec jpeg --jpeg-quality 8` (JPEG, not the tool's AVIF default: training
  wants JPG and an AVIF pass would force a second conversion at validate time).
  Optional component (0.14): when the resizer binary is not in the build,
  `POST /api/prep` answers 503 with copy saying `enhance` is not included and
  other prep stages, validation and training still work; no job starts. The
  prep panel consumes `GET /api/capabilities` and disables the enhance stage
  with the same explanation, while loading or a failed capabilities request
  leaves it selectable (the backend still gives the clear 503).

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
  non-eager per-stage preflight, then opens `datasets/<name>/img/`. Its
  dedupe stage moves duplicates to `.trash/` and the Download page
  discloses that.
- Manual dedupe from the Dataset detail panel defaults to `dedupe_apply=false`
  (dry run) so the destructive run is an explicit opt-in.
- Optional sidecar stages (`enhance`, and `download` outside prep) answer 503
  instead of 500 when the component is absent; the check happens before any
  job is created and the same copy points at the release build including the
  sidecar when its sources are available (docs/sidecars.md).

## Confirmations (0.12 data safety)

- The prep panel confirms destructive stages before they start: the crop
  sweep states the image count/size it replaces and where the originals
  go; an applied dedupe scans first (`GET
  /api/datasets/<name>/dedupe-plan` - the same detection the stage runs)
  and shows the duplicate count and bytes moving to `.trash/`. A dedupe
  scan finding zero duplicates starts without a dialog.
- `GET /api/datasets/<name>/storage` reports per-area usage; the cleanup
  actions behind it (downloads, .scratch, checkpoints, finished work
  dirs) confirm with counts/bytes from `GET .../cleanup-plan?target=` and
  report freed bytes. Dataset deletion (`DELETE /api/datasets/<name>`)
  confirms with a typed name and a `GET .../delete-plan` listing.

## Failure safety and disk full (0.15)

- Validation's non-JPG conversion writes the JPEG to a hidden temp sibling
  and replaces the `.jpg` only after a successful save. A failed write
  removes the temp file, leaves the original image untouched, never exposes
  a partial `.jpg`, and keeps the existing warning plus False behavior.
- The crop sweep saves each crop to a temp sibling, moves the original into
  `.scratch/fullres/`, then atomically replaces it with the crop. If the
  final replace fails, the original is moved back from `fullres/`; failed
  temp files are removed. `crops.csv` is written via a temp file and
  replace, so a failed run keeps the previous CSV instead of truncating it.
- `unique_frames` writes stills, ffmpeg frame outputs, `contact_sheet.png`,
  `index.csv`, `survivors.csv` and `manifest.csv` through temp siblings and
  replace. A failed thumbnail extraction removes that source's partial
  frame files; other sources stay untouched.
- Trash moves clean up a partial destination when the move fails (source
  untouched), and a failed manifest write removes the temp manifest.
- On ENOSPC the prep CLIs (`unique_frames`, `crop_sweep`) print
  `error: disk full - free space and retry (...)` and exit non-zero; other
  OSErrors still propagate. The dataset page cleanup actions (downloads,
  .scratch, checkpoints, finished work dirs) can free space, and originals
  moved by the crop sweep stay restorable.

## Validation marker staleness (0.15)

The marker at `out/.validation.json` stores the resolved `img` path and the
dataset fingerprint. `scripts/validation_marker.py` is the single state check
shared by validation, the backend scanner and the training gate: a moved
dataset folder (`moved`), edited images or captions (`changed`), or
unusable/legacy markers (`invalid`/`unreadable`) are stale and training is
blocked until the dataset is validated again, which rewrites the stored path
and clears the stale state. Validation itself (JPG conversion, folder and
caption checks, marker format) is unchanged.

## Bucket-size guard

- Validation reads each image's pixel size and mirrors kohya's
  `BucketManager.select_bucket` with the app's `bucket_no_upscale=True`
  settings (`scripts/bucket_guard.py`). Images whose bucket has a side below
  16 px or above 4096 px (Anima's DiT positional-embedding limit) fail
  validation with one message naming the first offending images; no marker
  is written and training stays blocked until they are cropped or removed.
  The `crop` prep stage resamples every image into a safe bucket.
- Bucket-rebalance crop targets are capped at the same 4096 px side limit, so
  rebalancing a valid dataset cannot generate an unsupported bucket.

## Cancellation cleanup (0.15)

- Prep and model-download CLIs are Python children: the job manager sets
  `ANIMA_STUDIO_JOB_ID` and `scripts/cancel.py` polls
  `<ANIMA_DATA_DIR or repo>/jobs/<job-id>.cancel` (the same resolution as
  `scripts/train.py`; manual CLI runs have no job id and never cancel). Each
  prep CLI catches `Cancelled` in `main()`, prints
  `cancel requested - cleaning up` and returns 0; the job manager still
  marks the job cancelled because the cancel request set its event. Loops
  check cancellation per source, image, candidate and drop.
- `unique_frames extract` checks before starting and between sources: a
  cancel removes the thumbnail frames created in this run and never writes
  or overwrites `index.csv`. `cluster` checks per hashed candidate and per
  threshold: on cancel `survivors.csv` is not written (a previous file
  stays). `materialize` checks before and between jobs: it removes new
  output images created in this run plus temp files, writes no manifest or
  contact sheet, and does not delete pre-existing images (a pre-existing
  image overwritten in place cannot be restored; the warning is documented
  here).
- `crop_sweep` checks before each image and rolls the whole sweep back:
  processed originals move from `.scratch/fullres/` over their crops,
  dropped sources move back from `.scratch/dropped/`, temp files and the
  temp CSV are removed, `crops.csv` is restored to its previous bytes (or
  stays absent) and `img/` matches its pre-run state. If rollback cannot
  complete, originals stay safe in `.scratch/fullres/`, the CLI prints an
  error naming that folder and exits non-zero.
- `dedupe_images` checks during detection (a cancel means dry-run style exit
  0, no drops moved). With `--apply --trash` it checks before each drop
  move; a cancel finishes the trash manifest for the drops already moved
  (restorable via `restore_batch`) and leaves the remaining drops in place.
- The Rust `enhance` and dataset-download sidecars cannot observe the
  cancel file; the backend gives them the short non-cooperative grace (at
  most 2s) and tree-kills them. A cancelled prep stage stops the chain (no
  next stage starts; `chain_error` says `prep <stage> cancelled`), and a
  cancelled download never starts the post-download prep chain.
