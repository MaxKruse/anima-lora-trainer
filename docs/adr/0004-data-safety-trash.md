# ADR 0004 - Data safety via in-app .trash batches

Date: 2026-12-20 - Status: accepted (milestone 0.12)

## Decision

Destructive operations the app performs are trash-backed, confirmed with
counts, or blocked - never silent unlinks. The trash is an in-dataset
(or datasets-root) `.trash/` folder of timestamped batches, implemented
once in `scripts/trash.py`:

- `dedupe --apply` from the app (and `--trash` from the CLI) moves the
  drops into `<dataset>/.trash/batch-<ts>-<hex>/` instead of unlinking.
  The CLI default (`--apply` alone) stays destructive for backward
  compatibility; the backend always passes `--trash --trash-dir`.
- `DELETE /api/datasets/<name>` moves the whole dataset folder into
  `<datasets root>/.trash/batch-*/` after a typed-name confirmation and
  a plan listing what will be freed.
- `restore-originals` (undoing a crop sweep) parks the replaced crops in
  the same batches instead of overwriting them.
- Every batch carries a `manifest.json` (base directory relative to the
  trash root's parent, per-entry rel paths, bytes), and
  `restore_batch` moves everything back without ever overwriting a
  re-created target (conflicts are reported, not resolved by deletion).

Cleanup actions that genuinely free space (downloads/, .scratch/,
checkpoints, finished work dirs) are real deletes - trashing them would
double the disk usage they exist to reclaim - but each runs only behind
a confirmation dialog computed from a plan endpoint (counts, bytes,
warnings, blockers) and reports freed bytes afterwards. The protected
result files (final `.safetensors`, `training_config.json`,
`.validation.json`) sit at `out/` root, outside every cleanup target.

The Windows Recycle Bin was considered and rejected: it needs a shell
API per volume (COM/ctypes on Windows), cannot be exercised by the head
test suite, fails silently for paths outside the user profile, and gives
no manifest to restore from. A `.trash/` batch is testable, volume-
independent, and moves with the dataset.

## Consequences

- No delete the app performs is unrecoverable while the trash still
  exists; the storage panel shows `.trash/` size so the cost is visible,
  and emptying it is the user's explicit file-manager action.
- The datasets-root listing skips dot-folders, so `.trash/` never shows
  up as a dataset; image counts and the validation fingerprint only ever
  see `img/`, which trash batches never live inside.
- `scripts/trash.py` is the single mechanism; CLI and backend share it,
  so a batch trashed from either side restores the same way.