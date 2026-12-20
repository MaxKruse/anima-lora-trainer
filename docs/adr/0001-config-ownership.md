# ADR 0001 - Config ownership and the settings store

Date: 2026-12-20 - Status: accepted (milestone 0.11)

## Decision

The **backend is the single writer** of `<app data>\config.json` at runtime;
the desktop shell only **reads** it at startup to wire the environment
(`ANIMA_DATASETS_DIR`, and from 0.11 on `ANIMA_DATA_DIR` + `ANIMA_MODELS_DIR`).
The file gains a `schema_version` (first version: 1) and is managed through
`GET/PUT /api/settings` with strict validation (unknown keys or wrong types
are 400s) and atomic writes. Keys the app does not own are preserved verbatim
on every write; a hand-written config without `schema_version` is accepted as
version 1.

## Startup order and folder changes

1. Shell start: read `config.json` -> resolve `dataset_dir` (relative paths
   resolve against the config dir) -> spawn the backend with
   `ANIMA_DATASETS_DIR`/`ANIMA_DATA_DIR`/`ANIMA_MODELS_DIR`.
2. Backend start: `ANIMA_DATASETS_DIR` env wins; without it, fall back to
   `settings.dataset_dir`, then the repo's `datasets/` (manual dev runs).
3. Changing `dataset_dir` in the app **requires an app restart**: the
   backend's datasets root is fixed at startup. `PUT /api/settings` answers
   with `restart_required: ["dataset_dir"]` and the UI says so. The backend
   creates the new folder immediately so the restart lands on a ready path.
4. Changing `models_dir` takes effect without a restart: the model manager and
   the training gate re-read settings per request, and training jobs receive
   `ANIMA_MODELS_DIR` at spawn time.

## Consequences

- One writer during runtime means no file-locking or merge logic; the shell's
  read-only parser must tolerate the added keys (it already ignores unknown
  keys).
- `config.json` stays a flat, human-readable JSON file; `schema_version` is
  the migration hook for later versions.
