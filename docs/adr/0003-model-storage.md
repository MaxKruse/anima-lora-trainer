# ADR 0003 - Base model storage location

Date: 2026-12-20 - Status: accepted (milestone 0.11)

## Decision

One default plus one override. The default models directory is
`<app data root>\models` for installed builds and `<repo>\models` for dev
checkouts; `models_dir` in `config.json` (settings UI) and the
`ANIMA_MODELS_DIR` environment variable override it. Precedence when the
backend resolves model paths:

1. `ANIMA_MODELS_DIR` env (dev/CLI override, set explicitly)
2. `settings.models_dir` (the user's configured folder; relative paths
   resolve against the config dir)
3. `ANIMA_DATA_DIR\models` (installed builds - the shell sets the variable)
4. `<repo>\models` (dev checkouts and manual runs)

`scripts/train.py` keeps its fail-fast `missing_base_models` check and README
instructions; it additionally honors `ANIMA_MODELS_DIR` so the paths it names
are the paths the app downloaded to. The subfolder layout under the models
directory is unchanged (`diffusion_model/`, `text_encoder/`, `vae/`), so
manual placement and the in-app manager agree.

## Consequences

- Installed builds no longer depend on the runtime root coinciding with the
  data dir for model resolution; the shell passes `ANIMA_DATA_DIR` (and
  `ANIMA_DATASETS_DIR`) explicitly. The shell deliberately does **not** set
  `ANIMA_MODELS_DIR`: that variable stays a dev/CLI override, and the
  backend re-resolves `settings.models_dir` from the config file per
  request, so a models-folder change applies without a restart (ADR 0001).
- Users who already placed models under `<repo>\models` in dev keep working
  (rule 4), and installed users who point `models_dir` at an existing folder
  (e.g. a shared drive) need no re-download (rule 2).
