# Known limitations (Anima Studio 1.0)

This page lists what Anima Studio 1.0 does not do, and the constraints
users should expect. The frozen data, CLI and API contracts are in
[contracts.md](contracts.md); the manual release checks that cover the
platform and GPU paths are in [release-checklist.md](release-checklist.md).

## Platform and hardware

- **Windows 10/11 x64 only.** Linux and macOS are not supported for the
  desktop app in 1.0. The CLI scripts may run on other platforms, but that
  is unsupported for the app and not part of the 1.0 promise.
- **An NVIDIA GPU is required for training.** The setup checklist warns
  when no GPU or driver is detected; training itself needs CUDA. CPU-only
  training is not supported.
- **One GPU and one job at a time.** A second training job is rejected
  while one is running. There is no job queue: the stages of a stage plan
  execute sequentially in one training job continuing the same LoRA, and
  prep/download jobs are not queued either.
- **Windows long paths over 260 characters** require the OS
  `LongPathsEnabled` setting. Without it, deeply nested paths (including
  trash moves that lengthen a path) can fail.
- **The backend is localhost-only.** The web UI and JSON API listen on
  `127.0.0.1:10200`; there is no public server mode or remote access.

## Installation, models and updates

- **Base models are not bundled.** The three files (diffusion model, text
  encoder, VAE, about 5.4 GB total) are downloaded from
  [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)
  on Hugging Face. The app downloads them resumable and hash-verified from
  Settings > Base models, or they can be placed by hand.
- **About 15 GB of free disk space** is needed for the Python/CUDA
  environment plus the base models.
- **Updates are manual.** Settings > About checks the latest GitHub release
  and links to its release page; there is no in-app auto-updater. Updating
  means running the new installer, which installs in place and keeps the
  data folders.
- **Installers are unsigned.** Anima Studio 1.0 publishes unsigned
  installers, so Windows SmartScreen may show "Windows protected your PC";
  choose **More info** then **Run anyway** for a build you trust. Signing
  stays optional in the release workflow (PFX secrets can be added later)
  and needs no app changes. See [release.md](release.md).
- **Optional private sidecars.** Dataset download and the enhance prep
  stage need the `rust34-downloader` and `rust-image-resizer` binaries,
  which are built from private `tools/` submodules. Builds without them
  run with those features disabled (the API answers 503 and the UI
  disables the actions); release installers include the sidecars when the
  sidecar token/private sources are available. Both are first-party MIT
  works; redistribution rights are recorded in
  [licenses/SIDECARS_LICENSE.txt](../licenses/SIDECARS_LICENSE.txt).
- **Dataset downloads need your own rule34.xxx API key.** No shared key
  is bundled. Get your `api_key` and `user_id` from rule34.xxx **Account >
  Options > API Access Credentials** (check Generate New Key, Save) and
  add them in **Settings > Download defaults**. They are stored in
  `config.json` on this PC and redacted from diagnostics exports. Respect
  the rule34.xxx terms of service: since August 2025 every API request
  needs both values, the site allows one API key per account and limits
  API requests to 60 requests per 60 seconds. The download rate defaults
  to 60/min (54 effective with the downloader's 6-request headroom).

## Training and workflow scope

- **The Train page has no hyperparameter controls.** It shows and runs the
  recommended plan automatically; per-stage optimizers, schedulers, learning
  rates and explicit step counts are available through the CLI and API only.
  Default step budgets and the default type can still be changed in
  Settings. Learning rates (API, stage plan and CLI) must stay between
  0.00001 and 0.001. Auto step budgets are clamped between 600 and 2000 steps
  after batch-size scaling; explicit step counts are used as entered.
- **No training resume from checkpoints.** A run is complete only when its
  final stage output exists. An incomplete job restarts from scratch; stage
  outputs saved before a failure are results only, not resume state.
  Checkpoints saved at 50% and 75% are results/backups, not resume state.
- **Extreme aspect-ratio images are rejected at validation.** Anima's
  sd-scripts bucket builder derives a bucket from each image's pixel size;
  a bucket side outside 16-4096 px crashes the DiT positional embeddings or
  produces a zero-size bucket. Validation fails with the offending files
  listed; crop or remove them before training (the crop prep stage fixes
  them).
- **No image generation, preview or inference** in the app. Anima Studio
  trains and manages results; a separate consumer owns generation.
- **No captioning or model merging.** Captioning stays with external
  tools (the app edits existing captions in the lightbox only); model
  merging is not built in.
- **No cloud training, data sharing or hosting.** Everything runs locally
  on the machine; there are no new download sources beyond the sidecar's
  built-in source.
- **No telemetry or crash upload.** Diagnostics bundles are local and
  user-triggered (Settings > About or the backend error page), and never
  include datasets, images, captions or model weights.
- **Validation subset discovery** covers the `img/` root plus immediate
  subfolders only. Deeper nesting is not a training subset.
- **Dataset names**: existing dataset folders are accepted as-is by the
  backend path guard, while new dataset names created by the download flow
  must match `DATASET_NAME_PATTERN` (letters, digits, `_`, `-` and space,
  1-64 characters).

## Out of scope for 1.0

The explicit non-goals from the roadmap (section 4), so scope does not
creep:

- Multi-GPU, parallel jobs, or a job queue beyond the existing sequential
  stage plans. One GPU, one job at a time stays.
- Strategy UI in the app. Optimizers (`automagic3`, experimental `automagic5`,
  `adamw`, `adamw8bit`) and the AdamW schedulers are selectable per stage
  in Train; strategy stays CLI-only.
- Linux/macOS builds.
- Image generation, LoRA preview or inference in the app. A separate
  consumer owns that; 1.0 ships training and result management.
- Cloud training, dataset sharing or hosting, new download sources.
- Captioning (stays with external tools) and model merging.
- Telemetry or crash upload by default. Diagnostics stay local and
  user-triggered.
- Training resume from checkpoints (restart-from-scratch behavior is
  documented and stays).
- Public server mode; the backend remains localhost-only.

## Release verification still manual

Some release steps cannot be automated: the release installer download,
hash and optional signature check, SmartScreen behavior, a fresh NSIS
install, the WebView2/uv first launch, env sync progress, GPU checks, model
download cancel/resume/verify, a real GPU training run, close
gate/tray behavior, uninstall, and the 0.10.0 -> 1.0.0 in-place upgrade.
They are manual checklist items in
[release-checklist.md](release-checklist.md); the automated test map for
the rest is in that page's section 13.
