# Anima Studio

Anima Studio is a Windows desktop app for creating Anima character, style
and concept LoRA models end to end: download or import a dataset, prepare
and validate it, train a LoRA with the app's recommended plan, and monitor the jobs. The repo
also ships the command line trainer (`scripts/train.py`) and the dataset
prep utilities.

**Scripts only?** [README_SCRIPTS.md](README_SCRIPTS.md) is the minimal
clone-to-trained-LoRA quickstart (CLI workflow, no GUI).

## Requirements

- **Windows 10/11 x64.** Linux and macOS are not supported for the app in
  1.0; the CLI scripts may run elsewhere, unsupported.
- **NVIDIA GPU** with a recent driver. Training needs CUDA; the setup
  checklist warns when no GPU or driver is detected.
- **[uv](https://docs.astral.sh/uv/)** package manager. The app shows
  install instructions on first run if it is missing.
- **WebView2 runtime** (normally present on Windows 10/11 with Microsoft
  Edge; the setup checklist links the download if it is missing).
- **About 15 GB free disk** for the Python/CUDA environment plus the base
  models (~5.4 GB, not bundled).
- **Internet access** for setup downloads, base models and (when the
  download sidecar is included) dataset downloads.

## Install

1. Download the latest release installer from
   [GitHub Releases](https://github.com/MaxKruse/anima-lora-trainer/releases)
   (`Anima Studio_<version>_x64-setup.exe`, with `SHA256SUMS.txt` on the
   release page).
2. Run the installer. It is a per-user install into
   `%LOCALAPPDATA%\Anima Studio` and needs no administrator prompt.
3. Release installers are unsigned, so Windows SmartScreen may show
   "Windows protected your PC"; choose **More info** then **Run anyway**
   for a build you trust. Optional signing can be added to the release
   workflow later; the app itself needs no change.
4. On first launch the app sets up its Python environment with uv and
   shows live setup progress. The first sync downloads the PyTorch/CUDA
   stack (several GB, one-time); later launches start in seconds.

## First run

A setup checklist on first start walks through GPU, free disk space, uv,
WebView2, the Python environment, base models and the datasets folder.
Each check reports ok / warning / blocking with one next action; the same
checklist is in **Settings > Setup**.

- **Base models:** open **Settings > Base models** and download the three
  files. The download is resumable and size/SHA256 verified. You can also
  place the files by hand (then press Re-check) in the models folder:

  | Model | Folder under models | File | Hugging Face path under `split_files/` |
  | --- | --- | --- | --- |
  | Diffusion model | `diffusion_model/` | `anima-base-v1.0.safetensors` | `diffusion_models/anima-base-v1.0.safetensors` |
  | Text encoder | `text_encoder/` | `qwen_3_06b_base.safetensors` | `text_encoders/qwen_3_06b_base.safetensors` |
  | VAE | `vae/` | `qwen_image_vae.safetensors` | `vae/qwen_image_vae.safetensors` |

  The source is [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima).
- **Folders:** set the datasets and models folders in **Settings > Folders**.
  The default datasets folder is `%LOCALAPPDATA%\Anima Studio\datasets`.
  Changing the datasets folder needs an app restart (the app says so);
  changing the models folder applies without one.

## Using the app

The navigation has **Datasets**, **Download**, **Train**, **Jobs** and
**Settings**.

- **Import or download a dataset.** Use **New dataset** on the **Datasets**
  tab to create an empty dataset folder (`img/` and `out/`) and open it so
  you can add your own images and matching `.txt` captions. The **Download**
  tab imports from rule34.xxx when the download component is included in
  your build; pick an existing dataset (to add more files to it) or type a
  new name, enter the query and max files. When the download finishes, the
  prep pipeline prepares unique frames into `img/` automatically.
  Dataset downloads use [rule34.xxx](https://rule34.xxx) and need **your
  own** API key and user ID; the app does not ship a shared key. To get
  them, sign in to rule34.xxx, open **Account > Options** (or
  <https://rule34.xxx/index.php?page=account&s=options>), under **API
  Access Credentials** check **Generate New Key** and click **Save**, then
  copy the `api_key` and `user_id` into **Settings > Download defaults**.
  Keep both private. rule34.xxx allows one API key per account and 60
  requests per 60 seconds; the default download rate is 60/min (54
  effective with the downloader's headroom). Setup and Settings show the
  Rule34 API key status, the account-page steps and the API limits; the
  Download tab also shows the setup notice when credentials are missing.
  - Search with rule34.xxx tag syntax, joining tags with `+` (or spaces):
    `1girl+blonde_hair` or `artist:some_artist+character:some_character`.
    Every tag must match; `-tag` excludes, `(cat~dog)` matches either,
    `*_hair` is a wildcard, and `user:name` filters by uploader. The
    `tags=` prefix is optional.
  - Meta tags filter and sort posts: `score:>500` keeps posts above score
    500, `sort:score` orders by score (highest first), `width:>=1024` sets
    a minimum width and `id:>5000000` keeps newer uploads. Combine them with
    normal tags, e.g. `1girl+blonde_hair+score:>500+sort:score`. The
    Download tab shows the full syntax guide.
  - Commas separate independent searches: `tags=foo,tags=bar+baz`. A
    rule34.xxx listing URL also works as input.
- **Prepare and validate.** Open a dataset to view its images and edit
  captions. Use **Open folder** to manage image files yourself (the app
  also shows the grid and caption editor). **Validate** the dataset;
  training needs a valid validation marker, and editing or moving the
  dataset makes it stale until you validate again. Prep stages from earlier
  versions (dedupe, crop sweep, enhance) remain available through the CLI
  scripts; the post-download pipeline still runs automatically.
- **Train.** On **Train**, pick the dataset, type (character, style or
  concept) and an optional LoRA name. Batch size is picked automatically
  from the dataset image count. The recommended plan is an AdamW cosine
  base stage with warmup steps set to 2% of that stage, followed by a
  50-step Automagic5 finishing pass; learning rates and the step budget are
  filled in for you. The Train page has no hyperparameter controls: the
  plan shown there is exactly what runs. Per-stage settings are available
  through the CLI and API. Default step budgets can be changed in Settings.
  Start is blocked until the dataset is validated and the environment and
  base models are ready. Only one training job runs at a time.
- **Monitor.** The **Jobs** tab shows each job's progress, stage, short
  failure hint, and buttons for **Open folder**, **Cancel** and (after an
  out-of-memory failure) retrying with a smaller batch size. Job history is
  kept across restarts.
- **Find results.** Final models, training charts and training configs are
  written to the dataset's `out/` folder; use **Open folder** on the Jobs
  row or the dataset page.
- **Settings > About.** Shows the app version and license facts, checks
  for a newer release (the check only opens the release page; updates are
  installed by running the new installer), and exports a diagnostics
  bundle. The export is also available on the backend error page.

Closing the window is refused while a job is running (the window minimizes
instead). Quit from the tray icon to stop the app; quitting kills an
in-flight job.

## CLI quickstart

The command line workflow uses uv and the scripts in this repo. Full
instructions, utility scripts and examples are in
[README_SCRIPTS.md](README_SCRIPTS.md); the frozen flags and output
contracts are in [docs/contracts.md](docs/contracts.md).

```bash
git clone https://github.com/MaxKruse/anima-lora-trainer.git
cd anima-lora-trainer
git submodule update --init sd-scripts
uv run python scripts/setup_env.py   # picks the CUDA wheel index for your GPU
uv sync

uv run python scripts/train.py --type character --dataset datasets/my-char/ --validate
uv run python scripts/train.py --type character --dataset datasets/my-char/
```

A dataset is a folder with `img/` (images plus matching `.txt` captions);
`out/` is created automatically. Validation is mandatory before training.
The CLI finds base models under `models/`, or in `ANIMA_MODELS_DIR` when
set (point it at the app's models folder, default
`%LOCALAPPDATA%\Anima Studio\models`, to share the files the app
downloaded). Cancel a CLI run by creating `jobs/<Name>.cancel` in the
checkout.

## Data location and backup

Everything the app creates lives under `%LOCALAPPDATA%\Anima Studio`:
datasets, base models, logs, the Python environment, settings, presets,
job history and diagnostics. Back up that folder (at least the datasets,
models and settings) to keep your work. Upgrades install in place and
leave the data alone. Uninstalling removes the installed program files but
keeps the non-empty data folder; reinstalling the app restores it with
your data intact.

## Getting help

- **Diagnostics:** export a support bundle from **Settings > About** (or
  the backend error page). It is saved under
  `%LOCALAPPDATA%\Anima Studio\diagnostics` and contains system facts, the
  config with secrets redacted, recent backend logs and job records/log
  tails. It never contains datasets, images, captions or model weights.
- **Logs:** `%LOCALAPPDATA%\Anima Studio\logs` holds
  `backend-<epoch>-gen<N>.log` (last 10 kept) and `env-setup.log`; job logs
  are readable in the app and stored in the jobs folder.
- **Read next:** [What is new in 1.0](docs/whats-new-1.0.md),
  [Known limitations](docs/known-limitations.md),
  [frozen 1.0 contracts](docs/contracts.md),
  [release checklist](docs/release-checklist.md) and
  [CLI quickstart](README_SCRIPTS.md).
- **Report a problem or ask:** open an issue at
  [github.com/MaxKruse/anima-lora-trainer/issues](https://github.com/MaxKruse/anima-lora-trainer/issues).
  Attach the diagnostics bundle when it is safe to do so.

## Contributing and building from source

Release engineering (CI, the tag-triggered workflow, optional signing and
version bumps) is documented in [docs/release.md](docs/release.md). The
agent and project conventions are in [AGENTS.md](AGENTS.md).

```powershell
# Validate build inputs only (no build)
pwsh -File app/desktop/build.ps1 -PreflightOnly

# Full build: frontend, optional sidecars, desktop shell, NSIS installer
powershell -ExecutionPolicy Bypass -File app/desktop/build.ps1
```

The installer lands in `app/desktop/src-tauri/target/release/bundle/nsis/`.
A clean public clone builds without the private sidecar submodules; those
features are disabled in that build.

## License

Anima Studio and the scripts are MIT licensed (see [LICENSE](LICENSE)).
The bundled `sd-scripts` training engine is Apache-2.0; optional sidecar
binaries are MIT and first-party works of the project owner. The bundled
license texts are listed in [licenses/README.md](licenses/README.md).
