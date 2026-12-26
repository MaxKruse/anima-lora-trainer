# Desktop shell (`app/desktop/`)

Anima Studio 1.0 targets Windows 10/11 x64 only (docs/adr/0005); Linux and
macOS are unsupported for the desktop app.

The frozen 1.0 data layout and schema versions are in
[../../docs/contracts.md](../../docs/contracts.md); user-facing limits are
in [../../docs/known-limitations.md](../../docs/known-limitations.md).

Tauri v2 shell under `src-tauri/`; the backend supervisor is split into
`src-tauri/src/main.rs` (app/window/tray setup and close gate), `state.rs`
(shared statics and `Backend`), `runtime.rs` (root resolution, app paths,
logging, close-gate job probe), `health.rs` (backend health identity probe,
classification, path matching and the post-spawn health wait), `supervisor.rs`
(spawn, respawn, env sync), `diagnostics.rs` (support-bundle export for the
error pages), `console.rs` (silent console-child creation) and `pages.rs`
(HTML status/error pages). Keep the lifecycle invariants below when touching
them.

The release shell uses the Windows GUI subsystem, and every console child it
spawns with `std::process::Command` (`uv sync`, diagnostics export, taskkill)
goes through `console::hide_console` (`CREATE_NO_WINDOW`), so starting the app
or exporting diagnostics never flashes a console window. Commands spawned
through the Tauri shell plugin (the backend and its taskkill teardown) are
already created with `CREATE_NO_WINDOW`.

## Startup and supervision

1. Resolve what this window would use (runtime root + app data dir), then
   probe `/api/health` on `:10200`. The backend answers with its identity
   (`service`, `version`, `pid`, `project_root`, `data_dir`, `datasets_dir`,
   `jobs_dir`; see `docs/backend.md`). An Anima Studio backend already
   listening (manual run, or left over from a force-killed instance) is
   **adopted** silently only when `project_root` and `data_dir` both match
   this window's resolved runtime root and app data dir; quitting then leaves
   that process alone. An Anima Studio backend with different folders shows
   the "already running" page with the running backend's root/data/version/pid
   and this window's own root/data: **Retry** plus an optional **Use existing
   backend** button, and copy to quit the other instance or use the same
   folders. The shell never silently connects to a different-root backend.
   Any other listener (non-Anima service, non-JSON or wrong `service` answer,
   HTTP error, or a timeout) shows the port-conflict page with what answered
   and **Retry** (plus the diagnostics export); a timeout never fights for
   the port. With nothing listening, startup continues at step 2.
   The probe timeout is 3 seconds: Windows can take about 2 seconds to
   refuse an unbound loopback port, and a shorter timeout would mistake
   "nothing is listening" for a hung foreign listener and block startup.
2. Otherwise use the runtime root resolved before the probe, in order: `ANIMA_ROOT` env -> CWD if it
   holds `scripts/train.py` + `pyproject.toml` + `uv.lock` and is not one of
   the bundled resource candidates (compared canonically) -> bundled resources
   -> debug-only `C:\Dev\anima-lora-trainer` fallback (not compiled into
   release builds) -> none, which shows the existing backend error page.
   Release builds never resolve the build machine's checkout path.
3. Require **uv** (PATH scan, then `%USERPROFILE%\.local\bin` / `.cargo\bin`).
   Missing uv shows a dedicated page with winget/PowerShell install
   instructions + Retry; never a crash loop.
4. Spawn the backend, wait for `/api/health` to answer with the identity of
   the child just spawned (same runtime root and handed-over data dir, so a
   listener that grabs the port after the probe is not adopted by accident).
   Child exit is detected via the shell event stream closing. Then navigate
   the window to `http://127.0.0.1:10200/?v=<launch timestamp>` so the
   WebView2 cache cannot replay the previous UI after an in-place upgrade
   (`runtime::backend_url_uncached`). The backend also serves the HTML shell
   with `Cache-Control: no-store`.
   The backend child receives `ANIMA_DATASETS_DIR` (resolved from
   `config.json`, created if absent), `ANIMA_DATA_DIR` (the app data root -
   the backend resolves the models directory from it, settings first; the
   shell deliberately never sets `ANIMA_MODELS_DIR`, so a settings change
   applies without a restart - docs/adr/0001/0003) and `ANIMA_APP_VERSION`
   (the crate version; the About panel shows it).
5. Watch the child: a crash is respawned with 2/4/8s backoff, up to
   `MAX_FAILED_STARTS` (3) starts that do not stay healthy >=30s. After that
   the webview shows an error page with a **Retry** button (`retry_backend`
   command; needs `withGlobalTauri: true` in `tauri.conf.json`).

## Self-contained install

`tauri.conf.json` bundles the runtime as resources (`scripts/`, `sd-scripts/`,
`app/backend/`, `app/web/dist/`, `app/bin/`, `licenses/`, `pyproject.toml`,
`uv.lock`, placed under the resource dir; resource paths are relative to
`src-tauri/`, so the repo root is `../../../`). `licenses/` carries the
required license texts (app MIT, sd-scripts Apache-2.0, sidecar MIT; see
`licenses/README.md`). `app/bin/` may be empty in a public build: the
two Rust sidecars are optional components, and a build without them disables
dataset download and the enhance prep stage (docs/sidecars.md).

- Bundled root: the shell owns the environment. It runs
  `uv sync --project <root> --frozen` into `<app data>\venv`
  (`UV_PROJECT_ENVIRONMENT`) before every start. First run downloads the
  PyTorch/CUDA stack (~3-4 GB, one-time); the setup page streams uv output live,
  log at `<app data>\logs\env-setup.log`, 30-minute cap, quit-safe via
  `SYNC_CHILD` + taskkill. Then it runs
  `uv run --frozen -m app.backend.main` (frozen: the installed lock is never
  rewritten).
  After a successful sync the shell writes `<venv>\.anima-sync-stamp` with
  the sha256 of `uv.lock` (`file_sha256`/`write_sync_stamp` in
  `runtime.rs`); the backend's env preflight compares it against the
  current lock to flag a stale environment. A stamp-less venv (dev
  checkouts) is checked by existence only.
- Dev roots (`ANIMA_ROOT` / CWD / debug-only default) keep the old behavior:
  plain `uv run -m app.backend.main` maintains the repo's own `.venv`.
- Gotcha: the install dir itself passes the CWD check (bundled resources
  include all three markers), so resolution compares CWD with the bundled
  candidates. When CWD is the install/resource dir (same canonical path) the
  app takes the bundled path: the shell owns the venv under app data and runs
  `uv sync` before start, even when launched from its own dir. A release exe
  run from a checkout with a different runtime-root CWD keeps the dev-style
  `.venv`. Release builds have no compiled-in default checkout path; when no
  source resolves, the existing error page is shown.
- `build.ps1` preflights the build inputs before doing anything:
  - Required runtime sources: `scripts/train.py`,
    `sd-scripts/anima_train_network.py`, `app/backend/main.py`,
    `pyproject.toml`, `uv.lock`; required frontend source:
    `app/web/package.json` plus `app/web/src`; required license texts:
    `licenses/ANIMA_STUDIO_LICENSE.txt`, `licenses/SD_SCRIPTS_LICENSE.txt`
    and `licenses/SIDECARS_LICENSE.txt`.
    `bun` is required; `cargo` is required only when a sidecar source is
    present (`tools/<tool>/Cargo.toml`). Sidecar sources are optional: they
    are reported present/missing and never fail preflight.
  - `pwsh -File app/desktop/build.ps1 -PreflightOnly` runs those checks only,
    builds nothing, works on a clean public clone without `app/web/dist`,
    `app/bin` or `tools/`, prints a summary and exits 0/1.
  - Full build: frontend (`bun install`, `bun run build`), then each sidecar
    whose source exists (`cargo build --release`, copy the exe; a cargo
    failure or missing exe fails the build). An absent sidecar source prints
    a warning, removes any stale `app/bin/<tool>.exe` so it is not bundled,
    and continues with that feature disabled. `app/bin/` is created even when
    empty. The resource preflight then requires the runtime sources, the
    license texts and `app/web/dist/index.html` but not sidecar exes,
   followed by `tauri build`. A non-zero `tauri build` exit fails the script
   (a stale installer is never reported as done); the installer path is
   printed at the end.
- The 5.4 GB base models are **not** bundled: `scripts/train.py`
  (`missing_base_models`) fails fast listing the exact absolute paths that are
  missing; the user places them by hand per the README first-run section.

## Logs and close behavior

- Each backend generation's stdout/stderr plus supervisor lifecycle markers
  (start/healthy/exit/respawn) are tee'd to
  `%LOCALAPPDATA%\Anima Studio\logs\backend-<epoch>-gen<N>.log` (last 10 kept)
  - the first place to look when the app misbehaves after a training run.
  Job records and per-job logs, settings, presets and diagnostics live under
  the same data root ([../../docs/contracts.md](../../docs/contracts.md)).
- Window close **quits** the app (backend torn down via `RunEvent::Exit` ->
  `teardown_child` -> `taskkill /F /T`, since a plain kill orphans the Python
  child holding the port) - unless a job is starting/running, in which case
  close is refused (`ExitRequested` -> `prevent_exit` + **minimize**): the
  window stays in the taskbar, never in the tray. The tray icon (Show/Quit,
  left-click restores a minimized window) exists only as the force-quit path
  while jobs run. The close gate checks `/api/health` first: only an
  `anima-studio` identity leads to the `/api/jobs` check, while connection
  refused, a foreign listener, a non-JSON or wrong-service answer closes
  normally (a foreign listener must never trap the window). A timeout stays
  conservative and blocks the close.
- Single instance; placeholder start page in `app/desktop/public/index.html`.
- Build: `bunx @tauri-apps/cli build` (NSIS, per-user install); dev: `cargo run`
  in `src-tauri/`.

## Data locations

- **Dataset location**: resolved from
  `%LOCALAPPDATA%\Anima Studio\config.json` (key `dataset_dir`; relative paths
  resolve against the config dir) and handed to the backend as
  `ANIMA_DATASETS_DIR`; default `%LOCALAPPDATA%\Anima Studio\datasets`. The
  backend (`config.py`) honors the variable and falls back to the repo's
  `datasets/` when absent (manual runs). Since 0.11 the backend owns
  `config.json` (versioned, written through `PUT /api/settings` -
  docs/adr/0001-config-ownership.md); the shell only reads it, so
  `resolve_dataset_dir` must keep tolerating the added keys.
- **App data root**: everything the app writes lives under
  `%LOCALAPPDATA%\Anima Studio` - the same folder the NSIS installer uses
  (productName). Contents: `datasets/`, `models/` (when not overridden),
  `logs/` (`backend-*.log` last 10 plus `env-setup.log`), `venv/` with
  `.anima-sync-stamp`, `jobs/` (`<job-id>.json`, `logs/<job-id>.log`,
  `*.cancel`), `config.json`, `presets.json`, `diagnostics/`, and
  `EBWebView/` (WebView2 cache; the live profile is `EBWebView/EBWebView/`).
  The full contract is in [../../docs/contracts.md](../../docs/contracts.md).
  The shell computes the root in `app_data_dir()`
  (`runtime.rs`) from
  `LOCALAPPDATA`; Tauri's identifier-based app data dir
  (`%LOCALAPPDATA%\xyz.mkruse.anima-studio`) is deliberately unused.
- The window is created programmatically in `main.rs` (`tauri.conf.json` has
  `"windows": []`) so its webview can carry an absolute `data_directory`;
  Tauri otherwise forces the WebView2 cache into the identifier's data dir,
  and the config only accepts relative paths under `%LOCALAPPDATA%\<window
  label>`.
- The base models live in `<app data>\models` for installed builds: the
  backend resolves them from the settings `models_dir`, then
  `ANIMA_DATA_DIR\models`, then the repo's `models/` (docs/adr/0003), and
  passes `ANIMA_MODELS_DIR` to training jobs so `scripts/train.py` finds
  exactly what the in-app model manager downloaded. They are not bundled;
  the Settings page downloads them (resumable, verified) or the user places
  them by hand per the README first-run section.

## Release verification

The manual clean-machine checklist for a release (installer hash and
Authenticode signature, SmartScreen, fresh per-user install, first
launch and env sync, setup checks, model download, dataset prep,
training close gate/tray behavior, diagnostics, port conflict pages,
uninstall leaving data and the 0.10.0 -> 1.0.0 in-place upgrade) is in
[../../docs/release-checklist.md](../../docs/release-checklist.md).
The user-facing limits are in
[../../docs/known-limitations.md](../../docs/known-limitations.md) and the
frozen contracts in [../../docs/contracts.md](../../docs/contracts.md).
`tests/test_clean_vm_workflow.py` covers the non-GPU backend happy path;
`tests/test_upgrade_compat.py` covers the old-data-root read paths;
`tests/e2e_desktop_shell.py` covers the built shell's supervision.
