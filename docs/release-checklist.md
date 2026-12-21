# Release checklist (Anima Studio 1.0, Windows 10/11 x64)

Practical manual validation of a release build on a clean Windows 10/11
x64 machine. Normal use needs no terminal; verification commands are
included where they help. Installer, SmartScreen, optional signing, GPU, env-sync and NSIS
upgrade steps are **manual on the release machine** - the GPU training
step and the installer can be skipped on machines without an NVIDIA GPU
or a release build, but they must be checked before a public release.

Use the downloaded release assets: `Anima Studio_<version>_x64-setup.exe`
and `SHA256SUMS.txt`. Everything the app writes lives under
`%LOCALAPPDATA%\Anima Studio` (the install folder and the data root are
the same folder; the installer only overwrites the files it installed).
User-facing scope and limits: [known-limitations.md](known-limitations.md).
Frozen contracts: [contracts.md](contracts.md).

## 0. Pre-flight artifacts (release machine)

- [ ] Installer filename matches the release version
      (`Anima Studio_<version>_x64-setup.exe`).
- [ ] Installer SHA256 matches `SHA256SUMS.txt` (lowercase hash, two
      spaces, filename):

      ```powershell
      $file = "Anima Studio_<version>_x64-setup.exe"
      (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant()
      Get-Content SHA256SUMS.txt
      ```

      Or from Git Bash/WSL: `sha256sum -c SHA256SUMS.txt`.
- [ ] Signature status is as expected: unsigned installers (the 1.0
      default) report `NotSigned`; if the release workflow had signing
      secrets configured, status is `Valid`, the signer is the expected
      publisher (`mkruse.xyz`), and a timestamp is present:

      ```powershell
      (Get-AuthenticodeSignature -FilePath $file) |
          Format-List Status, SignerCertificate, TimeStamperCertificate
      ```

- [ ] SmartScreen behavior recorded: the unsigned installer shows
      "Windows protected your PC"; confirm that "More info" -> "Run
      anyway" works and the warning text is the expected one. If the
      installer is signed (optional), a new certificate may still show
      the warning until reputation builds; confirm the publisher name.
      Do not disable SmartScreen or Defender on the test machine.
- [ ] Release notes (CHANGELOG section) are present on the release page
      and match the installer version.

## 1. Clean machine and fresh install

Start from a freshly imaged Windows 10/11 x64 machine (or a new local user
profile) with no prior Anima Studio install and no `%LOCALAPPDATA%\Anima
Studio` folder. Confirm port 10200 is free.

```powershell
Test-Path "$env:LOCALAPPDATA\Anima Studio"          # must be False
Get-NetTCPConnection -LocalPort 10200 -ErrorAction SilentlyContinue
```

- [ ] Double-click the installer. It is a per-user NSIS install
      (`currentUser`, no administrator prompt) into
      `%LOCALAPPDATA%\Anima Studio`.
- [ ] Install completes without errors; the Start Menu entry and the
      "Apps & features" uninstall entry show Anima Studio `<version>`.
- [ ] No data subfolders (`datasets/`, `models/`, `venv/`, `logs/`) or
      `config.json` exist yet unless the app was launched once.

## 2. First launch

- [ ] **uv missing (optional negative test):** temporarily hide uv from
      PATH (`%USERPROFILE%\.local\bin`, `%USERPROFILE%\.cargo\bin`) on a
      fresh profile and start the app. The dedicated "uv is required"
      page appears with the winget/PowerShell install commands and
      **Retry**; the app never loops or crashes. Install uv, press
      Retry, and the app proceeds.
- [ ] **WebView2 missing (Windows 10 without Edge update):** the window
      cannot render without the WebView2 runtime. Confirm the runtime
      can be installed (Microsoft Edge or the Evergreen installer), and
      after the window opens verify the setup checklist shows the
      WebView2 check with the download action. On Windows 11 it is
      normally present.
- [ ] With uv and WebView2 present, the first launch shows "Setting up
      the Python environment" with live uv output. The first sync
      downloads the PyTorch/CUDA stack (several GB, one-time); later
      launches start in seconds. No separate console/terminal window
      appears during startup or the environment sync.
- [ ] While the sync runs, `%LOCALAPPDATA%\Anima Studio\logs\env-setup.log`
      grows and the setup page status keeps updating (no hang). Quitting
      during the sync is safe (the sync child is killed) and the next
      launch resumes.
- [ ] After a successful sync, `%LOCALAPPDATA%\Anima Studio\venv\.anima-sync-stamp`
      exists and matches the bundled `uv.lock` hash; the window
      navigates to the app on http://127.0.0.1:10200.
- [ ] The app's own state appears under `%LOCALAPPDATA%\Anima Studio`:
      `config.json`, `logs/backend-*.log`, `venv/`, `EBWebView/`.

## 3. Setup checklist and Settings

Open the first-run setup panel (Datasets page) and Settings. Every check
reports ok / warning / blocking with one next action.

- [ ] GPU: NVIDIA GPU and driver detected (missing GPU is a warning, not
      a training-gate block on this step).
- [ ] Disk: free space reported on the data drive; critically low space
      blocks, low space warns.
- [ ] uv: detected.
- [ ] WebView2: detected.
- [ ] Environment: ready; a stale environment (uv.lock changed) warns
      that it resyncs on next start.
- [ ] Models: blocking until all three base files are present; the
      action opens Settings > Base models.
- [ ] Datasets folder: writable.
- [ ] Settings saves: change a training default, close and reopen the
      app, and verify the value persists in `config.json`. Changing
      `dataset_dir` shows the restart-required notice; restarting the
      app uses the new datasets root.

## 4. Base models (manual on release machine if offline)

Settings > Base models downloads the three files under
`%LOCALAPPDATA%\Anima Studio\models` (resumable, size + SHA256
verified).

- [ ] Start a download. Progress is visible in the Jobs page.
- [ ] **Cancel:** cancel it in Jobs, confirm the dialog, and verify the
      job becomes cancelled, the current `.part` is removed, and
      already completed model files stay.
- [ ] **Skip:** start the download again; present files are skipped and
      the remaining files download.
- [ ] **Resume:** interrupt a download (network error or quit) and start
      it again; the kept `.part` resumes instead of restarting from zero.
- [ ] **Verify:** after completion all three files are `present` in
      Settings > Base models and in `GET /api/models`; a corrupted
      download fails verification rather than replacing a good file.
- [ ] **Manual placement fallback:** place the files by hand at
      `%LOCALAPPDATA%\Anima Studio\models\diffusion_model\anima-base-v1.0.safetensors`,
      `...\models\text_encoder\qwen_3_06b_base.safetensors` and
      `...\models\vae\qwen_image_vae.safetensors`; the registry shows
      them present without a download.
- [ ] The training gate is ready once disk, environment and models pass.

## 5. Dataset import and prep

- [ ] **Copy an existing dataset:** copy a folder with
      `img/<image>.jpg` plus matching `.txt` captions into
      `%LOCALAPPDATA%\Anima Studio\datasets\<name>` (or the configured
      datasets root). It appears on the Datasets page with image and
      caption counts.
- [ ] **Download (only when the download sidecar is in the build):**
      Download tab starts a dataset job; without the sidecar the feature
      is disabled with the "not included in this build" copy and no job
      starts. With the sidecar present: before credentials are saved, the
      Download tab explains how to get a rule34.xxx API key (Account >
      Options > API Access Credentials), disables Start, and
      `POST /api/download` answers 400; the Open rule34 account options
      button opens the account options page. Save your own API key and
      user ID in Settings > Download defaults; the password field masks
      the key, diagnostics redact it, and the job command/record do not
      contain it. Then confirm a dry run and a real download, the search
      syntax help on the Download tab, and that the post-download prep
      chain runs on completion. Verify the Setup section's Rule34 API key
      check turns from warning to ok after saving credentials, that the
      key-setup instructions show the account options URL and the 60
      requests per 60 seconds limit, and that the default download rate is
      60/min.
- [ ] Prep stages: dedupe (trash-backed, with confirmation counts),
      extract -> cluster -> materialize (media datasets), crop sweep,
      enhance (only when the enhance sidecar is present). Verify each
      stage advances the chain and a failure stops it with a clear error.
- [ ] Cancel during a running prep stage (Jobs, confirm dialog): the job
      is cancelled, the chain does not advance, and stage cleanup holds
      (unique frames removes this run's outputs, crop sweep rolls back
      from `.scratch/fullres/`, dedupe finishes its trash manifest).
- [ ] Restore originals is offered after a crop sweep and returns the
      originals to `img/`; replaced crops go to `.trash/`.

## 6. Validation

- [ ] Validate the dataset. The chip shows validated and
      `out/.validation.json` exists with the resolved `img` path and a
      fingerprint.
- [ ] Edit one caption or image: the state becomes stale with the
      "changed" reason; rename the dataset folder: stale with "moved";
      re-validate and the marker is rewritten and valid again.
- [ ] Validate a large dataset (1,000+ images, including batch size 2):
      it completes without an error or a 500 (covered automatically by
      `tests/test_performance.py`).
- [ ] Train page blocks Start until the dataset is validated and the
      readiness gate passes.

## 7. Tiny training run (manual on a GPU release machine)

- [ ] Start a character run with a small step budget (or a small
      dataset) from the Train page. Verify the job starts, logs stream,
      and step/loss/LR values update live.
- [ ] While running, press the window close button: the window is
      refused close and minimizes to the taskbar (not the tray). The
      tray icon shows **Show** / **Quit**.
- [ ] Cancel from the Jobs page (confirm dialog): the job becomes
      cancelled within the grace period and the process tree is gone.
- [ ] Start another run, then use tray **Quit** while it runs: the app
      and backend tree exit and port 10200 frees. Relaunch: the
      interrupted job appears in history as failed/interrupted with its
      persisted log, and a new job can start.
- [ ] Let a run complete: the dataset page lists the result
      (`out/<Name>.safetensors`, chart/config when present) and the
      files exist in `out/`; `training_config.json` sits next to the
      result and `.validation.json` is untouched.
- [ ] After training, the Jobs list still has the history row with the
      finished status and the log tail.

## 8. Diagnostics export

- [ ] Settings > About (or the error page's **Export diagnostics**
      button) produces a zip under
      `%LOCALAPPDATA%\Anima Studio\diagnostics\diagnostics-*.zip`.
- [ ] Open the zip: `facts.json`, `config.json`, recent
      `logs/backend-*.log`, `logs/env-setup.log` and job records/log
      tails are present; **no** dataset images/captions, model weights
      or `venv/` files are inside.
- [ ] From a checkout the same bundle builds without the server:
      `uv run --no-sync python -m app.backend.diagnostics`. The error
      page uses the bundled CLI (`uv run --frozen -m
      app.backend.diagnostics` with the app's venv and data root).
- [ ] Config secrets, if any, are redacted as `[redacted]`.

## 9. Update check (About)

- [ ] Settings > About shows the current version and runs one check on
      load; the **Check for updates** / **Check again** button works.
- [ ] With a newer release published, the latest version, update
      available state, release notes and selectable release URL appear;
      **Open release page** opens the allowlisted GitHub release URL in
      the default browser.
- [ ] Offline or a failed check degrades to a muted error with the
      releases page URL, never a crash or 500.
- [ ] Updates are manual: running the new setup exe installs in place.
      There is no in-app auto-updater.

## 10. Port 10200 conflict behavior

- [ ] Start a non-Anima program on port 10200 (for example
      `uv run --no-project python -m http.server 10200`), then start
      Anima Studio. The "Port 10200 is in use by another program" page
      shows what answered, **Retry** and **Export diagnostics**; the app
      never connects to it. Stop the program, press Retry, and the app
      starts normally.
- [ ] Start an Anima Studio backend from a different project/data folder
      on 10200, then start this window. The "Another Anima Studio
      backend is already running" page shows both identities
      (root/data/version/pid); nothing is adopted silently. **Retry**
      re-probes; **Use existing backend** connects explicitly; quitting
      the new window leaves the existing backend running.
- [ ] With a matching Anima backend already listening (same root and
      data dir), the window adopts it silently; quitting leaves it
      running.
- [ ] With a foreign listener, closing the window closes normally (the
      close gate never traps the window on a foreign listener).

## 11. Uninstall leaves data

- [ ] Close the app. Uninstall Anima Studio from Windows Settings >
      Apps (or the Start Menu uninstall entry).
- [ ] Installed program files are removed, but
      `%LOCALAPPDATA%\Anima Studio` remains and still contains:
      `datasets/`, `models/`, `venv/`, `config.json`, `logs/` (plus
      `presets.json`, `EBWebView/` and `diagnostics/` when present).
- [ ] Dataset images, validation markers, model weights and settings
      are byte-identical to before the uninstall.
- [ ] Reinstalling the same installer restores the app with the data
      intact (no setup and env sync of datasets/models needed beyond the
      normal env check).

## 12. In-place upgrade 0.10.0 -> 1.0.0 (manual on release machine)

Run this on a clean machine that still has 0.10.0 installed and real
data. The automated test `tests/test_upgrade_compat.py` builds a
0.10.0-era data root and exercises the startup/read paths, but the real
NSIS upgrade must still be run manually.

1. Install 0.10.0, set up models and env, create a dataset with images +
   captions, validate it, and note the 0.10 layout: `datasets/<name>/img`
   + `.txt`, `out/` with its validation marker, `models/` with the three
   base files, `venv/`, `logs/`, hand-written `config.json` (no
   `schema_version`, `dataset_dir` key possibly relative), and old
   repo-root `jobs/` artifacts if present.
2. Record a before snapshot (hashes and file lists) of `datasets/`,
   `models/`, `venv/`, `logs/`, `config.json` and the old repo-root
   `jobs/`; record the dataset validation state and the config keys.
3. Run the 1.0.0 installer **without uninstalling 0.10.0**. It upgrades
   in place and must not ask to remove user data.
4. Launch 1.0.0 and check:
   - [ ] About shows 1.0.0; the window connects on 10200.
   - [ ] `datasets/` still lists the dataset with the same images and
         captions; the validation marker is reported valid when it has a
         matching fingerprint, and an old marker without a fingerprint
         is flagged stale/invalid with a clear re-validate action;
         re-validating rewrites the marker and clears the stale state.
   - [ ] `models/` files are still present and the registry shows all
         three present (no re-download).
   - [ ] `venv/` and `logs/` are untouched by the installer; the env
         check accepts the existing environment (or warns that it
         resyncs on the next start if the lock changed) and
         `logs/env-setup.log` + old backend logs remain.
   - [ ] `config.json` is still readable; the first Settings save (or
         any backend write) adds `"schema_version": 1` and preserves
         legacy keys and `dataset_dir`; the datasets root resolves to
         the same folder as before (relative `dataset_dir` resolves
         against the config folder).
   - [ ] Changing a setting, saving a preset and restarting the app
         preserve the data and the new schema version.
   - [ ] Old repo-root `jobs/` artifacts are not deleted; the new jobs
         dir is `%LOCALAPPDATA%\Anima Studio\jobs` and existing files
         there survive startup.
   - [ ] `presets.json` absent reads as an empty preset list; the
         diagnostics export contains facts/config/logs and no dataset
         images or model weights.
   - [ ] A tiny training run (or stub run) still finds models, venv and
         the validated dataset; the dataset result in `out/` is still
         shown.

## 13. Automated coverage map

Run before every release; these replace only the non-manual parts of
this checklist.

- [ ] Python tests: `uv run --no-sync python -m pytest -q -k "not
      sign_ps1"`. `tests/test_sign_ps1.py` is opt-in
      (`ANIMA_RUN_SIGN_TEST=1`) because it trusts a throwaway certificate
      and raises a Windows confirmation popup; never run it in CI or a
      normal pass.
- [ ] Lint: `uvx ruff@0.17.8 check app/ scripts/`.
- [ ] Release tooling: `uv run --no-sync python -m pytest
      tests/test_version_sync.py tests/test_workflows.py`.
- [ ] Frontend (in `app/web`): `bunx tsc --noEmit`, `bun run build`,
      `bun test ./src`.
- [ ] Desktop Rust tests (in `app/desktop/src-tauri`): `cargo test`.
- [ ] Build preflight: `pwsh -File app/desktop/build.ps1
      -PreflightOnly`.
- [ ] `tests/test_clean_vm_workflow.py`: clean-install non-GPU path
      (fresh data root, preflight, settings, import, validate, stub
      training, history/log, diagnostics, presets, trash delete/restore,
      health identity).
- [ ] `tests/test_backend_restart.py`: real-process kill mid-training,
      restart on the same data dirs, history/logs/settings/dataset
      preserved and a new job completes.
- [ ] `tests/test_backend_sse.py`: stream replay/reconnect, large log
      volume and ring caps.
- [ ] `tests/test_upgrade_compat.py`: 0.10.0-era layout (legacy config,
      validation markers, models, stamp-less venv, logs, jobs,
      presets, diagnostics).
- [ ] `tests/test_performance.py`: 1,000-image scan/validate (including
      batch size 2), 200-row jobs list with curves on/off.
- [ ] `tests/e2e_desktop_shell.py`: built exe spawns a healthy backend
      with the right identity, writes logs, respawns after a backend
      kill and takes its tree down on exit (pops the window for ~30s;
      needs `cargo build --release`).
- [ ] `tests/test_api_route_coverage.py`: every `/api` route has an
      inventory entry mapped to existing covering tests.
- [ ] `tests/test_contracts_docs.py`: frozen artifact schema_version
      constants match the docs, `docs/contracts.md` and
      `docs/known-limitations.md` exist with the required statements, and
      all relative markdown links in the README and docs resolve.

Manual-only on the release machine: installer download/hash/
SmartScreen check (optional signature check), fresh NSIS install, WebView2/uv first
launch, env sync progress, GPU checks, model download cancel/resume/
verify, real training run, close gate/tray behavior, real uninstall and
the 0.10.0 -> 1.0.0 NSIS upgrade.

See [release.md](release.md) for CI, the tag-triggered release workflow,
optional signing secrets and version bumps.
