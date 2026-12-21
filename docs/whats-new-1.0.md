# What is new in Anima Studio 1.0

Anima Studio 1.0 is the first release that is complete and trustworthy for
someone who did not build it, on a clean Windows machine. This page
summarizes what changed since 0.10 and points at the detailed contracts and
limitations.

## Fresh install to trained LoRA inside the app

- A first-run setup checklist covers GPU, disk space, `uv`, WebView2, the
  Python environment, base models and the datasets folder, with one action
  per problem.
- The base model manager downloads the three files from
  `circlestone-labs/Anima` resumable and hash-verified, with live progress,
  clean cancel, disk-space preflight and actionable error messages.
- Training Start is gated on the same readiness checks the backend enforces,
  so missing models or an unusable environment are explained up front.
- A Settings page owns folders, download defaults, training defaults,
  About facts and the manual update check.
- Dataset download uses your own rule34.xxx API key and user ID (no
  shared key ships); Settings > Download defaults and the Download tab
  explain how to get them, and the Download tab documents rule34.xxx tag
  search syntax. Setup has a Rule34 API key warning check with the
  account-page steps, and the default rate is 60/min (54 effective) to
  respect the API's 60 requests per 60 seconds and one-key-per-account
  guidelines.

## Data safety

- Dedupe drops, dataset deletion and replaced crop-sweep images go to
  restorable `.trash/` batches instead of being unlinked.
- Dataset deletion requires the typed dataset name and lists what will be
  freed first.
- The dataset page shows per-area disk usage and free space, with confirmed
  cleanup actions that never touch final models, training configs or
  validation markers.
- A crop sweep can be undone with Restore originals.

## State that survives restarts

- Every job writes a persisted record and a size-capped log file; finished,
  failed, cancelled and interrupted jobs come back on the Jobs page after a
  backend restart.
- Training presets live in the backend instead of the WebView profile.
- Settings, jobs, presets and logs survive backend restarts and in-place
  upgrades.
- Export diagnostics produces a support zip (system facts, redacted config,
  recent logs, job records and log tails) without datasets, images,
  captions or weights.

## Release and distribution

- Windows 10/11 x64 only for 1.0.
- CI runs backend lint and tests, frontend typecheck/build/tests, desktop
  tests and the build preflight on Windows.
- The tag-triggered release workflow builds and publishes the installer,
  `SHA256SUMS.txt` and release notes, and can include the optional private
  sidecars via a token secret. Signing is optional; 1.0 installers are
  unsigned, so Windows SmartScreen may show its "Windows protected your
  PC" warning.
- A clean public clone builds and runs without the private sidecars;
  dataset download and the enhance stage disable gracefully when their
  binaries are absent.
- The installer bundles the MIT app license, the Apache-2.0 `sd-scripts`
  notice and the sidecar license, all summarized in Settings > About.
- Release builds no longer fall back to the build machine's checkout.
- Settings > About checks the latest GitHub release and opens the release
  page on request. There is no auto-updater in 1.0.

## Hardening

- CUDA out-of-memory failures offer a retry with half the batch size without
  re-running validation.
- Disk-full errors are classified consistently; downloads keep their
  partial files on errors, prep and validation writes are temp-and-replace
  with cleanup, and prep CLIs print an actionable hint.
- Cancelling works through every prep stage and the model download, with
  confirmation and cleanup (partial outputs, crop-sweep rollback, dedupe
  trash manifest, partial model file removal).
- A backend already on port 10200 is adopted only when its runtime root and
  data folder match; another Anima backend shows its identity, and a
  foreign listener shows a port-conflict page.
- Datasets with spaces, non-ASCII characters and long paths work; a moved
  dataset folder is reported as stale validation with a re-validate path.
- Large datasets and job histories are practical: single-walk dataset scans,
  grid and job-list paging, curve-free list polling, and a 1,000-image
  validation no longer overflows the coverage model.

## Usability and accessibility

- Job rows show stage, elapsed time, failure reason and progress without
  expanding; base model downloads report bytes and speed.
- Dataset cards show image count, validation state and last activity.
- Dialogs focus the safe action, trap focus, restore focus on close and
  handle Escape; all form controls have labels; color tokens pass a 4.5:1
  contrast check; animations respect reduced motion.
- The Jobs page reconnects a dropped stream with the last event cursor and
  batches high-volume logs.

## Read next

- [Known limitations](known-limitations.md)
- [Frozen 1.0 contracts](contracts.md)
- [Release process](release.md)
- [Release checklist](release-checklist.md)
