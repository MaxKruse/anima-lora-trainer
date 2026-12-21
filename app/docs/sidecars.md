# Sidecar binaries (`app/bin/`)

`app/bin/` is gitignored. It holds two optional Rust sidecar binaries built
from the `tools/` submodules: `rust34-downloader.exe` (`download` component)
and `rust-image-resizer.exe` (`enhance` component). The source repos are
private GitHub repositories
(`git@github.com:MaxKruse/rust34-downloader.git`,
`git@github.com:MaxKruse/rust-image-resizer.git`). Both are first-party works
of the project owner (MaxKruse), redistributed under the MIT license when
bundled in release builds; `licenses/SIDECARS_LICENSE.txt` records that
confirmation of redistribution rights (docs/adr/0005). The 1.0 public clone
treats both as optional components: a clean public clone builds and runs the
app without them, with dataset download and the enhance prep stage disabled.
A release build with the private submodules checked out still builds and
bundles both, and the installer bundles `licenses/` (the three license texts
are required by `build.ps1`). `protocol.file.allow=always` is set in the
repo's local git config. A dev machine that clones them from local paths
(e.g. on E:) overrides the URLs locally - that is machine setup, not tracked
config.

## Availability

- The backend is the source of truth: `app/backend/capabilities.py` checks
  `config.BIN_DIR` for `rust34-downloader` and `rust-image-resizer` (with the
  platform-aware `.exe` suffix). `GET /api/capabilities` returns
  `{"sidecars": {"download": bool, "enhance": bool}, "missing": [...],
  "sidecars_dir": "..."}`; `missing` lists component ids (`download`, then
  `enhance`).
- A missing downloader makes `POST /api/download` answer 503 (Service
  Unavailable) for both dry runs and real runs; a missing resizer makes the
  `enhance` stage in `POST /api/prep` answer 503. No job is spawned. The
  detail says the component is not included in this build, that other prep
  stages, validation and training still work, and that the release build
  includes it when its sidecar sources are available.
- The frontend consumes `/api/capabilities`: the Download page disables its
  action with a notice, and the prep panel disables enhance. Loading or a
  failed capabilities request never disables anything (the backend 503 is the
  fallback).

## Building

`app/desktop/build.ps1` builds each sidecar only when its source is present
(`tools/<tool>/Cargo.toml`): `cargo build --release`, then copy
`target/release/<tool>.exe` to `app/bin/`. If the source is absent the build
prints a warning, removes a stale `app/bin/<tool>.exe` so it is not bundled,
and continues with that feature disabled. A cargo failure or a missing built
exe fails the build.

`pwsh -File app/desktop/build.ps1 -PreflightOnly` reports the sidecar sources
as present/missing without failing when they are absent and builds nothing.
Manual rebuild on a machine with the submodules: `cargo build --release`
inside `tools/<tool>/`, then copy `target/release/<tool>.exe` to `app/bin/`.

## Downloader behavior

- Dataset downloads need the user's own rule34.xxx API key and user ID (the
  source no longer contains a baked-in key). `POST /api/download` passes
  them to `rust34-downloader` as `RULE34_API_KEY` / `RULE34_USER_ID`
  environment variables; the downloader CLI also accepts `--api-key` /
  `--user-id` and fails with account-page instructions when they are
  missing. Get them at rule34.xxx **Account > Options > API Access
  Credentials**.
- Routes MP4s from query results through the `ws-cdn-video` CDN with a trailing
  `?post_id`. The `api-cdn-mp4` image CDN throttles videos to ~200KB/s vs
  ~11MB/s on the video CDN; the old query-mode path made video-heavy runs take
  hours.
- Skips already-downloaded files on re-runs by content name. The `NNNNNNNN_`
  sequence prefix shifts between runs, so a path-existence check re-downloaded
  them.
- Writes `<output>/download_job.json` (live status + downloaded/skipped/failed
  counts, `completed` on finish) - never in `--dryrun`.
- A directory is never a valid file-list input: input mode only switches to
  file mode for an existing *file*, so a bare query that shares its name with a
  query folder from a previous run still parses as a query.

Backend usage: `POST /api/download` builds the command in
`app/backend/routers/download.py`, and the image resizer is invoked by the
`enhance` prep stage (`app/backend/routers/prep.py`). Missing binaries answer
503 with the copy above (not 500).
