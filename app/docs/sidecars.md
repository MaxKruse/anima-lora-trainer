# Sidecar binaries (`app/bin/`)

`app/bin/` is gitignored; binaries are built from the `tools/` submodules:
`rust34-downloader.exe` and `rust-image-resizer.exe`. The repos are tracked as
submodules under `tools/` with GitHub URLs
(`git@github.com:MaxKruse/rust34-downloader.git`,
`git@github.com:MaxKruse/rust-image-resizer.git`); `protocol.file.allow=always`
is set in the repo's local git config. A dev machine that clones them from
local paths (e.g. on E:) overrides the URLs locally - that is machine setup,
not tracked config.

Rebuild: `cargo build --release` inside the submodule, then copy
`target/release/*.exe` to `app/bin/`.

## Downloader behavior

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
`enhance` prep stage (`app/backend/routers/prep.py`). Missing binaries produce
a 500 with a rebuild hint.
