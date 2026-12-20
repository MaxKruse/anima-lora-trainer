# ADR 0002 - Base model download implementation

Date: 2026-12-20 - Status: accepted (milestone 0.11)

## Decision

A **small direct downloader** (Python stdlib `urllib`, no new dependency)
replaces `huggingface_hub` for the three base-model files. It runs as a normal
job (`python -m app.backend.model_download`), reusing the job manager, SSE log
streaming and cancel contract.

## Why not huggingface_hub

`huggingface-hub` is already a project dependency, so either option is cheap.
The direct client wins because:

- The roadmap wants per-file progress with downloaded/total bytes and speed,
  clean cancel, and resume of partial files. With a hand-rolled client the
  progress, resume (`.part` + HTTP `Range`) and cancel (poll
  `jobs/<job-id>.cancel`) semantics are exactly the app's, not the library's.
- `hf_hub_download`'s `local_dir` mode maintains its own `.cache/huggingface`
  bookkeeping inside the models folder and its resume/verification behaviour
  is opaque to the job's log stream.
- The HTTP layer is a single injectable function, so the whole downloader is
  unit-testable without network (the roadmap's CI requirement).

## Protocol

- Repo metadata: `GET https://huggingface.co/api/models/circlestone-labs/Anima/tree/main/<dir>`
  gives per-file `size` and the LFS `oid` (sha256). Fetch it live at download
  time and cache it briefly; never hardcode sizes or hashes (the repo can
  update). Offline metadata fetch degrades to size-only verification.
- File download: `GET .../resolve/main/<path>` (redirects to the CDN, which
  supports `Range`). Write to `<target>.part`, resume with
  `Range: bytes=<n>-` when the server answers 206, restart on 200.
- Verification: streaming sha256 while writing when the LFS oid is known;
  compare size first, then hash. Mismatch deletes the file, retries once,
  then fails with a clear message. Pre-existing complete files are verified
  by size and skipped.
- Error copy is classified: DNS/socket (network/proxy), 404 (repo moved or
  renamed), 401/403 (access), ENOSPC (disk full).

## Addendum (0.15): cancel cleanup

An explicit cancel (`jobs/<job-id>.cancel`) removes the `.part` file for the
file being downloaded when the downloader sees it, before or during the
stream. Files that already completed stay on disk, the CLI prints
`[models] cancel requested - partial download removed` and exits 0. Network
failures, write errors (for example ENOSPC) and interrupted runs still keep
`.part` for resume as described above; verification failures still delete it.
