"""Resumable base-model downloader, run as a job.

    python -m app.backend.model_download (--keys k1,k2 | --all-missing)
                                          [--models-dir DIR]

Progress goes to stdout (the job manager streams it as the job log); the
file lands as `<target>.part` and is renamed only after size and (when
the hub metadata provides the LFS oid) sha256 verification. A cancel
file (jobs/<job-id>.cancel, written by POST /api/jobs/<id>/cancel) stops
the download cleanly and removes the partial file being downloaded;
completed files stay. Network and write errors keep the partial for the
next run. See docs/adr/0002-model-download-implementation.md.
"""

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from app.backend import base_models, config

CHUNK = 256 * 1024
PROGRESS_INTERVAL = 2.0  # seconds between progress lines

# Module-level indirection so tests can serve canned bytes without network.
http_open = urllib.request.urlopen


class DownloadError(Exception):
    """A download failed in a way the caller should report."""


class VerifyError(DownloadError):
    """Size or checksum mismatch - worth one retry (transient corruption)."""


class Cancelled(Exception):
    """A cancel file was seen; the partial file being downloaded is removed."""


def _fmt(value: float) -> str:
    return base_models.human_bytes(value)


def _cancelled(cancel_path: Path | None) -> bool:
    return cancel_path is not None and cancel_path.exists()


def _cancel_path() -> Path | None:
    """The cancel file the job manager writes for this job (its id is the
    ANIMA_STUDIO_JOB_ID env the spawner sets)."""
    job_id = os.environ.get("ANIMA_STUDIO_JOB_ID")
    if not job_id:
        return None
    return config.JOBS_DIR / f"{job_id}.cancel"


def _progress_line(spec, written: int, total: int | None, speed: float) -> str:
    done = f"{_fmt(written)}/{_fmt(total)}" if total else _fmt(written)
    parts = [f"[models] {spec.label} {done} ({_fmt(speed)}/s"]
    if total:
        parts.append(f", {min(written / total, 1.0) * 100:.0f}%")
    return "".join(parts) + ")"


def _already_present(spec, target: Path, expected_size, out) -> bool:
    """True when a complete target exists and the download can be skipped."""
    if target.is_file() and target.stat().st_size > 0:
        size = target.stat().st_size
        if expected_size is None or size == expected_size:
            out(f"[models] {spec.label}: already present ({_fmt(size)}) - skipped")
            return True
        out(
            f"[models] {spec.label}: size mismatch (have {_fmt(size)}, "
            f"expected {_fmt(expected_size)}) - re-downloading"
        )
        # Keep the existing target until the verified replacement is ready:
        # part.replace(target) is atomic, so a failed re-download (disk full,
        # network error) leaves the previous file untouched.
    return False


def _stream_to_part(
    spec, part: Path, response, resume: int, expected_size, cancel_path, out
) -> tuple[int, "hashlib._Hash"]:
    """Write the response stream into *part*; returns (written, digest)."""
    status = getattr(response, "status", 200)
    resumed = status == 206 and resume > 0
    digest = hashlib.sha256()
    if resumed:
        digest.update(part.read_bytes())  # hash the kept prefix first
        mode = "ab"
    else:
        resume = 0  # the server ignored the Range header: start over
        mode = "wb"
    written = resume
    last_tick = time.time()
    last_bytes = resume
    with open(part, mode) as handle:
        while True:
            chunk = response.read(CHUNK)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
            written += len(chunk)
            now = time.time()
            if now - last_tick >= PROGRESS_INTERVAL:
                speed = (written - last_bytes) / max(now - last_tick, 1e-6)
                out(_progress_line(spec, written, expected_size, speed))
                last_tick, last_bytes = now, written
            if _cancelled(cancel_path):
                raise Cancelled()
    return written, digest


def download_file(spec, root: Path, meta: dict | None, cancel_path: Path | None, out=print) -> str:
    """Download one model file into *root*. Returns "downloaded" or
    "skipped"; raises VerifyError / DownloadError / Cancelled."""
    target = spec.local_path(root)
    part = target.with_name(target.name + ".part")
    expected_size = (meta or {}).get("size")
    expected_sha = (meta or {}).get("sha256")
    if _already_present(spec, target, expected_size, out):
        return "skipped"

    if _cancelled(cancel_path):
        part.unlink(missing_ok=True)
        raise Cancelled()

    target.parent.mkdir(parents=True, exist_ok=True)
    resume = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "Anima-Studio"}
    if resume:
        headers["Range"] = f"bytes={resume}-"
    request = urllib.request.Request(base_models.resolve_url(spec), headers=headers)
    response = http_open(request)
    try:
        written, digest = _stream_to_part(
            spec, part, response, resume, expected_size, cancel_path, out
        )
    except Cancelled:
        part.unlink(missing_ok=True)
        raise
    finally:
        response.close()

    if expected_size is not None and written != expected_size:
        part.unlink(missing_ok=True)
        raise VerifyError(
            f"{spec.label}: downloaded {written} bytes, expected {expected_size}"
        )
    if expected_sha is not None and digest.hexdigest() != expected_sha:
        part.unlink(missing_ok=True)
        raise VerifyError(f"{spec.label}: checksum mismatch (expected {expected_sha[:12]}...)")
    part.replace(target)
    out(f"[models] {spec.label}: done ({_fmt(target.stat().st_size)})")
    return "downloaded"


def _download_keys(
    keys: list[str], root: Path, listing: dict, cancel_path: Path | None
) -> int:
    for key in keys:
        spec = base_models.by_key(key)
        for attempt in (1, 2):
            try:
                download_file(spec, root, listing.get(key), cancel_path)
                break
            except VerifyError as exc:
                if attempt == 2:
                    print(f"ERROR: {exc}", file=sys.stderr)
                    return 1
                print(f"[models] {exc} - retrying once", file=sys.stderr)
            except Cancelled:
                print("[models] cancel requested - partial download removed")
                return 0
            except (DownloadError, urllib.error.URLError, OSError) as exc:
                print(f"ERROR: {base_models.classify_error(exc)}", file=sys.stderr)
                return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="model_download", description="Download Anima base model files."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--keys", help="comma-separated model keys to download")
    group.add_argument("--all-missing", action="store_true", help="download every missing file")
    parser.add_argument("--models-dir", default=None, help="target models directory")
    args = parser.parse_args(argv)

    root = Path(args.models_dir) if args.models_dir else config.models_dir()
    by_key = {spec.key: spec for spec in base_models.MODELS}
    if args.all_missing:
        keys = [
            spec.key
            for spec in base_models.MODELS
            if not (spec.local_path(root).is_file() and spec.local_path(root).stat().st_size > 0)
        ]
    else:
        keys = [key.strip() for key in args.keys.split(",") if key.strip()]
        unknown = [key for key in keys if key not in by_key]
        if unknown:
            print(f"ERROR: unknown model key(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
    if not keys:
        print("[models] all base models are present - nothing to download")
        return 0

    listing, hub_error = base_models.hub_listing()
    if hub_error:
        print(
            f"[models] warning: hub metadata unavailable ({hub_error}) - "
            "downloads will not be hash-verified",
            file=sys.stderr,
        )

    cancel_path = _cancel_path()
    return _download_keys(keys, root, listing, cancel_path)


if __name__ == "__main__":
    sys.exit(main())
