"""Progress parsing for the base model downloader's log lines.

`model_download._progress_line` prints lines such as

    [models] Diffusion model 1.0 MB/10.0 MB (512 KB/s, 10%)
    [models] VAE 1.0 MB (2.0 MB/s)

(sizes and speeds use `base_models.human_bytes`; labels may contain spaces).
The final per-file lines `[models] <label>: done (<size>)` and
`[models] <label>: already present (<size>) - skipped` are also parsed and
complete the progress at 100 percent. Every other line returns None.
"""

import re

_SIZE = r"\d+(?:\.\d+)? (?:B|KB|MB|GB)"
_UNIT = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}

_PROGRESS_RE = re.compile(
    rf"^\[models\] (?P<label>.+?) (?P<done>{_SIZE})"
    rf"(?:/(?P<total>{_SIZE}))? "
    rf"\((?P<speed>{_SIZE})/s(?:, (?P<percent>\d+)%)?\)$"
)
_FINAL_RE = re.compile(
    rf"^\[models\] (?P<label>.+?): (?:done|already present) "
    rf"\((?P<size>{_SIZE})\)(?: - skipped)?$"
)


def _parse_size(text: str) -> int:
    value, unit = text.split(" ", 1)
    return int(round(float(value) * _UNIT[unit]))


def parse_model_progress(line: str) -> dict | None:
    """Parse one downloader log line into the job progress dict, or None."""
    text = line.strip()
    match = _PROGRESS_RE.match(text)
    if match is not None:
        total = match.group("total")
        percent = match.group("percent")
        return {
            "label": match.group("label"),
            "done_bytes": _parse_size(match.group("done")),
            "total_bytes": _parse_size(total) if total else None,
            "speed_bytes_per_s": float(_parse_size(match.group("speed"))),
            "percent": int(percent) if percent is not None else None,
        }
    final = _FINAL_RE.match(text)
    if final is not None:
        size = _parse_size(final.group("size"))
        return {
            "label": final.group("label"),
            "done_bytes": size,
            "total_bytes": size,
            "speed_bytes_per_s": None,
            "percent": 100,
        }
    return None
