"""Failure classification shared by the retry route and the Jobs UI."""

import re

_OOM_PATTERN = re.compile(r"out of memory|OutOfMemoryError|CUDA OOM", re.IGNORECASE)


class JobSpawnError(RuntimeError):
    """The job process could not start; the job is already terminal failed."""


def is_oom_error(text: str | None) -> bool:
    """True when an error tail names an out-of-memory failure."""
    return bool(text) and _OOM_PATTERN.search(text) is not None
