"""Failure classification helpers shared by the retry and hint paths."""

import pytest

from app.backend.job_errors import is_oom_error


@pytest.mark.parametrize(
    "text",
    [
        "out of memory",
        "CUDA out of memory. Tried to allocate 2.00 GiB",
        "torch.cuda.OutOfMemoryError: CUDA out of memory",
        "torch.OutOfMemoryError: allocation failed",
        "RuntimeError: CUDA error: out of memory",
        "OutOfMemoryError",
        "CUDA OOM",
        "cuda oom",
        "OUT OF MEMORY",
    ],
)
def test_is_oom_error_matches_common_shapes(text):
    assert is_oom_error(text) is True


@pytest.mark.parametrize(
    "text",
    [None, "", "stub: boom", "exit code 1", "OSError: disk full"],
)
def test_is_oom_error_ignores_other_failures(text):
    assert is_oom_error(text) is False
