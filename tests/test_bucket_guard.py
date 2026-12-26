"""Tests for the Anima bucket-size guard.

``bucket_resolution`` mirrors kohya's ``BucketManager.select_bucket`` with
``bucket_no_upscale=True`` (the app's dataset.toml settings). Validation
rejects images whose bucket is outside Anima's trainable range.
"""

import pytest

from scripts.bucket_guard import bucket_resolution
from scripts.constants import MAX_BUCKET_SIDE


@pytest.mark.parametrize(
    "size",
    [
        (768, 768),
        (1024, 1024),
        (848, 1184),
        (1536, 2144),
        (3000, 3000),
        (4096, 16),
        (16, 4096),
        (5000, 100),
        (100, 5000),
        (12000, 200),
        (200, 12000),
        (500, 14000),
        (14000, 500),
    ],
)
def test_bucket_resolution_matches_kohya(size):
    from scripts.bucket_rebalance import _get_kohya_bucket_manager

    manager = _get_kohya_bucket_manager(768, 768, 1024, 16)
    assert bucket_resolution(*size) == manager.select_bucket(*size)[0]


def test_tiny_short_side_rounds_to_zero_bucket():
    assert bucket_resolution(10, 1000) == (0, 992)


@pytest.mark.parametrize("size", [(1, 1000000), (1000000, 1), (10, 10)])
def test_bucket_resolution_returns_none_where_kohya_divides_by_zero(size):
    assert bucket_resolution(*size) is None


def test_anima_limit_is_4096_pixels_per_bucket_side():
    assert MAX_BUCKET_SIDE == 4096
