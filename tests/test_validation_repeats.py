"""Tests for repeat-count math used by training setup.

Auto repeats plans a single epoch (minimizing per-epoch reshuffle
overhead) that exactly consumes the step budget:
repeats = ceil(max_steps * batch_size / num_images).

The step budget - not the epoch split - drives pair coverage, so a
single epoch is (near-)optimal; see scripts/coverage_model.py.
"""

from scripts.validation import calculate_repeats


def test_calculate_repeats_uses_full_budget_single_epoch():
    """12 images, bs=4, 600 steps: repeats = ceil(2400/12) = 200."""
    assert calculate_repeats(12, batch_size=4, max_steps=600) == 200


def test_calculate_repeats_small_budget():
    """12 images, bs=4, 24 steps: repeats = ceil(96/12) = 8."""
    assert calculate_repeats(12, batch_size=4, max_steps=24) == 8


def test_calculate_repeats_rounds_up():
    """ceil, not truncation: 5 images -> 32, 17 images -> 10."""
    assert calculate_repeats(5, batch_size=4, max_steps=40) == 32
    assert calculate_repeats(17, batch_size=4, max_steps=40) == 10


def test_calculate_repeats_respects_batch_size():
    """Larger batches need more repeats to cover the same budget."""
    r_bs1 = calculate_repeats(20, batch_size=1, max_steps=100)
    r_bs4 = calculate_repeats(20, batch_size=4, max_steps=100)
    assert r_bs4 > r_bs1


def test_calculate_repeats_monotone_in_max_steps():
    r_small = calculate_repeats(12, batch_size=4, max_steps=100)
    r_large = calculate_repeats(12, batch_size=4, max_steps=600)
    assert r_large > r_small


def test_calculate_repeats_invalid_inputs_fallback_to_one():
    assert calculate_repeats(0, batch_size=4, max_steps=600) == 1
    assert calculate_repeats(10, batch_size=0, max_steps=600) == 1
    assert calculate_repeats(10, batch_size=4, max_steps=0) == 1
