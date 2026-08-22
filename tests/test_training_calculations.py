"""Training calculation math - the full chain from inputs to effective epochs.

This module tests every piece of the auto-calculation pipeline:

  1. calculate_max_steps(batch_size)
     Maps batch size to total training steps.

  2. calculate_repeats(num_images, batch_size, max_steps)
     Maps image count + batch size + step budget to repeats per image
     (unit-tested in test_validation_repeats.py).

  3. Effective steps_per_epoch
     Derived: (num_images * repeats) / batch_size

  4. Effective epochs
     Derived: max_steps / steps_per_epoch

The goal: keep batch composition random (pair coverage) with minimal
per-epoch reshuffle overhead. Auto repeats plans a single epoch that
consumes the full step budget:
repeats = ceil(max_steps * batch_size / num_images).
"""

import pytest

from scripts.validation import calculate_max_steps, calculate_repeats


# ---------------------------------------------------------------------------
# Helpers - make every test self-documenting
# ---------------------------------------------------------------------------

def _steps_per_epoch(num_images: int, repeats: int, batch_size: int) -> float:
    """How many gradient steps one full pass through the data takes."""
    return (num_images * repeats) / batch_size


def _effective_epochs(max_steps: int, steps_per_epoch: float) -> float:
    """How many full passes through the data fit into max_steps."""
    return max_steps / steps_per_epoch


def _total_samples_seen(max_steps: int, batch_size: int) -> int:
    """Total batch-sized samples the model sees (upper bound)."""
    return max_steps * batch_size


# ===========================================================================
# 1. calculate_max_steps(batch_size)
# ===========================================================================

class TestCalculateMaxSteps:
    """Batch size to total steps mapping.

    Higher batch sizes converge faster, so they need fewer total steps.
    Scaling is slightly less than linear to keep theoretical training
    stable across batch sizes.
    """

    def test_default_sweet_spot(self):
        """bs=4 is the default sweet spot -> 600 steps."""
        assert calculate_max_steps(4) == 600

    def test_batch_size_3(self):
        """bs=3 needs more steps than bs=4 -> 800 steps."""
        assert calculate_max_steps(3) == 800

    def test_batch_size_2(self):
        """bs=2 needs even more steps -> 1000 steps."""
        assert calculate_max_steps(2) == 1000

    def test_batch_size_1(self):
        """bs=1 needs the most steps -> 1600 steps."""
        assert calculate_max_steps(1) == 1600

    def test_unknown_batch_size_falls_back_to_default(self):
        """bs=5, bs=8, bs=16 etc. fall back to the bs=4 value."""
        assert calculate_max_steps(5) == 600
        assert calculate_max_steps(8) == 600
        assert calculate_max_steps(16) == 600

    def test_scaling_is_less_than_linear(self):
        """
        Linear scaling from bs=4 (600 steps) would give:
          bs=3 -> 800  (linear: 800)  ✓ exact
          bs=2 -> 1200 (linear: 1200) ✗ actual 1000 (less)
          bs=1 -> 2400 (linear: 2400) ✗ actual 1600 (less)

        Less than linear prevents excessive training at low batch sizes.
        """
        assert calculate_max_steps(2) < calculate_max_steps(4) * 2   # 1000 < 1200
        assert calculate_max_steps(1) < calculate_max_steps(4) * 4   # 1600 < 2400

    def test_total_samples_seen_decreases_slightly_with_smaller_bs(self):
        """
        Total samples = max_steps * batch_size.
        Should be roughly stable (not exactly, since scaling is sub-linear).
        """
        samples_bs4 = _total_samples_seen(calculate_max_steps(4), 4)   # 2400
        samples_bs3 = _total_samples_seen(calculate_max_steps(3), 3)   # 2400
        samples_bs2 = _total_samples_seen(calculate_max_steps(2), 2)   # 2000
        samples_bs1 = _total_samples_seen(calculate_max_steps(1), 1)   # 1600

        # bs=4 and bs=3 see the same total samples
        assert samples_bs4 == samples_bs3 == 2400
        # bs=2 sees fewer (sub-linear scaling)
        assert samples_bs2 < samples_bs4
        # bs=1 sees even fewer
        assert samples_bs1 < samples_bs2


# ===========================================================================
# 2. Full pipeline - single-epoch plan
# ===========================================================================

class TestFullPipeline:
    """End-to-end: images + batch_size + max_steps -> repeats -> epochs.

    Auto repeats plans a single epoch (epochs ~= 1) whose length
    covers the full step budget. These tests verify the complete
    chain produces sensible training configs.
    """

    @pytest.mark.parametrize(
        "num_images,batch_size",
        [
            (12, 4),   # typical character dataset
            (15, 4),   # slightly larger
            (20, 4),   # upper end
            (12, 2),   # typical with lower bs
            (15, 1),   # typical with bs=1
            (8, 4),    # small dataset
            (25, 4),   # large dataset
        ],
    )
    def test_single_epoch_plan_covers_full_budget(self, num_images, batch_size):
        """
        repeats = ceil(max_steps * bs / n) makes one epoch consume the
        entire step budget: steps_per_epoch >= max_steps (capped by
        max_steps at runtime) and effective epochs ~= 1.
        """
        max_steps = calculate_max_steps(batch_size)
        repeats = calculate_repeats(num_images, batch_size, max_steps=max_steps)
        spe = _steps_per_epoch(num_images, repeats, batch_size)
        epochs = _effective_epochs(max_steps, spe)

        assert spe >= max_steps, (
            f"images={num_images}, bs={batch_size}: "
            f"repeats={repeats}, steps_per_epoch={spe} < max_steps={max_steps}"
        )
        assert spe < max_steps + num_images, (
            f"images={num_images}, bs={batch_size}: "
            f"steps_per_epoch={spe} rounds up too far (max_steps={max_steps})"
        )
        assert abs(epochs - 1.0) < 0.05, (
            f"images={num_images}, bs={batch_size}: "
            f"effective_epochs={epochs:.3f}, expected ~1.0"
        )

    def test_full_chain_12_images_bs4(self):
        """
        Concrete example: 12 images, batch_size=4 (most common case).

        max_steps    = 600  (from bs=4)
        repeats      = 200  (ceil(600*4/12) = 200)
        steps/epoch  = 600  ((12*200)/4 = 600)
        epochs       = 1    (600/600 = 1)
        """
        num_images = 12
        bs = 4

        max_steps = calculate_max_steps(bs)
        repeats = calculate_repeats(num_images, bs, max_steps=max_steps)
        spe = _steps_per_epoch(num_images, repeats, bs)
        epochs = _effective_epochs(max_steps, spe)

        assert max_steps == 600
        assert repeats == 200
        assert spe == 600.0
        assert epochs == 1.0

    def test_full_chain_15_images_bs2(self):
        """
        Concrete example: 15 images, batch_size=2.

        max_steps    = 1000 (from bs=2)
        repeats      = 134  (ceil(1000*2/15) = ceil(133.3) = 134)
        steps/epoch  = 1005 ((15*134)/2 = 1005)
        epochs       = 0.995 (1000/1005, capped by max_steps)
        """
        num_images = 15
        bs = 2

        max_steps = calculate_max_steps(bs)
        repeats = calculate_repeats(num_images, bs, max_steps=max_steps)
        spe = _steps_per_epoch(num_images, repeats, bs)
        epochs = _effective_epochs(max_steps, spe)

        assert max_steps == 1000
        assert repeats == 134
        assert spe == 1005.0
        assert abs(epochs - 1000 / 1005.0) < 1e-9  # ~0.995

    def test_full_chain_20_images_bs4(self):
        """
        Concrete example: 20 images, batch_size=4.

        max_steps    = 600  (from bs=4)
        repeats      = 120  (ceil(600*4/20) = 120)
        steps/epoch  = 600  ((20*120)/4 = 600)
        epochs       = 1
        """
        num_images = 20
        bs = 4

        max_steps = calculate_max_steps(bs)
        repeats = calculate_repeats(num_images, bs, max_steps=max_steps)
        spe = _steps_per_epoch(num_images, repeats, bs)
        epochs = _effective_epochs(max_steps, spe)

        assert max_steps == 600
        assert repeats == 120
        assert spe == 600.0
        assert epochs == 1.0

    def test_repeats_increase_with_batch_size(self):
        """
        Larger batch size processes more images per step, so more
        repeats are needed to cover the (larger or equal) budget.
        """
        num_images = 12
        r_bs1 = calculate_repeats(num_images, 1, max_steps=calculate_max_steps(1))
        r_bs4 = calculate_repeats(num_images, 4, max_steps=calculate_max_steps(4))
        assert r_bs4 > r_bs1
