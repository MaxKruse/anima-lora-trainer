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

    Character training is two-phase (75% at full LR, 25% at 1/5 LR);
    the total budget keeps total sample exposure constant (~4000)
    across batch sizes: steps = 4000 / batch_size.
    """

    def test_default_sweet_spot(self):
        """bs=4 is the default sweet spot -> 1000 total steps (750 + 250)."""
        assert calculate_max_steps(4) == 1000

    def test_batch_size_3(self):
        """bs=3 needs more steps than bs=4 -> 1350 total steps (1012 + 338)."""
        assert calculate_max_steps(3) == 1350

    def test_batch_size_2(self):
        """bs=2 needs even more steps -> 2000 total steps (1500 + 500)."""
        assert calculate_max_steps(2) == 2000

    def test_batch_size_1(self):
        """bs=1 needs the most steps -> 4000 total steps (3000 + 1000)."""
        assert calculate_max_steps(1) == 4000

    def test_style_totals_unchanged(self):
        """Style totals are unchanged (now split 50/50 into two phases)."""
        assert calculate_max_steps(4, "style") == 1200
        assert calculate_max_steps(3, "style") == 1600
        assert calculate_max_steps(2, "style") == 2000
        assert calculate_max_steps(1, "style") == 3200

    def test_unknown_batch_size_falls_back_to_default(self):
        """bs=5, bs=8, bs=16 etc. fall back to the bs=4 value."""
        assert calculate_max_steps(5) == 1000
        assert calculate_max_steps(8) == 1000
        assert calculate_max_steps(16) == 1000

    def test_character_total_exposure_is_constant(self):
        """
        Total samples = max_steps * batch_size.
        Character budgets scale linearly so exposure stays ~4000
        (bs=3 rounds up to 1350, i.e. 4050).
        """
        samples_bs4 = _total_samples_seen(calculate_max_steps(4), 4)   # 4000
        samples_bs3 = _total_samples_seen(calculate_max_steps(3), 3)   # 4050
        samples_bs2 = _total_samples_seen(calculate_max_steps(2), 2)   # 4000
        samples_bs1 = _total_samples_seen(calculate_max_steps(1), 1)   # 4000

        assert samples_bs4 == samples_bs2 == samples_bs1 == 4000
        assert samples_bs3 >= samples_bs4  # rounded up, slightly more

    def test_character_totals_greater_or_equal_style_at_bs4(self):
        """Character got the detail pass: total budget grew past style's old value."""
        assert calculate_max_steps(4) > 600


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

        max_steps    = 1000 (from bs=4)
        repeats      = 334  (ceil(1000*4/12) = ceil(333.3) = 334)
        steps/epoch  = 1002 ((12*334)/4 = 1002)
        epochs       = ~0.998 (1000/1002, capped by max_steps)
        """
        num_images = 12
        bs = 4

        max_steps = calculate_max_steps(bs)
        repeats = calculate_repeats(num_images, bs, max_steps=max_steps)
        spe = _steps_per_epoch(num_images, repeats, bs)
        epochs = _effective_epochs(max_steps, spe)

        assert max_steps == 1000
        assert repeats == 334
        assert spe == 1002.0
        assert abs(epochs - 1000 / 1002.0) < 1e-9  # ~0.998

    def test_full_chain_15_images_bs2(self):
        """
        Concrete example: 15 images, batch_size=2.

        max_steps    = 2000 (from bs=2)
        repeats      = 267  (ceil(2000*2/15) = ceil(266.7) = 267)
        steps/epoch  = 2002.5 ((15*267)/2 = 2002.5)
        epochs       = 0.9988 (2000/2002.5, capped by max_steps)
        """
        num_images = 15
        bs = 2

        max_steps = calculate_max_steps(bs)
        repeats = calculate_repeats(num_images, bs, max_steps=max_steps)
        spe = _steps_per_epoch(num_images, repeats, bs)
        epochs = _effective_epochs(max_steps, spe)

        assert max_steps == 2000
        assert repeats == 267
        assert spe == 2002.5
        assert abs(epochs - 2000 / 2002.5) < 1e-9  # ~0.9988

    def test_full_chain_20_images_bs4(self):
        """
        Concrete example: 20 images, batch_size=4.

        max_steps    = 1000 (from bs=4)
        repeats      = 200  (ceil(1000*4/20) = 200)
        steps/epoch  = 1000 ((20*200)/4 = 1000)
        epochs       = 1
        """
        num_images = 20
        bs = 4

        max_steps = calculate_max_steps(bs)
        repeats = calculate_repeats(num_images, bs, max_steps=max_steps)
        spe = _steps_per_epoch(num_images, repeats, bs)
        epochs = _effective_epochs(max_steps, spe)

        assert max_steps == 1000
        assert repeats == 200
        assert spe == 1000.0
        assert epochs == 1.0

    def test_repeats_constant_across_batch_sizes(self):
        """
        With constant total exposure (steps * bs = 4000), the auto
        repeats come out the same for every batch size.
        """
        num_images = 15
        r_bs1 = calculate_repeats(num_images, 1, max_steps=calculate_max_steps(1))
        r_bs4 = calculate_repeats(num_images, 4, max_steps=calculate_max_steps(4))
        assert r_bs1 == r_bs4 == 267
