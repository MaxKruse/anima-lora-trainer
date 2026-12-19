"""Training budget, repeats, and effective-epoch calculations."""

import pytest

from scripts.validation import calculate_max_steps, calculate_repeats


def _steps_per_epoch(num_images: int, repeats: int, batch_size: int) -> float:
    return (num_images * repeats) / batch_size


def _effective_epochs(max_steps: int, steps_per_epoch: float) -> float:
    return max_steps / steps_per_epoch


def _total_samples_seen(max_steps: int, batch_size: int) -> int:
    return max_steps * batch_size


class TestCalculateMaxSteps:
    def test_character_budgets(self):
        assert calculate_max_steps(4) == 800
        assert calculate_max_steps(3) == 1080
        assert calculate_max_steps(2) == 1600
        assert calculate_max_steps(1) == 3200

    def test_style_budgets(self):
        assert calculate_max_steps(4, "style") == 1400
        assert calculate_max_steps(3, "style") == 1890
        assert calculate_max_steps(2, "style") == 2800
        assert calculate_max_steps(1, "style") == 5600

    def test_unknown_batch_size_falls_back_to_bs4(self):
        assert calculate_max_steps(5) == 800
        assert calculate_max_steps(8) == 800
        assert calculate_max_steps(16) == 800

    def test_character_budgets_scale_with_batch_size(self):
        samples_bs4 = _total_samples_seen(calculate_max_steps(4), 4)
        samples_bs3 = _total_samples_seen(calculate_max_steps(3), 3)
        samples_bs2 = _total_samples_seen(calculate_max_steps(2), 2)
        samples_bs1 = _total_samples_seen(calculate_max_steps(1), 1)
        assert samples_bs4 == samples_bs2 == samples_bs1 == 3200
        assert samples_bs3 >= samples_bs4


class TestFullPipeline:
    @pytest.mark.parametrize(
        "num_images,batch_size",
        [(12, 4), (15, 4), (20, 4), (12, 2), (15, 1), (8, 4), (25, 4)],
    )
    def test_single_epoch_plan_covers_full_budget(self, num_images, batch_size):
        max_steps = calculate_max_steps(batch_size)
        repeats = calculate_repeats(num_images, batch_size, max_steps=max_steps)
        spe = _steps_per_epoch(num_images, repeats, batch_size)
        epochs = _effective_epochs(max_steps, spe)
        assert spe >= max_steps
        assert spe < max_steps + num_images
        assert abs(epochs - 1.0) < 0.05

    def test_full_chain_12_images_bs4(self):
        max_steps = calculate_max_steps(4)
        repeats = calculate_repeats(12, 4, max_steps=max_steps)
        spe = _steps_per_epoch(12, repeats, 4)
        assert max_steps == 800
        assert repeats == 267
        assert spe == 801
        assert _effective_epochs(max_steps, spe) == 800 / 801

    def test_full_chain_15_images_bs2(self):
        max_steps = calculate_max_steps(2)
        repeats = calculate_repeats(15, 2, max_steps=max_steps)
        spe = _steps_per_epoch(15, repeats, 2)
        assert max_steps == 1600
        assert repeats == 214
        assert spe == 1605
        assert _effective_epochs(max_steps, spe) == 1600 / 1605

    def test_full_chain_20_images_bs4(self):
        max_steps = calculate_max_steps(4)
        repeats = calculate_repeats(20, 4, max_steps=max_steps)
        spe = _steps_per_epoch(20, repeats, 4)
        assert max_steps == 800
        assert repeats == 160
        assert spe == 800
        assert _effective_epochs(max_steps, spe) == 1

    def test_repeats_constant_across_batch_sizes(self):
        r_bs1 = calculate_repeats(15, 1, max_steps=calculate_max_steps(1))
        r_bs4 = calculate_repeats(15, 4, max_steps=calculate_max_steps(4))
        assert r_bs1 == r_bs4 == 214
