"""Single-phase training plans and checkpoint placement math."""

import pytest

from scripts.validation import build_training_phases, compute_save_interval, relative_keep_points


@pytest.mark.parametrize(
    "training_type,steps,learning_rate",
    [("character", 1000, 0.0002), ("style", 1600, 0.0001), ("concept", 1000, 0.0002)],
)
def test_default_plan_is_one_automagic3_phase(training_type, steps, learning_rate):
    phases = build_training_phases(training_type, 4, None, learning_rate)
    assert len(phases) == 1
    assert phases[0] == {
        "steps": steps,
        "learning_rate": learning_rate,
        "init_from_previous": False,
        "scheduler": "constant",
    }


def test_manual_budget_and_learning_rate_stay_in_one_phase():
    phases = build_training_phases("character", 4, 123, 0.0001)
    assert [p["steps"] for p in phases] == [123]
    assert phases[0]["learning_rate"] == 0.0001
    assert phases[0]["init_from_previous"] is False


def test_unknown_batch_size_falls_back_to_bs4():
    phases = build_training_phases("character", 7, None, 0.0002)
    assert [p["steps"] for p in phases] == [1000]


def test_tiny_budget_stays_one_phase():
    phases = build_training_phases("style", 4, 1, 0.0001)
    assert [p["steps"] for p in phases] == [1]


class TestRelativeKeepPoints:
    """Checkpoints live at 50%, 75% and 100% of the run budget."""

    def test_character_bs4_total_1000(self):
        assert relative_keep_points(1000, 0, 750) == [500, 750]
        assert relative_keep_points(1000, 750, 250) == [250]

    def test_style_bs4_total_1200(self):
        assert relative_keep_points(1200, 0, 600) == [600]
        assert relative_keep_points(1200, 600, 600) == [300, 600]

    def test_small_total(self):
        assert relative_keep_points(100, 0, 100) == [50, 75, 100]

    def test_points_deduplicated_for_tiny_totals(self):
        assert relative_keep_points(1, 0, 1) == [1]


class TestComputeSaveInterval:
    """Stride divides the run length and every kept position."""

    def test_character_bs4_intervals(self):
        assert compute_save_interval(750, [500, 750]) == 250
        assert compute_save_interval(250, [250]) == 250

    def test_style_bs4_intervals(self):
        assert compute_save_interval(600, [600]) == 600
        assert compute_save_interval(600, [300, 600]) == 300

    def test_no_points_means_no_stepwise_saves(self):
        assert compute_save_interval(400, []) is None

    def test_phase_end_only(self):
        assert compute_save_interval(600, [600]) == 600
