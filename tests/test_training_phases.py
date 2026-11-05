"""Two-phase character training plan.

Character training is split into two sequential kohya runs:

  phase 1: 40% of the step budget at full LR - lock in character identity
  phase 2: 60% of the step budget at 1/5 of the starting LR - refine
           shading and detail slowly, initialized from phase 1's LoRA

Style training stays a single phase (unchanged behavior).

Also covers the checkpoint planning math: checkpoints are placed at 50%,
75% and 100% of the TOTAL budget (spanning both phases), and each phase
gets a stepwise save interval that hits exactly those points.
"""

from scripts.validation import (
    build_training_phases,
    compute_save_interval,
    relative_keep_points,
)


# ===========================================================================
# 1. build_training_phases
# ===========================================================================

class TestCharacterPhases:
    """Character training: two phases, 40/60 split, phase 2 at 1/5 LR."""

    def test_default_bs4_is_400_plus_600(self):
        phases = build_training_phases("character", 4, None, 0.0002)
        assert [p["steps"] for p in phases] == [400, 600]

    def test_phase2_learning_rate_is_one_fifth_of_phase1(self):
        phases = build_training_phases("character", 4, None, 0.0002)
        assert phases[0]["learning_rate"] == 0.0002
        assert phases[1]["learning_rate"] == 0.0002 / 5
        assert phases[1]["learning_rate"] == 4e-05

    def test_manual_lr_drives_both_phases(self):
        phases = build_training_phases("character", 4, 1000, 0.0001)
        assert phases[0]["learning_rate"] == 0.0001
        assert phases[1]["learning_rate"] == 0.0001 / 5

    def test_manual_max_steps_splits_40_60(self):
        phases = build_training_phases("character", 4, 800, 0.0002)
        assert [p["steps"] for p in phases] == [320, 480]

    def test_small_budget_splits_into_integers_keeping_sum(self):
        phases = build_training_phases("character", 4, 5, 0.0002)
        assert [p["steps"] for p in phases] == [2, 3]
        assert sum(p["steps"] for p in phases) == 5

    def test_phase_step_sums_match_total(self):
        for total in (10, 100, 333, 1000, 1667):
            phases = build_training_phases("character", 4, total, 0.0002)
            assert sum(p["steps"] for p in phases) == total
            assert all(p["steps"] >= 1 for p in phases)

    def test_auto_steps_by_batch_size(self):
        # Total exposure is constant (~4000 samples) across batch sizes.
        for bs, expected in [
            (4, [400, 600]),
            (3, [540, 810]),
            (2, [800, 1200]),
            (1, [1600, 2400]),
        ]:
            phases = build_training_phases("character", bs, None, 0.0002)
            assert [p["steps"] for p in phases] == expected, f"bs={bs}"

    def test_unknown_batch_size_falls_back_to_bs4(self):
        phases = build_training_phases("character", 7, None, 0.0002)
        assert [p["steps"] for p in phases] == [400, 600]

    def test_phase2_initializes_from_phase1(self):
        phases = build_training_phases("character", 4, None, 0.0002)
        assert phases[0]["init_from_previous"] is False
        assert phases[1]["init_from_previous"] is True


class TestStylePhases:
    """Style training: single phase, unchanged behavior."""

    def test_style_is_single_phase(self):
        phases = build_training_phases("style", 4, None, 0.0001)
        assert len(phases) == 1
        assert phases[0]["steps"] == 1200
        assert phases[0]["learning_rate"] == 0.0001
        assert phases[0]["init_from_previous"] is False

    def test_style_manual_steps_unchanged(self):
        phases = build_training_phases("style", 4, 1000, 0.0001)
        assert [p["steps"] for p in phases] == [1000]
        assert phases[0]["learning_rate"] == 0.0001

    def test_style_auto_steps_by_batch_size(self):
        for bs, expected in [(4, 1200), (3, 1600), (2, 2000), (1, 3200)]:
            phases = build_training_phases("style", bs, None, 0.0001)
            assert phases[0]["steps"] == expected, f"bs={bs}"


# ===========================================================================
# 2. relative_keep_points - checkpoint placement across phases
# ===========================================================================

class TestRelativeKeepPoints:
    """Checkpoints live at 50%, 75% and 100% of the TOTAL budget.

    ``relative_keep_points(total, offset, phase_steps)`` maps those total
    positions into the step range of one phase (positions in
    (offset, offset + phase_steps], shifted by the offset).
    """

    def test_character_bs4_total_1000(self):
        # Phase 1 (steps 0-400): no 50/75/100% points in range.
        assert relative_keep_points(1000, 0, 400) == []
        # Phase 2 (steps 400-1000): 500, 750, 1000 -> relative 100, 350, 600.
        assert relative_keep_points(1000, 400, 600) == [100, 350, 600]

    def test_style_single_phase_1200(self):
        assert relative_keep_points(1200, 0, 1200) == [600, 900, 1200]

    def test_small_total(self):
        assert relative_keep_points(100, 0, 100) == [50, 75, 100]

    def test_points_deduplicated_for_tiny_totals(self):
        # 50%, 75% and 100% can round to the same step for tiny totals.
        points = relative_keep_points(1, 0, 1)
        assert points == [1]


# ===========================================================================
# 3. compute_save_interval - stepwise save stride for one phase
# ===========================================================================

class TestComputeSaveInterval:
    """Stride must divide the phase length and every keep point in it."""

    def test_character_phase2_interval(self):
        # kohya saves every 50 steps; cleanup keeps only 100/350/600.
        assert compute_save_interval(600, [100, 350, 600]) == 50

    def test_style_single_phase_interval(self):
        # Same as the pre-existing single-run behavior: every 300 steps.
        assert compute_save_interval(1200, [600, 900, 1200]) == 300

    def test_no_points_means_no_stepwise_saves(self):
        assert compute_save_interval(400, []) is None

    def test_phase_end_only(self):
        assert compute_save_interval(600, [600]) == 600
