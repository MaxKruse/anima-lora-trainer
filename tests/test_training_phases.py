"""Two-phase character and style training plans.

Both training types run as two sequential kohya jobs:

Character:
  phase 1: 75% of the step budget at full LR, cosine - lock in character
           identity
  phase 2: 25% of the step budget at a constant 1/5 of the starting LR -
           refine shading and detail slowly, initialized from phase 1's
           LoRA

Style:
  phase 1: 50% of the step budget, cosine annealing from the starting LR
           down to a floor of 1/10 of it (cosine_with_min_lr)
  phase 2: 50% of the step budget at a constant 1/10 of the starting LR,
           initialized from phase 1's LoRA

With the default scheduler (cosine), each type uses its strategy above
(character: cosine in phase 1, constant in phase 2; style: capped cosine
in phase 1, constant in phase 2). An explicit non-default scheduler is
applied to every phase verbatim.

Also covers the checkpoint planning math: checkpoints are placed at 50%,
75% and 100% of the TOTAL budget (spanning both phases), and each phase
gets a stepwise save interval that hits exactly those points.
"""

import pytest

from scripts.validation import (
    build_training_phases,
    compute_save_interval,
    relative_keep_points,
)


# ===========================================================================
# 1. build_training_phases
# ===========================================================================

class TestCharacterPhases:
    """Character training: two phases, 75/25 split, phase 2 at 1/5 LR."""

    def test_default_bs4_is_750_plus_250(self):
        phases = build_training_phases("character", 4, None, 0.0002)
        assert [p["steps"] for p in phases] == [750, 250]

    def test_phase2_learning_rate_is_one_fifth_of_phase1(self):
        phases = build_training_phases("character", 4, None, 0.0002)
        assert phases[0]["learning_rate"] == 0.0002
        assert phases[1]["learning_rate"] == 0.0002 / 5
        assert phases[1]["learning_rate"] == 4e-05

    def test_manual_lr_drives_both_phases(self):
        phases = build_training_phases("character", 4, 1000, 0.0001)
        assert phases[0]["learning_rate"] == 0.0001
        assert phases[1]["learning_rate"] == 0.0001 / 5

    def test_manual_max_steps_splits_75_25(self):
        phases = build_training_phases("character", 4, 800, 0.0002)
        assert [p["steps"] for p in phases] == [600, 200]

    def test_small_budget_splits_into_integers_keeping_sum(self):
        phases = build_training_phases("character", 4, 5, 0.0002)
        assert [p["steps"] for p in phases] == [4, 1]
        assert sum(p["steps"] for p in phases) == 5

    def test_phase_step_sums_match_total(self):
        for total in (10, 100, 333, 1000, 1667):
            phases = build_training_phases("character", 4, total, 0.0002)
            assert sum(p["steps"] for p in phases) == total
            assert all(p["steps"] >= 1 for p in phases)

    def test_auto_steps_by_batch_size(self):
        # Total exposure is constant (~4000 samples) across batch sizes.
        for bs, expected in [
            (4, [750, 250]),
            (3, [1012, 338]),
            (2, [1500, 500]),
            (1, [3000, 1000]),
        ]:
            phases = build_training_phases("character", bs, None, 0.0002)
            assert [p["steps"] for p in phases] == expected, f"bs={bs}"

    def test_unknown_batch_size_falls_back_to_bs4(self):
        phases = build_training_phases("character", 7, None, 0.0002)
        assert [p["steps"] for p in phases] == [750, 250]

    def test_phase2_initializes_from_phase1(self):
        phases = build_training_phases("character", 4, None, 0.0002)
        assert phases[0]["init_from_previous"] is False
        assert phases[1]["init_from_previous"] is True

    def test_scheduler_applies_to_both_phases(self):
        phases = build_training_phases("character", 4, 1000, 0.0002, "linear")
        assert [p["scheduler"] for p in phases] == ["linear", "linear"]
        assert "min_lr_ratio" not in phases[0]
        assert "min_lr_ratio" not in phases[1]

    def test_default_schedulers_are_cosine_then_constant(self):
        phases = build_training_phases("character", 4, 1000, 0.0002)
        assert [p["scheduler"] for p in phases] == ["cosine", "constant"]
        assert "min_lr_ratio" not in phases[0]
        assert "min_lr_ratio" not in phases[1]


class TestStylePhases:
    """Style training: two phases, 50/50 split.

    Default strategy: phase 1 anneals cosine down to a floor of 1/10 of
    the starting LR, phase 2 holds that floor as a constant LR.
    """

    def test_style_is_two_phases_50_50(self):
        phases = build_training_phases("style", 4, None, 0.0001)
        assert [p["steps"] for p in phases] == [600, 600]
        assert phases[0]["learning_rate"] == 0.0001
        assert phases[1]["learning_rate"] == 0.0001 / 10
        assert phases[1]["learning_rate"] == 1e-05

    def test_phase2_initializes_from_phase1(self):
        phases = build_training_phases("style", 4, None, 0.0001)
        assert phases[0]["init_from_previous"] is False
        assert phases[1]["init_from_previous"] is True

    def test_phase1_uses_capped_cosine(self):
        phases = build_training_phases("style", 4, None, 0.0001)
        assert phases[0]["scheduler"] == "cosine_with_min_lr"
        assert phases[0]["min_lr_ratio"] == 0.1

    def test_phase2_is_constant(self):
        phases = build_training_phases("style", 4, None, 0.0001)
        assert phases[1]["scheduler"] == "constant"
        assert "min_lr_ratio" not in phases[1]

    def test_manual_max_steps_splits_50_50(self):
        phases = build_training_phases("style", 4, 1000, 0.0001)
        assert [p["steps"] for p in phases] == [500, 500]

    def test_manual_lr_drives_both_phases(self):
        phases = build_training_phases("style", 4, 1200, 0.0002)
        assert phases[0]["learning_rate"] == 0.0002
        assert phases[1]["learning_rate"] == 0.0002 / 10

    def test_auto_steps_by_batch_size(self):
        for bs, expected in [
            (4, [600, 600]),
            (3, [800, 800]),
            (2, [1000, 1000]),
            (1, [1600, 1600]),
        ]:
            phases = build_training_phases("style", bs, None, 0.0001)
            assert [p["steps"] for p in phases] == expected, f"bs={bs}"

    def test_total_below_two_stays_single_phase(self):
        phases = build_training_phases("style", 4, 1, 0.0001)
        assert [p["steps"] for p in phases] == [1]
        assert phases[0]["init_from_previous"] is False

    def test_non_default_scheduler_overrides_strategy(self):
        phases = build_training_phases("style", 4, 1200, 0.0001, "linear")
        assert [p["steps"] for p in phases] == [600, 600]
        assert [p["scheduler"] for p in phases] == ["linear", "linear"]
        assert "min_lr_ratio" not in phases[0]
        assert "min_lr_ratio" not in phases[1]


class TestAutomagic3Phases:
    """Automagic3 adapts the LR itself: single-phase constant plan.

    The optimizer's group-polarity controller owns the schedule, so the
    two-phase annealing plans do not apply; the whole budget runs as one
    constant-LR phase (kohya's LR scheduler is disabled for it upstream).
    """

    def test_character_automagic3_single_phase_constant(self):
        phases = build_training_phases(
            "character", 4, None, 0.0002, optimizer="Automagic3"
        )
        assert len(phases) == 1
        assert phases[0]["steps"] == 1000
        assert phases[0]["scheduler"] == "constant"
        assert phases[0]["init_from_previous"] is False
        assert phases[0]["learning_rate"] == 0.0002

    def test_style_automagic3_ignores_annealing_scheduler(self):
        phases = build_training_phases(
            "style", 4, 500, 0.0001, "cosine_with_min_lr", optimizer="automagic3"
        )
        assert len(phases) == 1
        assert phases[0]["steps"] == 500
        assert phases[0]["scheduler"] == "constant"

    def test_automagic3_respects_explicit_max_steps(self):
        phases = build_training_phases(
            "character", 4, 150, 0.0002, optimizer="Automagic3"
        )
        assert [p["steps"] for p in phases] == [150]

    def test_concept_automagic3_rejected(self):
        # Concept strategies own the LR schedule; combining them with a
        # self-adapting optimizer is refused up front.
        with pytest.raises(ValueError, match="Automagic3"):
            build_training_phases(
                "concept", 4, 400, 0.0001, "constant", "constant",
                optimizer="Automagic3",
            )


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
        # Phase 1 (steps 0-750): 500 and 750 in range.
        assert relative_keep_points(1000, 0, 750) == [500, 750]
        # Phase 2 (steps 750-1000): 1000 -> relative 250.
        assert relative_keep_points(1000, 750, 250) == [250]

    def test_style_bs4_total_1200(self):
        # Phase 1 (steps 0-600): 600 in range.
        assert relative_keep_points(1200, 0, 600) == [600]
        # Phase 2 (steps 600-1200): 900, 1200 -> relative 300, 600.
        assert relative_keep_points(1200, 600, 600) == [300, 600]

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

    def test_character_bs4_intervals(self):
        # Phase 1 (750 steps, keeps 500/750): stride 250 (saves 250/500/750,
        # cleanup prunes 250).
        assert compute_save_interval(750, [500, 750]) == 250
        # Phase 2 (250 steps, keeps 250): save only at the phase end.
        assert compute_save_interval(250, [250]) == 250

    def test_style_bs4_intervals(self):
        # Phase 1 (600 steps, keeps 600): save only at the phase end.
        assert compute_save_interval(600, [600]) == 600
        # Phase 2 (600 steps, keeps 300/600): every 300 steps.
        assert compute_save_interval(600, [300, 600]) == 300

    def test_no_points_means_no_stepwise_saves(self):
        assert compute_save_interval(400, []) is None

    def test_phase_end_only(self):
        assert compute_save_interval(600, [600]) == 600
