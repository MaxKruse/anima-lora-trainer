"""Tests for the pair-coverage statistical model (batch composition randomness).

The model answers: given N images, batch size B, and a step budget M, how
random are the batch compositions? Two images only ever share a batch when
they fall in the same aspect-ratio bucket, so coverage is measured per
bucket; the single-bucket case (n = N) is the conservative worst case.

Reference values pinned here were validated against a Monte Carlo
simulation of kohya's exact epoch loop (per-bucket permutation, batch
slicing, batch-order shuffle, max_steps cap) to within <= 0.002.
"""

import math
import time

import pytest

from scripts.coverage_model import (
    _EXACT_MAX_REPEATS,
    _q_epoch_exact,
    _q_epoch_independent,
    binom_tail,
    min_steps_for_coverage,
    pair_coverage_probability,
    per_epoch_pair_probability,
    plan_coverage,
    plan_for_repeats,
    r1_bound,
)

def test_q_exact_for_single_repeat():
    """R=1 has the closed form (B-1)/(n-1)."""
    assert per_epoch_pair_probability(12, 4, 1) == pytest.approx(3 / 11, rel=1e-12)
    assert per_epoch_pair_probability(12, 2, 1) == pytest.approx(1 / 11, rel=1e-12)
    assert per_epoch_pair_probability(18, 3, 1) == pytest.approx(2 / 17, rel=1e-12)


def test_q_full_bucket_when_batch_covers_bucket():
    """A batch that can hold the whole bucket pairs every image with every other."""
    assert per_epoch_pair_probability(4, 4, 1) == 1.0
    assert per_epoch_pair_probability(3, 5, 1) == 1.0
    assert per_epoch_pair_probability(4, 8, 2) == 1.0


def test_q_increases_with_repeats():
    """More copies per epoch means more chances to meet within the epoch."""
    assert per_epoch_pair_probability(12, 4, 1) < per_epoch_pair_probability(12, 4, 4)
    assert per_epoch_pair_probability(12, 4, 4) < per_epoch_pair_probability(12, 4, 16)


def test_q_saturation_at_large_repeats():
    """R where P(never) < 1e-12 saturates to 1.0; below that it is ~1."""
    assert per_epoch_pair_probability(12, 4, 150) == 1.0
    assert per_epoch_pair_probability(12, 4, 200) == 1.0


def test_q_matches_mc_reference_r8():
    """Pinned against Monte Carlo of the exact kohya loop: 0.8859 +- 0.002."""
    assert abs(per_epoch_pair_probability(12, 4, 8) - 0.8859) <= 0.005


def test_q_matches_mc_reference_r16():
    assert abs(per_epoch_pair_probability(12, 4, 16) - 0.9863) <= 0.005


def test_q_degenerate_single_image():
    """One image in the bucket has no partners."""
    assert per_epoch_pair_probability(1, 4, 3) is None


# ── binom_tail ─────────────────────────────────────────────────────────────
def test_binom_tail_known_value():
    """P(Bin(10, 0.5) >= 5) = 638/1024 exactly."""
    assert abs(binom_tail(5, 10, 0.5) - 638 / 1024) < 1e-12


def test_binom_tail_extremes():
    assert binom_tail(0, 10, 0.3) == 1.0
    assert binom_tail(11, 10, 0.9) == 0.0
    assert binom_tail(5, 10, 1.0) == 1.0
    assert binom_tail(5, 10, 0.0) == 0.0


# ── r1_bound (theoretical maximum, many small epochs) ─────────────────────
def test_r1_bound_closed_form():
    """R=1 scheme: s = 1 - (1 - (B-1)/(n-1))^(M*B/n), to float precision."""
    expected = 1 - (1 - 3 / 11) ** 8
    assert r1_bound(12, 4, 24) == pytest.approx(expected, rel=1e-9)


def test_planned_coverage_leq_r1_bound():
    """Single-epoch plan never beats the many-epoch bound at the same budget."""
    plan = plan_coverage(12, 4, 24)
    assert plan.pair_meet_probability <= r1_bound(12, 4, 24)


# ── pair_coverage_probability (arbitrary (repeats, max_steps) plans) ─────
def test_pair_coverage_full_epoch_equals_q():
    """M == epoch length (t=1): s is exactly the per-epoch Q."""
    s = pair_coverage_probability(12, 4, 8, 24)
    assert s == pytest.approx(per_epoch_pair_probability(12, 4, 8), abs=1e-12)


def test_pair_coverage_partial_epoch_formula():
    """M < S: s = 1 - (1 - Q)^(M/S)."""
    n, B, R, M = 12, 4, 9, 25
    S = math.ceil(n * R / B)  # 27
    q = per_epoch_pair_probability(n, B, R)
    expected = 1.0 - (1.0 - q) ** (M / S)
    assert pair_coverage_probability(n, B, R, M) == pytest.approx(expected, rel=1e-12)


def test_pair_coverage_multi_epoch_manual_plan():
    """Manual R=4 over 300 steps: 25 reshuffled epochs of 12 steps."""
    n, B, R, M = 12, 4, 4, 300
    S = math.ceil(n * R / B)  # 12
    q = per_epoch_pair_probability(n, B, R)
    expected = 1.0 - (1.0 - q) ** (M / S)
    assert pair_coverage_probability(n, B, R, M) == pytest.approx(expected, rel=1e-12)


def test_pair_coverage_monotone_in_budget():
    assert pair_coverage_probability(12, 4, 30, 100) < pair_coverage_probability(12, 4, 30, 360)


def test_pair_coverage_saturation():
    assert pair_coverage_probability(12, 4, 200, 600) == 1.0


def test_pair_coverage_none_cases():
    assert pair_coverage_probability(1, 4, 3, 100) is None
    assert pair_coverage_probability(12, 1, 3, 100) is None
    assert pair_coverage_probability(12, 4, 0, 100) is None
    assert pair_coverage_probability(12, 4, 3, 0) is None


# ── plan_for_repeats (fixed repeats, full statistics) ────────────────────
def test_plan_for_repeats_manual_plan():
    """R=4 over 300 steps: 25 reshuffled epochs of 12 steps, stats from
    the model (no recomputation in the plan)."""
    plan = plan_for_repeats(12, 4, 4, 300)
    assert plan.repeats == 4
    assert plan.steps_per_epoch == 12
    assert plan.epochs == 25
    assert plan.pair_meet_probability == pytest.approx(
        pair_coverage_probability(12, 4, 4, 300), rel=1e-12
    )
    assert plan.expected_partners_seen == pytest.approx(
        11 * plan.pair_meet_probability, rel=1e-12
    )
    assert plan.min_steps_for_target == min_steps_for_coverage(12, 4)


def test_plan_coverage_is_auto_repeats_of_plan_for_repeats():
    """plan_coverage derives repeats = ceil(M*B/n), then delegates."""
    n, B, M = 12, 4, 300
    r = max(1, math.ceil(M * B / n))
    assert plan_coverage(n, B, M) == plan_for_repeats(n, B, r, M)


def test_plan_for_repeats_degenerate_single_image():
    plan = plan_for_repeats(1, 4, 2, 100)
    assert plan.pair_meet_probability is None
    assert plan.expected_partners_seen is None


# ── plan_coverage (epochs + repeats + statistics) ─────────────────────────
def test_plan_single_epoch_full_budget():
    """12 images, bs=4, 600 steps -> repeats=200, one epoch of 600 steps."""
    plan = plan_coverage(12, 4, 600)
    assert plan.repeats == 200
    assert plan.epochs == 1
    assert plan.steps_per_epoch == 600


def test_plan_small_budget_rounds_up():
    """M=25: repeats=ceil(100/12)=9, epoch length 27 >= 25 (capped by max_steps)."""
    plan = plan_coverage(12, 4, 25)
    assert plan.repeats == 9
    assert plan.steps_per_epoch == 27
    assert plan.steps_per_epoch >= plan.max_steps


def test_plan_batch_one():
    """bs=1 has no partners: coverage stats are None, repeats still planned."""
    plan = plan_coverage(12, 1, 1600)
    assert plan.repeats == 134
    assert plan.epochs == 1
    assert plan.pair_meet_probability is None
    assert plan.expected_partners_seen is None


def test_plan_full_coverage_at_large_budget():
    """At mu = M*B/n >= 200 exposures/image, pair coverage is complete."""
    plan = plan_coverage(12, 4, 600)
    assert plan.pair_meet_probability == 1.0
    assert plan.expected_partners_seen == 11.0


def test_plan_partial_coverage_at_small_budget():
    """M=24: planned R=8 -> s = Q(12, 4, 8) ~= 0.886, expected partners ~= 9.7."""
    plan = plan_coverage(12, 4, 24)
    assert abs(plan.pair_meet_probability - 0.8859) <= 0.005
    assert abs(plan.expected_partners_seen - 11 * 0.8859) <= 0.06


def test_plan_degenerate_single_image():
    plan = plan_coverage(1, 4, 100)
    assert plan.pair_meet_probability is None
    assert plan.repeats >= 1


# ── min_steps_for_coverage (the "how many steps do I need" query) ─────────
def test_min_steps_achieves_target():
    """The returned budget must meet the coverage target."""
    m_star = min_steps_for_coverage(12, 4, target_fraction=0.95, confidence=0.95)
    plan = plan_coverage(12, 4, m_star)
    k = math.ceil(0.95 * 11)  # target partner count
    assert binom_tail(k, 11, plan.pair_meet_probability) >= 0.95


def test_min_steps_halved_budget_breaks_target():
    """Halving the budget must fall below the target (guards against a trivial answer)."""
    m_star = min_steps_for_coverage(12, 4, target_fraction=0.95, confidence=0.95)
    plan = plan_coverage(12, 4, m_star // 2)
    k = 11
    assert binom_tail(k, 11, plan.pair_meet_probability) < 0.95


def test_min_steps_reasonable_range():
    m_star = min_steps_for_coverage(12, 4, target_fraction=0.95, confidence=0.95)
    assert 10 <= m_star <= 200


def test_min_steps_batch_one_returns_none():
    assert min_steps_for_coverage(12, 1, target_fraction=0.95) is None


# -- large repeats (0.15 performance fix) ---------------------------------
def test_min_steps_for_1000_images_batch_2_is_computed():
    """The exact path overflowed at the large repeats a 1000-image, bs=2
    validation needs; the fallback must answer quickly and meet the target."""
    started = time.perf_counter()
    m_star = min_steps_for_coverage(1000, 2, target_fraction=0.95, confidence=0.95)
    elapsed = time.perf_counter() - started

    assert isinstance(m_star, int)
    assert 1 <= m_star <= 10_000_000
    assert elapsed < 10.0, elapsed
    repeats = max(1, math.ceil(m_star * 2 / 1000))
    s = pair_coverage_probability(1000, 2, repeats, m_star)
    assert s is not None
    k = math.ceil(0.95 * 999)
    assert binom_tail(k, 999, s) >= 0.95


def test_large_repeat_plans_return_finite_values():
    for n, batch in ((2000, 2), (1000, 3)):
        plan = plan_coverage(n, batch, 1000)
        assert plan.pair_meet_probability is not None
        assert 0.0 <= plan.pair_meet_probability <= 1.0
        assert math.isfinite(plan.expected_partners_seen)
        m_star = min_steps_for_coverage(n, batch)
        assert isinstance(m_star, int) and m_star > 0
    plan = plan_for_repeats(1000, 2, 1000, 1000)
    assert 0.0 <= plan.pair_meet_probability <= 1.0
    assert math.isfinite(plan.expected_partners_seen)


def test_fallback_is_monotone_across_the_threshold():
    repeats = (
        _EXACT_MAX_REPEATS - 1,
        _EXACT_MAX_REPEATS,
        _EXACT_MAX_REPEATS + 1,
        _EXACT_MAX_REPEATS + 2,
        1000,
    )
    values = [per_epoch_pair_probability(50, 2, r) for r in repeats]
    assert all(v is not None for v in values)
    assert values == sorted(values)
    assert len(set(values)) > 1


def test_exact_path_is_kept_up_to_the_threshold():
    assert _EXACT_MAX_REPEATS == 512
    n, batch, repeats = 50, 2, _EXACT_MAX_REPEATS
    assert per_epoch_pair_probability(n, batch, repeats) == pytest.approx(
        _q_epoch_exact(n, batch, repeats), abs=1e-12
    )


def test_fallback_approximates_exact_for_feasible_sizes():
    """The independent-batch model stays within a few points of the exact
    value at the sizes where both are feasible."""
    worst_small = 0.0
    worst_large = 0.0
    for n, batch in ((50, 2), (50, 4), (100, 8), (12, 4)):
        for repeats in (1, 8, 50, 100, 200):
            if batch >= n * repeats:
                continue
            exact = _q_epoch_exact(n, batch, repeats)
            approx = _q_epoch_independent(n, batch, repeats)
            diff = abs(exact - approx)
            if n >= 50:
                worst_large = max(worst_large, diff)
            else:
                worst_small = max(worst_small, diff)
    assert worst_large < 0.02
    assert worst_small < 0.05
