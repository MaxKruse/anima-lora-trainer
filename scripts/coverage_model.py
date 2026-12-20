"""Pair-coverage model for LoRA training batch composition.

Why this module exists
----------------------
The "many small batches" policy only helps if batch composition stays
random: an image's gradient contribution should be paired with a
representative mix of the rest of the dataset, not a fixed clique.
This module answers the planning question:

    Given N images, batch size B, and a step budget M,
    how many repeats/epochs give good pair coverage, and
    what coverage does a given budget actually buy?

Model
-----
kohya-ss shuffles each aspect-ratio bucket per epoch (fresh seed) and
cuts consecutive batches of size B (last batch of a bucket may be
short). Batches never mix buckets, so pair coverage is per-bucket;
planning uses the single-bucket worst case (n = N), which is
conservative: a real multi-bucket dataset has smaller buckets and
therefore higher actual coverage.

For a bucket with n images, R repeats per epoch, batch size B:

  Q(n, B, R) = P(a given image i meets a specific other image x in at
  least one batch within one epoch).

  Computed exactly as a block-occupancy sum (see _q_epoch_exact):
  P(never) = sum over i-copy assignments of
      prod_blocks C(b_j, i_j) * C(U, R) / (C(m, R) * C(m-R, R))
  where U is the count of free (i-unoccupied) slots.

  Epochs are independent (fresh shuffle seed), so T epochs give
      s = 1 - (1 - Q)^T.

  Q is computed exactly for non-saturated cases up to _EXACT_MAX_REPEATS
  (512) repeats per epoch, and returns 1.0 when the independent-batch
  lower bound on coverage shows P(never) < 1e-12. Above that threshold
  the exact O(R^2) tables lose precision in the log-space sum (and become
  too expensive), so Q uses the independent-batch model directly:
  P(never) = num^d, where num is the chance that one i-batch avoids the
  partner and d is the expected number of i-batches per epoch. In the
  large-R region the model overestimates P(never), so its Q is a lower
  bound on coverage; it stays within ~0.02 of the exact value for buckets
  of 50+ images at feasible repeat counts (tests pin the comparison).

Recommended split for a budget M:
  The total exposure mu = M*B/n drives coverage; the (R, T) split
  matters only second-order (at mu = 8 the best/worst split differ by
  ~0.04 in s; at real budgets mu >= 200 both are complete to >15
  decimals). Epoch boundaries cost a reshuffle, so we minimize them:

      repeats = max(1, ceil(M*B/n)),  epochs = 1

  The "many small epochs" (R = 1) scheme is the theoretical coverage
  bound:  s_r1 = 1 - (1 - Q(n, B, 1))^(M*B/n).

Coverage count:
  C = number of distinct partners a given image meets ~ Bin(n-1, s)
  (within-batch sampling is without replacement, so the true
  distribution is slightly tighter; validated vs simulation).

All reference values were validated against a Monte Carlo simulation
of kohya's exact epoch loop (per-bucket permutation, batch slicing,
batch-order shuffle, max_steps cap) to within Monte Carlo error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

# P(never) below this is numerically indistinguishable from 1.0 coverage.
_SATURATION_LOG = math.log(1e-12)
_INF = float("inf")
_NEG_INF = float("-inf")
# Exact block-occupancy rows cost O(R^2) memory and time and lose
# precision in the log-space sum at large R; above this many repeats per
# epoch the independent-batch approximation is used instead.
_EXACT_MAX_REPEATS = 512


def _log_comb(a: int, b: int) -> float:
    """log(C(a, b)), -inf when out of range."""
    if b < 0 or b > a:
        return _NEG_INF
    return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)


def _is_saturated(n: int, B: int, R: int) -> bool:
    """True when per-epoch P(never) < 1e-12 (safe: the independent-batch
    model overestimates P(never), so the true value is lower)."""
    m = n * R
    if B >= m:
        return True
    a = m - 1
    # P(x absent from one i-batch's partner slots), independent model
    num = 1.0
    for t in range(B - 1):
        num *= (a - R - t) / (a - t)
    q = 1.0 - num
    if q >= 1.0:
        return True
    if q <= 0.0:
        return False
    # expected number of distinct i-batches per epoch
    s = math.ceil(m / B)
    num2 = 1.0
    for t in range(B):
        num2 *= (m - R - t) / (m - t)
    d = s * (1.0 - num2)
    return d * math.log(num) < _SATURATION_LOG


def _log_absent_ratio(slots: int, special: int, draws: int) -> float:
    """log P(`draws` slots drawn without replacement from `slots` avoid
    all `special` marked slots). Summing log1p terms keeps 1 - ratio
    accurate at large slot counts; -inf when a draw must hit one."""
    log_p = 0.0
    for t in range(draws):
        remaining = slots - t
        if special >= remaining:
            return _NEG_INF
        log_p += math.log1p(-special / remaining)
    return log_p


def _q_epoch_independent(n: int, B: int, R: int) -> float:
    """Q(n, B, R) from the independent-batch model (large-R fallback).

    P(never) = num^d with num the chance that one i-batch's partner slots
    avoid the partner image and d the expected number of i-batches per
    epoch. In the large-R fallback region the model overestimates
    P(never), so Q is a lower bound on coverage; the difference from the
    exact value is small for real bucket sizes and repeats (see the
    module docstring and tests)."""
    m = n * R
    log_num = _log_absent_ratio(m - 1, R, B - 1)
    if log_num == _NEG_INF:
        return 1.0
    log_num2 = _log_absent_ratio(m, R, B)
    batches = math.ceil(m / B)
    if log_num2 == _NEG_INF:
        expected_batches = float(batches)
    else:
        expected_batches = batches * (-math.expm1(log_num2))
    log_never = expected_batches * log_num
    if log_never >= 0.0:
        return 0.0
    return min(1.0, max(0.0, -math.expm1(log_never)))


@lru_cache(maxsize=256)
def _q_epoch_at_threshold(n: int, B: int) -> float:
    """Exact Q at the largest exact repeat count: the fallback never goes
    below this floor, so coverage does not dip at the switch-over."""
    return _q_epoch_exact(n, B, _EXACT_MAX_REPEATS)


def _poly_rows(
    R: int, B: int, f: list[float]
) -> tuple[list[list[float]], list[float]]:
    """Normalized rows[d][k] = [x^k]((1+x)^B - 1)^d plus log norms."""
    rows = [[0.0] * (R + 1) for _ in range(R + 1)]
    rows[0][0] = 1.0
    log_norms = [0.0] * (R + 1)
    for d in range(1, R + 1):
        prev, row = rows[d - 1], rows[d]
        # Row d-1 is nonzero only for k in [d-1, min(R, B*(d-1))];
        # skipping the empty tail and head keeps the same values and
        # addition order while avoiding the full R+1 scan per row.
        lo = d - 1
        hi = min(R, B * lo)
        full_until = min(hi, R - B)
        for k in range(lo, full_until + 1):
            v = prev[k]
            for j in range(1, B + 1):
                row[k + j] += v * f[j]
        for k in range(max(lo, full_until + 1), hi + 1):
            v = prev[k]
            for j in range(1, R - k + 1):
                row[k + j] += v * f[j]
        row_hi = min(R, B * d)
        total = sum(row)
        if total > 0.0:
            for k in range(d, row_hi + 1):
                row[k] /= total
            log_norms[d] = log_norms[d - 1] + math.log(total)
    return rows, log_norms


def _q_epoch_exact(n: int, B: int, R: int) -> float:
    """Exact per-epoch pair-meet probability Q(n, B, R).

    Blocks: S = ceil(nR/B) batch sizes, all B except possibly a short
    last block. Full blocks are identical, so after t of them the state
    (k i-copies placed, d blocks occupied) has weight
        C(t, d) * [x^k] ((1+x)^B - 1)^d
    computed by truncated convolution with row normalization to keep
    float64 values bounded (log-space accumulation at the end).
    """
    m = n * R
    if B >= m:
        return 1.0
    S = math.ceil(m / B)
    last = m % B
    nfull = S if last == 0 else S - 1

    f = [0.0] + [float(math.comb(B, j)) for j in range(1, B + 1)]
    rows, log_norms = _poly_rows(R, B, f)

    def log_poly(d: int, k: int) -> float:
        if k < 0 or k > R or d > R or rows[d][k] <= 0.0:
            return _NEG_INF
        return log_norms[d] + math.log(rows[d][k])

    log_den = _log_comb(m, R) + _log_comb(m - R, R)
    log_terms: list[float] = []
    for d in range(min(R, nfull) + 1):
        c_log = _log_comb(nfull, d)
        if c_log == _NEG_INF:
            continue
        # last block unoccupied: all R i-copies in full blocks
        t = c_log + log_poly(d, R) + _log_comb(m - d * B, R)
        if t != _NEG_INF:
            log_terms.append(t)
        if last:
            free_last = m - d * B - last
            for j in range(1, min(last, R) + 1):
                t = (
                    c_log
                    + log_poly(d, R - j)
                    + _log_comb(last, j)
                    + _log_comb(free_last, R)
                )
                if t != _NEG_INF:
                    log_terms.append(t)
    if not log_terms:
        return 1.0
    mx = max(log_terms)
    p_never = math.exp(mx - log_den) * sum(math.exp(t - mx) for t in log_terms)
    return max(0.0, 1.0 - p_never)


@lru_cache(maxsize=2048)
def per_epoch_pair_probability(
    num_images: int, batch_size: int, repeats: int
) -> float | None:
    """Q(n, B, R): P(a specific other image is batched with a given image
    at least once in one epoch). None when no pairing is possible
    (fewer than 2 images or batch size < 2)."""
    if num_images < 2 or batch_size < 2 or repeats < 1:
        return None
    if _is_saturated(num_images, batch_size, repeats):
        return 1.0
    if repeats > _EXACT_MAX_REPEATS:
        return max(
            _q_epoch_independent(num_images, batch_size, repeats),
            _q_epoch_at_threshold(num_images, batch_size),
        )
    return _q_epoch_exact(num_images, batch_size, repeats)


def r1_bound(num_images: int, batch_size: int, max_steps: int) -> float | None:
    """Theoretical max per-pair meet probability at step budget M:
    the R=1 ("many small epochs") scheme. None when pairing is impossible."""
    if num_images < 2 or batch_size < 2 or max_steps <= 0:
        return None
    q1 = per_epoch_pair_probability(num_images, batch_size, 1)
    mu = max_steps * batch_size / num_images
    if q1 >= 1.0:
        return 1.0
    return 1.0 - (1.0 - q1) ** mu


def pair_coverage_probability(
    num_images: int,
    batch_size: int,
    repeats: int,
    max_steps: int,
) -> float | None:
    """Per-pair meet probability s for an arbitrary (repeats, max_steps)
    plan: P(a specific other image is batched with a given image at
    least once across the M-step run).

    With R repeats, an epoch holds S = ceil(n*R/B) batches; the run
    executes T = M/S of it (possibly partial):
        s = 1 - (1 - Q(n, B, R)) ** T

    None when pairing is impossible (n < 2, B < 2, R < 1, M <= 0).
    """
    if num_images < 2 or batch_size < 2 or repeats < 1 or max_steps <= 0:
        return None
    q = per_epoch_pair_probability(num_images, batch_size, repeats)
    steps_per_epoch = math.ceil(num_images * repeats / batch_size)
    t = max_steps / steps_per_epoch
    if q >= 1.0:
        return 1.0
    return 1.0 - (1.0 - q) ** t


def binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Bin(n, p), exact (sums the shorter side)."""
    if n < 0 or k > n:
        return 0.0
    if k <= 0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp = math.log(p)
    lq = math.log(1.0 - p)
    lg_n = math.lgamma(n + 1)

    def pmf(i: int) -> float:
        log_w = lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        return math.exp(log_w + i * lp + (n - i) * lq)

    if n - k + 1 <= k:
        return sum(pmf(i) for i in range(k, n + 1))
    return 1.0 - sum(pmf(i) for i in range(0, k))


@dataclass(frozen=True)
class CoveragePlan:
    """Coverage statistics for a (repeats, max_steps) training plan."""

    num_images: int
    batch_size: int
    max_steps: int
    repeats: int
    epochs: int
    steps_per_epoch: int
    pair_meet_probability: float | None  # s across the planned M-step run
    expected_partners_seen: float | None  # (n-1) * s
    min_steps_for_target: int | None  # M* for 95% partners at 95% confidence
    target_fraction: float = 0.95
    confidence: float = 0.95


def min_steps_for_coverage(
    num_images: int,
    batch_size: int,
    target_fraction: float = 0.95,
    confidence: float = 0.95,
) -> int | None:
    """Minimum step budget M such that, under the single-epoch plan,
    P(a given image meets at least ceil(target_fraction * (n-1)) other
    images) >= confidence. None when pairing is impossible."""
    if num_images < 2 or batch_size < 2:
        return None
    k = max(1, math.ceil(target_fraction * (num_images - 1)))

    def achieved(m: int) -> bool:
        r = max(1, math.ceil(m * batch_size / num_images))
        s = pair_coverage_probability(num_images, batch_size, r, m)
        if s is None:
            return False
        return binom_tail(k, num_images - 1, s) >= confidence

    lo, hi = 1, max(1, num_images * batch_size)
    while not achieved(hi):
        hi *= 2
        if hi > 10_000_000:
            return None
    while lo < hi:
        mid = (lo + hi) // 2
        if achieved(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def plan_for_repeats(
    num_images: int,
    batch_size: int,
    repeats: int,
    max_steps: int,
) -> CoveragePlan:
    """Coverage statistics for a plan with fixed repeats R.

    An epoch is S = ceil(n*R/B) steps; the M-step run executes
    T = ceil(M/S) epochs of it (S >= M for the auto budget, so the
    auto plan runs exactly one epoch). Single-bucket assumption
    (n = N): conservative.
    """
    n = max(0, int(num_images))
    B = max(0, int(batch_size))
    M = max(0, int(max_steps))
    R = max(1, int(repeats))
    steps_per_epoch = math.ceil(n * R / B) if B > 0 else n * R
    epochs = math.ceil(M / steps_per_epoch) if M > 0 and steps_per_epoch > 0 else 0
    s = pair_coverage_probability(n, B, R, M)
    expected = (n - 1) * s if s is not None else None
    m_star = min_steps_for_coverage(n, B) if s is not None else None
    return CoveragePlan(
        num_images=n,
        batch_size=B,
        max_steps=M,
        repeats=R,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pair_meet_probability=s,
        expected_partners_seen=expected,
        min_steps_for_target=m_star,
    )


def plan_coverage(num_images: int, batch_size: int, max_steps: int) -> CoveragePlan:
    """Plan (repeats, epochs) for a step budget and its coverage stats.

    repeats = ceil(M*B/n) keeps the full budget in one epoch, which
    minimizes reshuffle overhead; delegates to plan_for_repeats.
    """
    n = max(0, int(num_images))
    B = max(0, int(batch_size))
    M = max(0, int(max_steps))
    if n > 0 and B > 0 and M > 0:
        repeats = max(1, math.ceil(M * B / n))
    else:
        repeats = 1
    return plan_for_repeats(n, B, repeats, M)
