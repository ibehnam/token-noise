"""The estimators reproduce known games, the paper's Appendix B numbers, and an exact logit's WTP."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import numpy as np
import pytest

from token_noise.shapley import (
    attribute_share,
    attribute_to_other_ratio,
    bootstrap_interval,
    chain_masks,
    exact_shapley,
    mass_ratio,
    monte_carlo,
    permutations,
    wtp,
)


def values_of(players: int, v: Callable[[frozenset[int]], float]) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    return np.array([v(frozenset(i for i in range(players) if m >> i & 1)) for m in range(1 << players)], dtype=float)


def test_exact_additive_and_unanimity_games() -> None:
    weights = [0.5, -1.0, 2.0, 0.25]
    additive = values_of(4, lambda s: sum(weights[i] for i in s))
    assert np.allclose(exact_shapley(values=additive), weights)
    unanimity = values_of(4, lambda s: 1.0 if {0, 2} <= s else 0.0)
    assert np.allclose(exact_shapley(values=unanimity), [0.5, 0.0, 0.5, 0.0])
    with pytest.raises(ValueError, match="2\\^n"):
        exact_shapley(values=np.zeros(6))


def test_appendix_b_counterexample() -> None:
    # v = [a] - 1/3 [b] - [{a, b, c}]: phi = (2/3, -2/3, -1/3), R 2/3 and q 2/5; pooling b and c gives (1/2, -5/6),
    # R 3/5 and q 3/8 (Appendix B.4).
    game = values_of(3, lambda s: float(0 in s) - float(1 in s) / 3 - float({0, 1, 2} <= s))
    phi = exact_shapley(values=game)
    assert np.allclose(phi, [2 / 3, -2 / 3, -1 / 3])
    attribute = np.array([True, False, False])
    assert attribute_to_other_ratio(phi=phi, attribute=attribute) == pytest.approx(2 / 3)
    assert attribute_share(phi=phi, attribute=attribute) == pytest.approx(2 / 5)
    pooled = exact_shapley(values=values_of(2, lambda s: float(0 in s) - float(1 in s) / 3 - float({0, 1} <= s)))
    assert np.allclose(pooled, [1 / 2, -5 / 6])
    assert attribute_to_other_ratio(phi=pooled, attribute=np.array([True, False])) == pytest.approx(3 / 5)
    assert attribute_share(phi=pooled, attribute=np.array([True, False])) == pytest.approx(3 / 8)


def test_monte_carlo_converges_and_is_efficient() -> None:
    players = 6
    table = np.random.default_rng(7).normal(size=1 << players)
    table[0] = 0.0
    exact = exact_shapley(values=table)
    perms = permutations(seed_value=11, players=players, count=4000)
    masks = np.array(chain_masks(perms=perms), dtype=np.int64)
    order = np.concatenate([np.full((perms.shape[0], 1), -1, dtype=np.int64), perms], axis=1)
    estimate = monte_carlo(order=order, payoffs=table[masks])
    assert estimate.efficiency_residual < 1e-9
    assert np.all(np.abs(estimate.phi - exact) < 4 * estimate.se + 1e-12)


def test_orders_extend_one_stream_and_masks_never_overflow() -> None:
    assert np.array_equal(
        permutations(seed_value=3, players=9, count=5), permutations(seed_value=3, players=9, count=8)[:5]
    )
    perms = permutations(seed_value=1, players=70, count=3)
    for order, chain in zip(perms.tolist(), chain_masks(perms=perms)):
        assert chain[0] == 0 and chain[-1] == (1 << 70) - 1
        assert all(chain[k + 1] == chain[k] | 1 << order[k] for k in range(70))


def test_summaries_are_scale_and_label_invariant() -> None:
    phi = np.array([0.8, -0.3, 0.1, -0.05])
    attribute = np.array([True, False, False, True])
    for summary in (attribute_share, attribute_to_other_ratio):
        assert summary(phi=phi, attribute=attribute) == pytest.approx(summary(phi=-2.5 * phi, attribute=attribute))


def test_summaries_of_a_game_with_zero_attribution_are_nan() -> None:
    zero, attribute = np.zeros(4), np.array([True, False, False, False])
    assert math.isnan(attribute_share(phi=zero, attribute=attribute))
    assert math.isnan(attribute_to_other_ratio(phi=zero, attribute=attribute))
    assert attribute_to_other_ratio(phi=np.array([1.0, 0.0, 0.0, 0.0]), attribute=attribute) == math.inf
    assert mass_ratio(numerator=1.0, denominator=4.0) == 0.25


def test_bootstrap_interval_is_reproducible_and_brackets_the_estimate() -> None:
    marginals = np.random.default_rng(2).normal(loc=[1.0, -0.2, 0.1], scale=0.5, size=(1000, 3))
    attribute = np.array([True, False, False])

    def share(phi: np.ndarray[tuple[int], np.dtype[np.float64]]) -> float:
        return attribute_share(phi=phi, attribute=attribute)

    low, high = bootstrap_interval(marginals=marginals, statistic=share, seed_value=5)
    assert (low, high) == bootstrap_interval(marginals=marginals, statistic=share, seed_value=5)
    assert low < share(marginals.mean(axis=0)) < high


def flight_differences() -> tuple[np.ndarray[tuple[int], np.dtype[np.float64]], ...]:
    """Price and travel-time differences of the 16 flight tasks: every combination of $200 or $350 and 2 or 5 hours
    for each option (Section 3.1)."""
    tasks = list(itertools.product((200.0, 350.0), (2.0, 5.0), (200.0, 350.0), (2.0, 5.0)))
    return np.array([a - c for a, _, c, _ in tasks]), np.array([b - d for _, b, _, d in tasks])


def test_wtp_recovers_an_exact_logit() -> None:
    dprice = np.array([150.0 * x for x in (0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0)])
    dtime = np.array([3.0 * x for x in (0, 0, 0, 1, 1, 1, -1, -1, -1, 1, -1, 1, -1, -1, 1, 0)])
    f = 0.3 - 0.02 * dprice - 0.8 * dtime
    result = wtp(f=f, dprice=dprice, dsecond=dtime, more_is_better=False)
    assert result.wtp == pytest.approx(40.0)
    assert result.se_within == pytest.approx(0.0, abs=1e-6)


def test_wtp_se_price_and_the_undefined_cases() -> None:
    dprice = np.array([150.0 * x for x in (0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0)])
    dtime = np.array([3.0 * x for x in (0, 0, 0, 1, 1, 1, -1, -1, -1, 1, -1, 1, -1, -1, 1, 0)])
    noisy = 0.3 - 0.02 * dprice - 0.8 * dtime + np.random.default_rng(5).normal(scale=0.3, size=16)
    result = wtp(f=noisy, dprice=dprice, dsecond=dtime, more_is_better=False)
    x = np.column_stack([np.ones(16), dprice, dtime])
    beta = np.linalg.solve(x.T @ x, x.T @ noisy)
    residuals = noisy - x @ beta
    covariance = float(residuals @ residuals) / 13 * np.linalg.inv(x.T @ x)
    assert result.se_price == pytest.approx(math.sqrt(covariance[1, 1]))
    assert result.defined and result.wtp == pytest.approx(beta[2] / beta[1])
    # On the flight tasks (a balanced 2^4 factorial), log-odds without a price effect give a price coefficient of
    # exactly zero, and a positive one fails the rule: both yield NaN and defined=False, never an exception.
    dprice, dtime = flight_differences()
    for f in (np.full(16, 1.5), 0.3 - 0.8 * dtime, 0.01 * dprice - 0.8 * dtime):
        undefined = wtp(f=f, dprice=dprice, dsecond=dtime, more_is_better=False)
        assert not undefined.defined
        assert math.isnan(undefined.wtp) and math.isnan(undefined.se_within)
    assert wtp(f=0.3 - 0.8 * dtime, dprice=dprice, dsecond=dtime, more_is_better=False).beta_price == 0.0
