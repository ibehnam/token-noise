"""Shapley estimators and attribution summaries for prompt games.

Scores are log-odds of the two answer labels (Section 3.1 of the paper) unless a payoff transform is applied first.
An exact game takes the score of every coalition, indexed by bitmask; a sampled game takes random orders of the
players and the score after each addition along every order (Section 3.6 and Appendix C.3).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]
INTERVAL_Z = 1.96  # a component's interval is phi +/- 1.96 standard errors (Appendix C.3)


def probability(f: Floats) -> Floats:
    """p(A; x) from log-odds, a payoff transform for the robustness checks of Appendix E.1."""
    return 1.0 / (1.0 + np.exp(-f))


def log_probability(f: Floats) -> Floats:
    """log p(A; x) from log-odds, a payoff transform for the robustness checks of Appendix E.1."""
    return -np.log1p(np.exp(-f))


def shapley_weights(*, players: int) -> Floats:
    """w[s] = s! (n - s - 1)! / n! for coalitions of size s = 0, ..., n - 1 that exclude the player."""
    return np.array(
        [math.factorial(s) * math.factorial(players - s - 1) / math.factorial(players) for s in range(players)]
    )


def exact_shapley(*, values: Floats) -> Floats:
    """Shapley values from the value of every coalition; values[mask] is v of the coalition with those bits."""
    count = int(values.shape[0])
    players = count.bit_length() - 1
    if count != 1 << players:
        raise ValueError("an exact game needs the value of all 2^n coalitions")
    masks: Ints = np.arange(count, dtype=np.int64)
    sizes = np.array([m.bit_count() for m in range(count)])
    weights = shapley_weights(players=players)
    phi = np.empty(players)
    for i in range(players):
        without = masks[(masks >> i) & 1 == 0]
        phi[i] = float(np.sum(weights[sizes[without]] * (values[without | (1 << i)] - values[without])))
    return phi


def permutations(*, seed_value: int, players: int, count: int) -> Ints:
    """The first `count` orders of numpy.random.default_rng(seed_value); row t is order t, so a larger count extends
    the same stream (Appendix F)."""
    rng = np.random.default_rng(seed_value)
    return np.stack([rng.permutation(players) for _ in range(count)]).astype(np.int64)


def chain_masks(*, perms: Ints) -> list[list[int]]:
    """Coalition bitmasks along every order: entry k of row t holds the first k players of order t. Python integers
    never overflow, so a game may have any number of players."""
    chains: list[list[int]] = []
    for order in perms.tolist():
        mask, chain = 0, [0]
        for player in order:
            mask |= 1 << player
            chain.append(mask)
        chains.append(chain)
    return chains


@dataclass(frozen=True)
class MonteCarlo:
    phi: Floats
    se: Floats
    marginals: Floats  # T x n: row t holds every player's marginal contribution in order t
    efficiency_residual: float


def monte_carlo(*, order: Ints, payoffs: Floats) -> MonteCarlo:
    """The order-sampling estimator and its standard errors (Appendix C.3).

    order[t, k] is the player added at step k of order t (column 0 is the empty coalition and holds -1);
    payoffs[t, k] is the score of the coalition after step k.
    """
    count, steps = payoffs.shape
    deltas = np.diff(payoffs, axis=1)
    marginals = np.zeros((count, steps - 1))
    marginals[np.arange(count)[:, None], order[:, 1:]] = deltas
    phi = marginals.mean(axis=0)
    se = marginals.std(axis=0, ddof=1) / math.sqrt(count)
    total = float(np.mean(payoffs[:, -1] - payoffs[:, 0]))
    return MonteCarlo(phi=phi, se=se, marginals=marginals, efficiency_residual=abs(float(phi.sum()) - total))


def mass_ratio(*, numerator: float, denominator: float) -> float:
    """A ratio of two absolute masses: infinite when only the denominator is zero, NaN when both are (a game with
    zero total attribution), so that no summary of such a game aborts a whole table."""
    if denominator == 0.0:
        return math.nan if numerator == 0.0 else math.inf
    return numerator / denominator


def attribute_share(*, phi: Floats, attribute: Bools) -> float:
    """q = M_A / (M_A + M_other), the attribute players' share of all absolute credit (Section 3.5); NaN when every
    Shapley value is zero, where it is undefined."""
    mass = np.abs(phi)
    return mass_ratio(numerator=float(mass[attribute].sum()), denominator=float(mass.sum()))


def attribute_to_other_ratio(*, phi: Floats, attribute: Bools) -> float:
    """R = M_A / M_other (Appendix B.4); infinite when only M_other is zero, NaN when both masses are."""
    mass = np.abs(phi)
    return mass_ratio(numerator=float(mass[attribute].sum()), denominator=float(mass[~attribute].sum()))


def bootstrap_interval(
    *, marginals: Floats, statistic: Callable[[Floats], float], seed_value: int, resamples: int = 1000
) -> tuple[float, float]:
    """95 percent percentile interval of a summary of the Shapley values over bootstrap resamples of the orders
    (Section 3.6): each resample draws whole rows, so the players' contributions within an order stay paired,
    averages them first, and applies `statistic` (a mass, a share, a ratio) last. Draws come from
    numpy.random.default_rng([seed_value, 1]) (Appendix F)."""
    rng = np.random.default_rng([seed_value, 1])
    count = marginals.shape[0]
    values = np.empty(resamples)
    for b in range(resamples):
        values[b] = statistic(marginals[rng.integers(0, count, count)].mean(axis=0))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


@dataclass(frozen=True)
class Wtp:
    alpha: float
    beta_price: float
    se_price: float
    beta_second: float
    wtp: float  # NaN unless defined
    se_within: float  # NaN unless defined
    defined: bool


def wtp(*, f: Floats, dprice: Floats, dsecond: Floats, more_is_better: bool) -> Wtp:
    """OLS of task log-odds on an intercept and the attribute differences; WTP by the slope ratio (Appendix D.6).

    WTP and its delta-method se_within are reported only when defined, that is when beta_price < 0 and
    |beta_price| >= 2 se_price; otherwise, a zero price coefficient included, both are NaN.
    """
    design = np.column_stack([np.ones_like(f), dprice, dsecond])
    beta, *_ = np.linalg.lstsq(design, f, rcond=None)
    residuals = f - design @ beta
    dof = f.shape[0] - design.shape[1]
    sigma2 = float(residuals @ residuals) / dof
    covariance = sigma2 * np.linalg.inv(design.T @ design)
    alpha, beta_price, beta_second = (float(b) for b in beta)
    se_price = math.sqrt(max(0.0, float(covariance[1, 1])))
    defined = beta_price < 0 and abs(beta_price) >= 2 * se_price
    value = se_within = math.nan
    if defined:
        sign = 1.0 if more_is_better else -1.0
        value = -sign * beta_second / beta_price
        gradient = np.array([-value / beta_price, -sign / beta_price])  # d WTP / d (beta_price, beta_second)
        se_within = math.sqrt(max(0.0, float(gradient @ covariance[1:, 1:] @ gradient)))
    return Wtp(
        alpha=alpha,
        beta_price=beta_price,
        se_price=se_price,
        beta_second=beta_second,
        wtp=value,
        se_within=se_within,
        defined=defined,
    )


def cosine_agreement(*, a: Floats, b: Floats) -> float:
    """Cosine similarity of two models' absolute attribution vectors; normalizing each vector first changes nothing."""
    x: Floats = np.abs(a) / float(np.abs(a).sum())
    y: Floats = np.abs(b) / float(np.abs(b).sum())
    return float(np.sum(x * y)) / (float(np.sqrt(np.sum(x * x))) * float(np.sqrt(np.sum(y * y))))


def spearman(*, a: Floats, b: Floats) -> float:
    """Spearman rank correlation: the Pearson correlation of average ranks, as scipy.stats.spearmanr computes it."""
    return float(np.corrcoef(stats.rankdata(a), stats.rankdata(b))[0, 1])
