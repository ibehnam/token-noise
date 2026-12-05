"""Shapley values of a prompt game from your scorer (Sections 3.2 and 3.6 of the paper).

The scorer is yours: it takes a list of prompts and returns, for each, the raw log-probabilities of the two answer
labels at the answer position, log p(A) and log p(B) (Section 3.1 and Appendix C.1). This package never calls a model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from token_noise.games import EditGame, Messages, WordGame, prompt_id
from token_noise.shapley import INTERVAL_Z, Floats, Ints, chain_masks, exact_shapley, monte_carlo, permutations

Game = EditGame | WordGame
Scorer = Callable[[list[Messages]], npt.ArrayLike]  # n prompts -> n x 2 array of (log p(A), log p(B))
Payoff = Callable[[Floats], Floats]
EXACT_LIMIT = 20  # an exact game scores 2^n prompts; a larger game samples orders instead


@dataclass(frozen=True)
class Attribution:
    names: tuple[str, ...]
    phi: Floats  # Shapley values, in log-odds unless a payoff transform was applied
    se: Floats | None  # Monte Carlo standard errors; None for an exact game
    alone: Floats  # v({i}): the change of the reference's score when the player alone is added
    left_out: Floats  # v(N) - v(N minus i): the score the complete prompt loses without the player
    reference: float  # the score of the reference prompt, f(x_empty)
    complete: float  # the score of the complete prompt, f(x_N)
    coverage: float  # p(A) + p(B) at the complete prompt before rescaling (Appendix C.1)
    efficiency_residual: float  # |sum of phi - (f(x_N) - f(x_empty))|
    prompts: int  # distinct prompts scored
    marginals: Floats | None  # orders x players marginal contributions, for bootstrap_interval; None when exact

    @property
    def interval(self) -> tuple[Floats, Floats]:
        """Each player's interval phi +/- 1.96 se (Appendix C.3)."""
        if self.se is None:
            raise ValueError("an exact game has no sampling error")
        return self.phi - INTERVAL_Z * self.se, self.phi + INTERVAL_Z * self.se


@dataclass(frozen=True)
class _Plan:
    masks: list[int]  # every coalition scored, in first-use order, possibly repeated
    perms: Ints | None  # the sampled orders; None for an exact game
    chains: list[list[int]] | None  # the coalitions along every order


def _plan(*, game: Game, orders: int | None, seed: int) -> _Plan:
    n, full = game.size, (1 << game.size) - 1
    if orders is None:
        if n > EXACT_LIMIT:
            raise ValueError(f"an exact game of {n} players needs 2^{n} prompts; sample orders instead")
        return _Plan(masks=list(range(1 << n)), perms=None, chains=None)
    if orders < 2:
        raise ValueError("standard errors need at least two orders")
    perms = permutations(seed_value=seed, players=n, count=orders)
    chains = chain_masks(perms=perms)
    probes = [1 << i for i in range(n)] + [full ^ (1 << i) for i in range(n)]  # alone and left-out coalitions
    return _Plan(masks=[m for chain in chains for m in chain] + probes, perms=perms, chains=chains)


def _distinct(*, game: Game, masks: list[int]) -> tuple[dict[int, int], list[Messages]]:
    """Each coalition's row among the distinct prompts, and those prompts in first-use order."""
    rows: dict[str, int] = {}
    row_of: dict[int, int] = {}
    prompts: list[Messages] = []
    for mask in dict.fromkeys(masks):
        prompt = game.render(mask=mask)
        key = prompt_id(messages=prompt)
        if key not in rows:
            rows[key] = len(prompts)
            prompts.append(prompt)
        row_of[mask] = rows[key]
    return row_of, prompts


def coalition_prompts(game: Game, *, orders: int | None = None, seed: int = 0) -> list[Messages]:
    """The distinct prompts that shapley_values scores, with the same arguments: their count is the audit's cost
    (Section 5.2), and a scorer may look them up after scoring them elsewhere."""
    return _distinct(game=game, masks=_plan(game=game, orders=orders, seed=seed).masks)[1]


def shapley_values(
    game: Game, score: Scorer, *, orders: int | None = None, seed: int = 0, payoff: Payoff | None = None
) -> Attribution:
    """Exact Shapley values when `orders` is None, every coalition scored; otherwise estimates from `orders` random
    orders of the players drawn with `seed` (Section 3.6). The score of a prompt is the log-odds
    log p(A) - log p(B), or `payoff` of it, such as token_noise.shapley.probability (Appendix E.1)."""
    plan = _plan(game=game, orders=orders, seed=seed)
    row_of, prompts = _distinct(game=game, masks=plan.masks)
    logprobs = np.asarray(score(prompts), dtype=np.float64)
    if logprobs.shape != (len(prompts), 2):
        raise ValueError(f"the scorer must return {len(prompts)} x 2 log-probabilities, not {logprobs.shape}")
    broken = np.flatnonzero(~np.isfinite(logprobs).all(axis=1))
    if broken.size:
        raise ValueError(f"{broken.size} prompts got non-finite log-probabilities, the first {prompts[broken[0]]!r}")
    f = logprobs[:, 0] - logprobs[:, 1]
    if payoff is not None:
        f = payoff(f)
    n, full = game.size, (1 << game.size) - 1
    if plan.perms is None or plan.chains is None:
        values = f[[row_of[m] for m in range(1 << n)]]
        phi, se, marginals = exact_shapley(values=values), None, None
        residual = abs(float(phi.sum()) - float(values[-1] - values[0]))
    else:
        payoffs = f[np.array([[row_of[m] for m in chain] for chain in plan.chains])]
        order = np.concatenate([np.full((plan.perms.shape[0], 1), -1, dtype=np.int64), plan.perms], axis=1)
        estimate = monte_carlo(order=order, payoffs=payoffs)
        phi, se, marginals, residual = estimate.phi, estimate.se, estimate.marginals, estimate.efficiency_residual
    reference, complete = float(f[row_of[0]]), float(f[row_of[full]])
    return Attribution(
        names=game.names,
        phi=phi,
        se=se,
        alone=f[[row_of[1 << i] for i in range(n)]] - reference,
        left_out=complete - f[[row_of[full ^ (1 << i)] for i in range(n)]],
        reference=reference,
        complete=complete,
        coverage=float(np.exp(logprobs[row_of[full]]).sum()),
        efficiency_residual=residual,
        prompts=len(prompts),
        marginals=marginals,
    )
