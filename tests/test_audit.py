"""shapley_values scores each distinct prompt once and recovers known games, exactly and by sampling orders."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from choiceaudit.audit import EXACT_LIMIT, coalition_prompts, shapley_values
from choiceaudit.games import Edit, EditGame, Messages, Operation, WordGame
from choiceaudit.shapley import bootstrap_interval, probability

WEIGHTS = {"red": 0.7, "big": -0.4, "new": 0.25, "cheap": 1.1}


def scorer(f: Callable[[Messages], float], *, mass: float = 1.0) -> Callable[[list[Messages]], list[list[float]]]:
    """A stand-in for a model: log p(A) and log p(B) whose difference is f and whose probabilities sum to mass."""

    def score(prompts: list[Messages]) -> list[list[float]]:
        return [
            [math.log(mass) - math.log1p(math.exp(-f(p))), math.log(mass) - math.log1p(math.exp(f(p)))] for p in prompts
        ]

    return score


def additive(prompt: Messages) -> float:
    return sum(weight for word, weight in WEIGHTS.items() if word.upper() in prompt[1].split())


def edit_game() -> EditGame:
    user = "a red big new cheap car"
    ops = []
    for word in WEIGHTS:
        start = user.index(f" {word}") + 1
        ops.append(Operation(word, (Edit(start=start, end=start + len(word), source=word, target=word.upper()),)))
    return EditGame(user=user, operations=tuple(ops))


def test_an_additive_edit_game_gives_each_edit_its_weight() -> None:
    result = shapley_values(edit_game(), scorer(additive, mass=0.8))
    weights = np.array(list(WEIGHTS.values()))
    for effect in (result.phi, result.alone, result.left_out):
        assert np.allclose(effect, weights)
    assert result.se is None and result.marginals is None and result.prompts == 16
    assert result.reference == pytest.approx(0.0) and result.complete == pytest.approx(weights.sum())
    assert result.coverage == pytest.approx(0.8) and result.efficiency_residual < 1e-12
    with pytest.raises(ValueError, match="no sampling error"):
        _ = result.interval


def unanimity(prompt: Messages) -> float:
    """Credit only when "red" and "cheap" are both shown, as an interaction would give."""
    return 2.0 if {"red", "cheap"} <= set(prompt[1].split()) else 0.0


def test_sampled_orders_bracket_the_exact_values() -> None:
    game = WordGame.build(user="a red big new cheap car")
    exact = shapley_values(game, scorer(unanimity))
    assert np.allclose(exact.phi, [0, 1, 0, 0, 1, 0])
    sampled = shapley_values(game, scorer(unanimity), orders=400, seed=7)
    assert sampled.se is not None and sampled.efficiency_residual < 1e-9
    low, high = sampled.interval
    assert np.all((low - 1e-12 <= exact.phi) & (exact.phi <= high + 1e-12))
    assert np.allclose(sampled.alone, exact.alone) and np.allclose(sampled.left_out, exact.left_out)
    assert sampled.marginals is not None
    low_share, high_share = bootstrap_interval(
        marginals=sampled.marginals, statistic=lambda phi: float(np.abs(phi[1]) / np.abs(phi).sum()), seed_value=7
    )
    assert low_share <= 0.5 <= high_share
    again = shapley_values(game, scorer(unanimity), orders=400, seed=7)
    assert np.array_equal(again.phi, sampled.phi)
    assert not np.array_equal(shapley_values(game, scorer(unanimity), orders=400, seed=8).phi, sampled.phi)


def test_each_distinct_prompt_is_scored_once() -> None:
    # "_" is its own reference, so including or excluding it renders the same prompt
    game = WordGame.build(user="pick _ or B")
    seen: list[Messages] = []

    def score(prompts: list[Messages]) -> list[list[float]]:
        seen.extend(prompts)
        return [[-0.5, -1.0]] * len(prompts)

    result = shapley_values(game, score)
    assert result.prompts == len(seen) == len(set(seen)) == 8
    assert seen == coalition_prompts(game)
    assert len(coalition_prompts(game, orders=50, seed=1)) <= 8


def test_a_payoff_transform_changes_the_scale() -> None:
    result = shapley_values(edit_game(), scorer(additive), payoff=probability)
    assert result.phi.sum() == pytest.approx(probability(np.array([sum(WEIGHTS.values())]))[0] - 0.5)


def test_bad_scores_and_impossible_plans_are_refused() -> None:
    game = edit_game()
    with pytest.raises(ValueError, match="x 2"):
        shapley_values(game, lambda prompts: [[-1.0]] * len(prompts))
    with pytest.raises(ValueError, match="non-finite"):
        shapley_values(game, lambda prompts: [[-1.0, -math.inf]] * len(prompts))
    with pytest.raises(ValueError, match="two orders"):
        shapley_values(game, scorer(additive), orders=1)
    big = WordGame.build(user=" ".join(["w"] * (EXACT_LIMIT + 1)))
    with pytest.raises(ValueError, match="sample orders"):
        shapley_values(big, scorer(additive))
