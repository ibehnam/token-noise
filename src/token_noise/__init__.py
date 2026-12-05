"""Shapley-value audits of LLM-simulated choice experiments: edit games, word games, and the attribute share.

Companion code for "Token Noise and the Illusion of Preference: A Shapley Value Framework for Auditing LLM-Simulated
Choice Experiments" (arXiv:2404.01332).
"""

from token_noise.audit import Attribution, coalition_prompts, shapley_values
from token_noise.games import Edit, EditGame, Operation, Reference, Unit, WordGame, components, prompt_id
from token_noise.shapley import (
    attribute_share,
    attribute_to_other_ratio,
    bootstrap_interval,
    cosine_agreement,
    mass_ratio,
    spearman,
    wtp,
)

__all__ = [
    "Attribution",
    "Edit",
    "EditGame",
    "Operation",
    "Reference",
    "Unit",
    "WordGame",
    "attribute_share",
    "attribute_to_other_ratio",
    "bootstrap_interval",
    "coalition_prompts",
    "components",
    "cosine_agreement",
    "mass_ratio",
    "prompt_id",
    "shapley_values",
    "spearman",
    "wtp",
]
