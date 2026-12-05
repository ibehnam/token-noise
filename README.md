# token-noise

Companion code for the paper **Token Noise and the Illusion of Preference: A Shapley Value Framework for Auditing
LLM-Simulated Choice Experiments** by Behnam Mohammadi ([arXiv:2404.01332](https://arxiv.org/abs/2404.01332)).

When a language model answers a choice question ("Flight A or Flight B?"), its answer can depend on how the question
is worded, not only on the attribute values of the options. This package measures that dependence with Shapley
values. It implements the two games of the paper:

- The **edit game** (Section 3.3). The players are edits to an intact prompt, such as a rewording, a formatting
  change, or a price change, and the Shapley value of each edit is its share of their combined effect on the answer.
  Every coalition of edits is scored, so the values are exact.
- The **word game** (Section 3.4). The players are the words and line breaks of one prompt, and an absent word shows
  a placeholder. The **attribute share** (Section 3.5) says how much of the answer comes from the attribute values.
  The values are estimated from random orders of the players.

The package does not call a language model. You supply a **scorer**, a function that returns the model's
log-probabilities of the answers "A" and "B" for a list of prompts. The package builds the prompts, sends each
distinct prompt to your scorer once, and computes the Shapley values and their summaries.

## Installation

```
pip install git+https://github.com/ibehnam/token-noise
```

It needs Python 3.10 or later, NumPy, and SciPy.

## A word game

The example question of the paper has 49 components: every word with its punctuation, every line break, and each
attribute value with its unit, such as "$200" and "5 hours". The scorer below stands in for a model.

```python
import math

from token_noise import WordGame, attribute_share, bootstrap_interval, shapley_values

prompt = (
    "Which of the following flights from Chicago to Atlanta do you prefer?\n"
    "Flight A: costs $200, with a total travel time of 5 hours.\n"
    "Flight B: costs $350, with a total travel time of 2 hours.\n"
    "Answer with a single letter, A or B."
)
values = [(prompt.index(v), prompt.index(v) + len(v)) for v in ("$200", "5 hours", "$350", "2 hours")]
game = WordGame.build(user=prompt, atomic=values)
print(game.size)  # 49


def score(prompts):
    """Return log p("A") and log p("B") at the answer position of each (system, user) prompt."""
    rows = []
    for system, user in prompts:
        f = 2.0 * ("$200" in user) * ("costs" in user) - 1.0 * ("5 hours" in user) + 0.5 * ("prefer?" in user)
        rows.append((-math.log1p(math.exp(-f)), -math.log1p(math.exp(f))))
    return rows


result = shapley_values(game, score, orders=1000, seed=0)  # 1,000 sampled orders, as in the paper
attribute = game.covering(spans=values)  # the players that hold the four attribute values


def share(phi):
    return attribute_share(phi=phi, attribute=attribute)


low, high = bootstrap_interval(marginals=result.marginals, statistic=share, seed_value=0)
print(f"attribute share {share(result.phi):.2f}, 95% interval [{low:.2f}, {high:.2f}]")
print(f"{result.prompts} distinct prompts scored")
for name, phi, se in zip(result.names, result.phi, result.se):
    if abs(phi) > 0.05:
        print(f"{name!r:10} {phi:6.2f} ({se:.2f})")
```

`result` also holds each player's **alone** effect (its change of the reference's score when it alone is added)
and **left-out** effect (the score that the complete prompt loses without it), which Section 3.2 reports beside the
Shapley value, and the scores of the reference and the complete prompt. `game.grouped(...)` merges components into
larger players, such as spans of words or one player for everything but the attribute values (Section 4.6 and
Appendix E.2). `WordGame.build(system=...)` adds the words of a persona's system message, and `grouped` makes each
of its clauses one player, as Section 3.5 does.

## An edit game

Each operation is one player and may hold several edits; a price change is one more player, measured in the same
unit as the wording edits.

```python
from token_noise import Edit, EditGame, Operation


def edit(source, target, start=0):
    begin = prompt.index(source, start)
    return Edit(start=begin, end=begin + len(source), source=source, target=target)


game = EditGame(
    user=prompt,
    operations=(
        Operation("these", (edit("the following", "these"),)),
        Operation("reply", (edit("Answer with a single letter", "Reply with one letter"),)),
        Operation("semicolons", (edit(",", ";", prompt.index("$200")), edit(",", ";", prompt.index("$350")))),
        Operation("price", (edit("$200", "$350"),)),
    ),
)
result = shapley_values(game, score)  # exact: all 2^4 = 16 coalitions
for name, phi in zip(result.names, result.phi):
    print(f"{name:10} {phi:6.2f}")
```

## Your scorer

The scorer receives a list of prompts, each a `(system, user)` pair of strings, with `system` set to `None` when the
prompt has no system message. It returns one row per prompt: the log-probabilities of the two answer labels at the
answer position, `log p("A")` and `log p("B")`, read before any temperature or sampling step. The package uses their
difference, the log-odds of Section 3.1, so the two probabilities need not sum to one. Apply the model's chat
template inside the scorer; a game is the same for every model. Appendix C of the paper describes the checks that
these readings deserve, such as whether the first token the model generates is the answer.

`coalition_prompts(game, orders=..., seed=...)` lists the distinct prompts that `shapley_values` scores with the same
arguments. Their number is the cost of the audit (Section 5.2), and you can score them elsewhere and have the scorer
return the stored readings.

## What the package computes

| Function | Where the paper defines it |
|---|---|
| `WordGame`, `components`, `Reference` | Section 3.4; Appendix E.1 (other references); Section 4.6 and Appendix E.2 (grouped players) |
| `EditGame`, `Operation`, `Edit` | Section 3.3; Appendix B.2 (compatible edits) |
| `shapley_values`: exact values, or estimates with standard errors; alone and left-out effects | Sections 3.2 and 3.6; Appendix C.3 |
| `attribute_share`, `attribute_to_other_ratio` | Section 3.5; Appendix B.4 |
| `bootstrap_interval` | Section 3.6 |
| `wtp` | Appendix D.6 |
| `cosine_agreement`, `spearman` | Appendices D.4 and E.3 |

Random orders come from `numpy.random.default_rng(seed)`, so the same seed and number of orders give the same
orders, and a larger number of orders extends the same sequence (Appendix F).

## Tests

```
uv run pytest
```

## Citation

If you use this code, please cite the paper. [`CITATION.cff`](CITATION.cff) holds the reference, and GitHub's
"Cite this repository" button formats it.

## License

MIT; see [`LICENSE`](LICENSE).
