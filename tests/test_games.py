"""The games render the paper's coalition prompts: 49 components of the flight prompt, edits that commute."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from token_noise.games import (
    Edit,
    EditGame,
    Operation,
    Reference,
    WordGame,
    apply_edits,
    components,
    prompt_id,
    shift_range,
)

FLIGHT = (
    "Which of the following flights from Chicago to Atlanta do you prefer?\n"
    "Flight A: costs $200, with a total travel time of 5 hours.\n"
    "Flight B: costs $350, with a total travel time of 2 hours.\n"
    "Answer with a single letter, A or B."
)
VALUES = ("$200", "5 hours", "$350", "2 hours")


def span(text: str, *, start: int = 0) -> tuple[int, int]:
    begin = FLIGHT.index(text, start)
    return begin, begin + len(text)


def edit(source: str, target: str, *, start: int = 0) -> Edit:
    begin, end = span(source, start=start)
    return Edit(start=begin, end=end, source=source, target=target)


def flight_word_game() -> WordGame:
    return WordGame.build(user=FLIGHT, atomic=[span(value) for value in VALUES])


def test_the_flight_prompt_has_49_components_and_4_attribute_players() -> None:
    game = flight_word_game()
    assert game.size == 49  # Section 3.4
    attribute = game.covering(spans=[span(value) for value in VALUES])
    assert [game.names[i] for i in np.flatnonzero(attribute)] == list(VALUES)
    assert [unit.kind for unit in game.units[13:18]] == ["word", "word", "word", "atomic", "punctuation"]
    assert game.render(mask=(1 << game.size) - 1) == (None, FLIGHT)


def test_absent_components_show_their_references() -> None:
    game = WordGame.build(user="Flight A: costs $200, total.\nAnswer A.", atomic=[(16, 20)])
    assert game.names == ("Flight", "A:", "costs", "$200", ",", "total.", "\n", "Answer", "A.")
    # an absent line break is removed, so the words on either side of it meet
    assert game.render(mask=0) == (None, "_ _ _ _ __ _")
    assert game.render(mask=0b1000) == (None, "_ _ _ $200 __ _")
    assert game.render(mask=0b1_0111_1111) == (None, "Flight A: costs $200, total.\n_ A.")
    # the empty reference of Appendix E.1: glue stays, so an absent word leaves two adjacent spaces
    empty = WordGame.build(user="x a y", reference=Reference(word=""))
    assert empty.render(mask=0b101) == (None, "x  y")


def test_components_reject_ranges_that_break_the_rule() -> None:
    for atomic in ([(0, 3), (2, 5)], [(5, 5)], [(5, 8)], [(16, 19)], [(17, 20)], [(15, 20)]):
        with pytest.raises(ValueError):
            components(text="Flight A: costs $200x, total.", atomic=atomic)


def test_grouped_players_are_present_together() -> None:
    game = WordGame.build(user="Flight A: costs $200.\nAnswer A.", atomic=[(16, 20)])
    line = game.grouped(groups={"option": [0, 1, 2], "value": [3, 4]})
    assert line.names == ("option", "value", "\n", "Answer", "A.")
    assert line.render(mask=0b00001) == (None, "Flight A: costs __ _")
    assert line.render(mask=0b00010) == (None, "_ _ _ $200._ _")
    with pytest.raises(ValueError, match="partition"):
        game.grouped(groups={"one": [0, 1], "two": [1, 2]})


def test_a_system_message_enters_as_clause_players() -> None:
    game = WordGame.build(system="I am a student. I fly often.", user="Pick A or B.")
    persona = game.grouped(groups={"clause_1": [0, 1, 2, 3], "clause_2": [4, 5, 6]})
    assert persona.size == 2 + 4
    assert persona.render(mask=0b000010) == ("_ _ _ _ I fly often.", "_ _ _ _")
    assert persona.render(mask=0b111101) == ("I am a student. _ _ _", "Pick A or B.")


FLIGHT_OPERATIONS = (
    Operation("these", (edit("the following", "these"),)),
    Operation("option", (edit("Flight", "Option", start=60), edit("Flight", "Option", start=120))),
    Operation("priced", (edit("costs", "is priced at"), edit("costs", "is priced at", start=120))),
    Operation("reply", (edit("Answer with a single letter", "Reply with one letter"),)),
    Operation("space", (edit("?", "? "),)),
    Operation("blank line", (edit("\n", "\n\n"),)),
    Operation("semicolon", (edit(",", ";"), edit(",", ";", start=120))),
    Operation("price", (edit("$200", "$350"),)),
)


def test_disjoint_edits_commute_in_every_order() -> None:
    # Appendix B.2: sequential application with shifted coordinates equals simultaneous application, adjacent
    # edits included ("?" and the line break after it, "$200" and the comma after it).
    game = EditGame(user=FLIGHT, operations=FLIGHT_OPERATIONS)
    rng = random.Random(3)
    for mask in range(1 << game.size):
        chosen = [op for k, op in enumerate(game.operations) if mask >> k & 1]
        simultaneous = game.render(mask=mask)[1]
        for order in itertools.islice(itertools.permutations(chosen), rng.randint(1, 6)):
            text, applied = game.user, list[Edit]()
            for op in order:
                moved = []
                for e in op.edits:
                    start, end = shift_range(start=e.start, end=e.end, edits=applied)
                    moved.append(Edit(start=start, end=end, source=e.source, target=e.target))
                text = apply_edits(text=text, edits=moved)
                applied.extend(op.edits)
            assert text == simultaneous
    assert game.render(mask=0) == (None, FLIGHT)
    assert "Option B: is priced at $350; with" in game.render(mask=0b1000110)[1]


def test_edit_games_refuse_conflicting_or_empty_edits() -> None:
    these = FLIGHT_OPERATIONS[0]
    for operations in (
        (these, Operation("overlap", (edit("following flights", "options"),))),
        (these, Operation("mismatch", (Edit(start=0, end=5, source="Where", target="What"),))),
        (these, Operation("empty span", (Edit(start=3, end=3, source="", target="x"),))),
        (these, Operation("no edits")),
        (these, Operation("these", (edit("Atlanta", "Boston"),))),
        (these, Operation("system", system_edits=(Edit(start=0, end=1, source="I", target="We"),))),
        (),
    ):
        with pytest.raises(ValueError):
            EditGame(user=FLIGHT, operations=operations)
    with pytest.raises(ValueError, match="coalition"):
        EditGame(user=FLIGHT, operations=(these,)).render(mask=2)


def test_equal_prompts_share_an_id() -> None:
    assert prompt_id(messages=(None, "x")) == prompt_id(messages=(None, "x"))
    assert prompt_id(messages=(None, "x")) != prompt_id(messages=("", "x"))
