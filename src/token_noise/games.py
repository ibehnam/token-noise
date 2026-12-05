"""Prompt games: the edit game and the word game (Sections 3.2 to 3.4 of the paper).

A game has players and, for every coalition (a bitmask over the players), a prompt in which exactly the players of
the coalition are present. A prompt is a (system, user) pair of plain texts; the scorer applies the model's chat
template, so a game is the same for every model.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from token_noise.shapley import Bools

Messages = tuple[str | None, str]  # (system message or None, user message)
UnitKind = Literal["word", "atomic", "punctuation", "line_break"]


def prompt_id(*, messages: Messages) -> str:
    """SHA-256 of the canonical JSON of the (system, user) pair; a prompt shared by coalitions is scored once."""
    return hashlib.sha256(json.dumps(list(messages), ensure_ascii=False).encode("utf-8")).hexdigest()


def _check_mask(*, mask: int, size: int) -> None:
    if not 0 <= mask < 1 << size:
        raise ValueError(f"mask {mask} is not a coalition of {size} players")


# --------------------------------------------------------------------------------------------------------------------
# The edit game (Section 3.3; Appendix B.2)


@dataclass(frozen=True)
class Edit:
    """Replace text[start:end], which must read `source`, by `target`; the span is never empty (Appendix B.2)."""

    start: int
    end: int
    source: str
    target: str


def apply_edits(*, text: str, edits: Sequence[Edit]) -> str:
    """Substitute pairwise-disjoint edits at once, in order of position."""
    pieces: list[str] = []
    cursor = 0
    for edit in sorted(edits, key=lambda item: item.start):
        if edit.start < cursor or text[edit.start : edit.end] != edit.source:
            raise ValueError(f"edit {edit} overlaps another edit or does not match the text")
        pieces.append(text[cursor : edit.start] + edit.target)
        cursor = edit.end
    return "".join(pieces) + text[cursor:]


def shift_range(*, start: int, end: int, edits: Sequence[Edit]) -> tuple[int, int]:
    """Where a range disjoint from every edit lands after the edits are applied."""
    delta = 0
    for edit in edits:
        if edit.start < end and edit.end > start:
            raise ValueError(f"range [{start}, {end}) overlaps edit {edit}")
        if edit.end <= start:
            delta += len(edit.target) - len(edit.source)
    return start + delta, end + delta


def _check_edits(*, text: str, edits: Sequence[Edit]) -> None:
    """Every edit is a nonempty span of the text that reads its source, and no two overlap (adjacent is fine)."""
    ordered = sorted(edits, key=lambda edit: edit.start)
    for edit in ordered:
        if not 0 <= edit.start < edit.end <= len(text) or text[edit.start : edit.end] != edit.source:
            raise ValueError(f"edit {edit} is empty, outside the text, or does not match it")
    for left, right in itertools.pairwise(ordered):
        if left.end > right.start:
            raise ValueError(f"edits overlap: {left} and {right}")


@dataclass(frozen=True)
class Operation:
    """A player of the edit game: one or more edits that are applied together."""

    name: str
    edits: tuple[Edit, ...] = ()  # edits of the user message
    system_edits: tuple[Edit, ...] = ()  # edits of the system message


@dataclass(frozen=True)
class EditGame:
    """Players are operations on an intact prompt, and the prompt of a coalition applies exactly its operations'
    edits; the reference is the unedited prompt (Section 3.3)."""

    user: str
    operations: tuple[Operation, ...]
    system: str | None = None

    def __post_init__(self) -> None:
        if not self.operations:
            raise ValueError("an edit game needs at least one operation")
        if len(set(self.names)) != len(self.names):
            raise ValueError("operation names must be unique")
        for op in self.operations:
            if not op.edits and not op.system_edits:
                raise ValueError(f"operation {op.name!r} has no edits")
        _check_edits(text=self.user, edits=[e for op in self.operations for e in op.edits])
        system_edits = [e for op in self.operations for e in op.system_edits]
        if self.system is None and system_edits:
            raise ValueError("system edits need a system message")
        if self.system is not None:
            _check_edits(text=self.system, edits=system_edits)

    @property
    def size(self) -> int:
        return len(self.operations)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(op.name for op in self.operations)

    def render(self, *, mask: int) -> Messages:
        """The prompt of the coalition whose bits are set in mask."""
        _check_mask(mask=mask, size=self.size)
        chosen = [op for k, op in enumerate(self.operations) if mask >> k & 1]
        system = None
        if self.system is not None:
            system = apply_edits(text=self.system, edits=[e for op in chosen for e in op.system_edits])
        return system, apply_edits(text=self.user, edits=[e for op in chosen for e in op.edits])


# --------------------------------------------------------------------------------------------------------------------
# The word game (Section 3.4; Appendix E.2)


@dataclass(frozen=True)
class Unit:
    """A component of one message: the character range [start, end) and its text."""

    start: int
    end: int
    text: str
    kind: UnitKind


def _glue(char: str) -> bool:
    return char.isspace() and char != "\n"


def components(*, text: str, atomic: Sequence[tuple[int, int]] = ()) -> tuple[Unit, ...]:
    """Partition a message into components by the rule of Section 3.4.

    Each atomic range (an attribute value with its unit, such as "$200", or a phrase such as "as much as") is one
    component; punctuation directly after an atomic range is a component of its own; every other word is one
    component with any punctuation attached to it; each line break is one component. Other whitespace is glue between
    components and never a player.
    """
    starts = dict(sorted(atomic))
    for (start, end), (next_start, _) in itertools.pairwise([*starts.items(), (len(text), len(text))]):
        if not 0 <= start < end <= next_start or text[start].isspace() or text[end - 1].isspace():
            raise ValueError(f"atomic range [{start}, {end}) is empty, overlaps, or has whitespace at an edge")
    if len(starts) != len(atomic):
        raise ValueError("two atomic ranges start at the same position")
    units: list[Unit] = []
    cursor, after_atomic = 0, False
    while cursor < len(text):
        if cursor in starts:
            end = starts[cursor]
            units.append(Unit(start=cursor, end=end, text=text[cursor:end], kind="atomic"))
            cursor, after_atomic = end, True
        elif text[cursor] == "\n":
            units.append(Unit(start=cursor, end=cursor + 1, text="\n", kind="line_break"))
            cursor, after_atomic = cursor + 1, False
        elif _glue(text[cursor]):
            cursor, after_atomic = cursor + 1, False
        else:
            end = cursor
            while end < len(text) and not text[end].isspace() and end not in starts:
                end += 1
            word = text[cursor:end]
            if end in starts:
                raise ValueError(f"word {word!r} touches an atomic range without a space")
            if after_atomic and any(char.isalnum() for char in word):
                raise ValueError(f"only punctuation may follow an atomic range directly, not {word!r}")
            units.append(Unit(start=cursor, end=end, text=word, kind="punctuation" if after_atomic else "word"))
            cursor, after_atomic = end, False
    return tuple(units)


@dataclass(frozen=True)
class Reference:
    """What an absent component shows (Section 3.4): an underscore for a word or an atomic range, so that the gap is
    visible, and nothing for split punctuation or a line break."""

    word: str = "_"
    punctuation: str = ""
    line_break: str = ""

    def of(self, unit: Unit) -> str:
        return {"punctuation": self.punctuation, "line_break": self.line_break}.get(unit.kind, self.word)


def _substitute(*, text: str, units: Sequence[Unit], present: frozenset[int], references: Sequence[str]) -> str:
    """The text in which every absent unit is replaced by its own reference string; glue is unchanged."""
    pieces: list[str] = []
    cursor = 0
    for index, unit in enumerate(units):
        pieces.append(text[cursor : unit.start])
        pieces.append(unit.text if index in present else references[index])
        cursor = unit.end
    pieces.append(text[cursor:])
    return "".join(pieces)


@dataclass(frozen=True)
class WordGame:
    """Players are the components of the prompt, or groups of them (Section 3.4). The prompt of a coalition shows
    every component of its players and the reference string of every other component. Units are numbered with the
    system message's components first; `players` lists each player's units and `references` each unit's reference."""

    user: str
    user_units: tuple[Unit, ...]
    players: tuple[tuple[int, ...], ...]
    names: tuple[str, ...]
    references: tuple[str, ...]
    system: str | None = None
    system_units: tuple[Unit, ...] = ()

    def __post_init__(self) -> None:
        if self.system is None and self.system_units:
            raise ValueError("system units need a system message")
        for text, units in ((self.system or "", self.system_units), (self.user, self.user_units)):
            if any(text[unit.start : unit.end] != unit.text or unit.start >= unit.end for unit in units):
                raise ValueError("a unit is empty or does not match its message")
            if any(left.end > right.start for left, right in itertools.pairwise(units)):
                raise ValueError("the units of a message must be in order and must not overlap")
        members = sorted(u for player in self.players for u in player)
        if not members or members != list(range(len(self.units))) or not all(self.players):
            raise ValueError("the players must partition the units, each player holding at least one")
        if len(self.names) != len(self.players) or len(self.references) != len(self.units):
            raise ValueError("a game needs one name per player and one reference per unit")

    @classmethod
    def build(
        cls,
        *,
        user: str,
        atomic: Sequence[tuple[int, int]] = (),
        system: str | None = None,
        system_atomic: Sequence[tuple[int, int]] = (),
        reference: Reference = Reference(),
    ) -> WordGame:
        """The game with one player per component of each message."""
        system_units = () if system is None else components(text=system, atomic=system_atomic)
        user_units = components(text=user, atomic=atomic)
        units = (*system_units, *user_units)
        return cls(
            user=user,
            user_units=user_units,
            players=tuple((i,) for i in range(len(units))),
            names=tuple(unit.text for unit in units),
            references=tuple(reference.of(unit) for unit in units),
            system=system,
            system_units=system_units,
        )

    @property
    def units(self) -> tuple[Unit, ...]:
        return (*self.system_units, *self.user_units)

    @property
    def size(self) -> int:
        return len(self.players)

    def grouped(self, *, groups: Mapping[str, Sequence[int]]) -> WordGame:
        """The game in which each group of units is one player, present exactly when all its units are; an absent
        group shows each unit's own reference (Appendix E.2). Players follow the order of `groups`, then every unit in
        no group is a player of its own, in prompt order."""
        grouped = {u for members in groups.values() for u in members}
        rest = [(self.units[u].text, (u,)) for u in range(len(self.units)) if u not in grouped]
        players = [(name, tuple(members)) for name, members in groups.items()] + rest
        return WordGame(
            user=self.user,
            user_units=self.user_units,
            players=tuple(members for _, members in players),
            names=tuple(name for name, _ in players),
            references=self.references,
            system=self.system,
            system_units=self.system_units,
        )

    def covering(self, *, spans: Sequence[tuple[int, int]]) -> Bools:
        """Which players hold a user-message component inside one of the character ranges, such as the attribute
        values whose share Section 3.5 reports."""
        offset = len(self.system_units)
        inside = {
            offset + i
            for i, unit in enumerate(self.user_units)
            if any(start <= unit.start and unit.end <= end for start, end in spans)
        }
        return np.array([any(u in inside for u in members) for members in self.players], dtype=np.bool_)

    def render(self, *, mask: int) -> Messages:
        """The prompt of the coalition whose bits are set in mask."""
        _check_mask(mask=mask, size=self.size)
        present = {u for p, members in enumerate(self.players) if mask >> p & 1 for u in members}
        split = len(self.system_units)
        system = None
        if self.system is not None:
            system = _substitute(
                text=self.system,
                units=self.system_units,
                present=frozenset(u for u in present if u < split),
                references=self.references[:split],
            )
        user = _substitute(
            text=self.user,
            units=self.user_units,
            present=frozenset(u - split for u in present if u >= split),
            references=self.references[split:],
        )
        return system, user
