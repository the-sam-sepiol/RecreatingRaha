"""Which rules apply to which column, and how an expanded row is assembled."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from dboost_project.dataset import Dataset
from dboost_project.expansion.builtin import BUILTIN_RULES
from dboost_project.expansion.spec import RuleSpec
from dboost_project.values import Cell, FeatureValue


def group_by_type(rules: Iterable[RuleSpec]) -> dict[type, tuple[RuleSpec, ...]]:
    """Index a rule set by the input type each rule accepts."""
    grouped: dict[type, list[RuleSpec]] = {}
    for spec in rules:
        grouped.setdefault(spec.input_type, []).append(spec)
    return {input_type: tuple(specs) for input_type, specs in grouped.items()}


@dataclass(frozen=True, slots=True)
class Expansion:
    """The rule plan for one table's column types."""

    rules_by_type: dict[type, tuple[RuleSpec, ...]]
    # feature names per column, taken from the column types rather than the rows
    feature_names: tuple[tuple[str, ...], ...]

    @classmethod
    def for_types(
        cls,
        column_types: tuple[type, ...],
        rules: Iterable[RuleSpec] = BUILTIN_RULES,
    ) -> Expansion:
        """Give each column the rules its type matches, and name the features."""
        grouped = group_by_type(rules)
        names = tuple(
            tuple(
                name
                for spec in grouped.get(column_type, ())
                for name in spec.feature_names
            )
            for column_type in column_types
        )
        return cls(rules_by_type=grouped, feature_names=names)

    def expand_cell(self, cell: Cell) -> tuple[FeatureValue, ...]:
        # the cell's own type picks the rules, so a type with no rules yields
        # nothing and its column keeps an empty slot in the expanded row
        return tuple(
            value
            for spec in self.rules_by_type.get(type(cell), ())
            for value in spec.apply(cell)
        )

    def expand_row(self, row: tuple[Cell, ...]) -> tuple[tuple[FeatureValue, ...], ...]:
        return tuple(self.expand_cell(cell) for cell in row)

    def rows(
        self, dataset: Dataset
    ) -> Iterator[tuple[tuple[FeatureValue, ...], ...]]:
        """Expand a table one row at a time, without holding the results."""
        for row in dataset.rows:
            yield self.expand_row(row)
