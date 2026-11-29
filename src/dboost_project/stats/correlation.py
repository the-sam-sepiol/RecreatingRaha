"""Cross-column feature addressing and hint expansion."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import combinations, product

from dboost_project.values import FeatureValue

FeatureRef = tuple[int, int]
Hint = tuple[FeatureRef, ...]
ExpandedRow = tuple[tuple[FeatureValue, ...], ...]


def cross_column_refs(row: ExpandedRow, tuple_size: int) -> Iterator[Hint]:
    """Yield every tuple_size combination of features across distinct columns."""
    if tuple_size < 1:
        raise ValueError(f"tuple_size must be at least 1, got {tuple_size}")
    for columns in combinations(range(len(row)), tuple_size):
        feature_ranges = (range(len(row[column])) for column in columns)
        for features in product(*feature_ranges):
            yield tuple(zip(columns, features))


def numeric_pair_refs(
    row: ExpandedRow, mask: tuple[tuple[bool, ...], ...]
) -> Iterator[tuple[FeatureRef, FeatureRef]]:
    """Yield every cross-column pair whose entries are both masked True."""
    for col_a, col_b in combinations(range(len(row)), 2):
        for feat_a, feat_b in product(
            range(len(row[col_a])), range(len(row[col_b]))
        ):
            if mask[col_a][feat_a] and mask[col_b][feat_b]:
                yield (col_a, feat_a), (col_b, feat_b)


def expand_hints(
    row: ExpandedRow, hints: Iterable[Hint] | None
) -> ExpandedRow:
    """Prepend a column of correlated feature subtuples to an expanded row."""
    if hints is None:
        return row
    hint_values = tuple(
        tuple(row[column][feature] for column, feature in hint)
        for hint in hints
    )
    return (hint_values,) + row
