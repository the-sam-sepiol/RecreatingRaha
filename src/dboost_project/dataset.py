"""A table: positional rows of cells, and the type of each column."""

from __future__ import annotations

from dataclasses import dataclass

from dboost_project.values import Cell


@dataclass(frozen=True, slots=True)
class Dataset:
    rows: tuple[tuple[Cell, ...], ...]
    # one Python type per column, like (int, str), with zero-width tables allowed.
    column_types: tuple[type, ...]

    def __post_init__(self) -> None:
        # checked once here, so every reader below can assume the width holds
        if not isinstance(self.rows, tuple):
            raise ValueError(f"rows must be a tuple, got {type(self.rows).__name__}")
        if not isinstance(self.column_types, tuple):
            raise ValueError("column_types must be a tuple")
        for index, row in enumerate(self.rows):
            if not isinstance(row, tuple):
                raise ValueError(f"row {index} must be a tuple")
            if len(row) != len(self.column_types):
                raise ValueError(
                    f"row {index} has {len(row)} cells, expected {len(self.column_types)}"
                )

    @classmethod
    def from_rows(cls, rows: list[tuple[Cell, ...]], column_types: tuple[type, ...]) -> Dataset:
        return cls(rows=tuple(rows), column_types=column_types)

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_columns(self) -> int:
        return len(self.column_types)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_rows, self.n_columns)

    def row(self, index: int) -> tuple[Cell, ...]:
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError(f"a row index must be an int: {index!r}")
        # bounds are checked by hand: Python would silently wrap a negative index
        if not 0 <= index < self.n_rows:
            raise ValueError(f"row index out of range: {index}")
        return self.rows[index]

    def cell(self, row: int, column: int) -> Cell:
        index = self._column_index(column)
        return self.row(row)[index]

    def column_values(self, column: int) -> tuple[Cell, ...]:
        index = self._column_index(column)
        return tuple(row[index] for row in self.rows)

    def column_type(self, column: int) -> type:
        return self.column_types[self._column_index(column)]

    def _column_index(self, column: int) -> int:
        if not isinstance(column, int) or isinstance(column, bool):
            raise ValueError(f"a column index must be an int: {column!r}")
        if not 0 <= column < self.n_columns:
            raise ValueError(f"column index out of range: {column}")
        return column


def cell_errors(dirty: Dataset, clean: Dataset) -> set[tuple[int, int]]:
    """Positions where a dirty table disagrees with its clean copy."""
    if dirty.shape != clean.shape:
        raise ValueError(f"shape mismatch: {dirty.shape} vs {clean.shape}")
    # a cell is wrong exactly where the two tables differ at that position
    errors = set()
    for row_index, (dirty_row, clean_row) in enumerate(zip(dirty.rows, clean.rows)):
        for column_index, (dirty_cell, clean_cell) in enumerate(zip(dirty_row, clean_row)):
            if dirty_cell != clean_cell:
                errors.add((row_index, column_index))
    return errors