"""CSV reading and writing.

Files carry no header row. Column types are fixed by the first row, and rows
that fail to convert or have the wrong width are discarded rather than raised.
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Callable
from pathlib import Path

from dboost_project.dataset import Dataset
from dboost_project.values import Cell, autoconv


def _to_stderr(message: str) -> None:
    sys.stderr.write(message + "\n")


def read_csv(
    path: str | Path,
    delimiter: str = ",",
    floats_only: bool = False,
    encoding: str = "utf-8",
    warn: Callable[[str], None] | None = None,
) -> Dataset:
    """Read a headerless CSV, fixing column types from the first row."""
    warn = warn or _to_stderr  # where discarded rows get reported
    rows: list[tuple[Cell, ...]] = []
    column_types: tuple[type, ...] | None = None
    row_length: int | None = None

    with Path(path).open(encoding=encoding, newline="") as handle:
        for row in csv.reader(handle, delimiter=delimiter):
            # the first row sets the expected width for every later row
            if row_length is None:
                row_length = len(row)
            elif len(row) != row_length:
                warn(f"discarding {row} (invalid length)")
                continue

            # the first row also decides each column's type, permanently
            if column_types is None:
                converted = tuple(autoconv(field, floats_only) for field in row)
                column_types = tuple(type(value) for value in converted)
            else:
                try:
                    converted = tuple(
                        convert(field) for convert, field in zip(column_types, row)
                    )
                except ValueError:
                    # one unconvertible field drops the whole row, not the field
                    warn(f"discarding {row} (invalid types)")
                    continue

            rows.append(converted)

    if column_types is None:
        raise ValueError(f"{path}: no rows")
    return Dataset.from_rows(rows, column_types)


def _format(cell: Cell) -> str:
    if isinstance(cell, bool):
        raise ValueError(f"a cell cannot be a boolean: {cell!r}")
    if isinstance(cell, float):
        return repr(cell)
    return str(cell)


def write_csv(dataset: Dataset, path: str | Path, delimiter: str = ",") -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=delimiter, lineterminator="\n")
        for row in dataset.rows:
            writer.writerow([_format(cell) for cell in row])