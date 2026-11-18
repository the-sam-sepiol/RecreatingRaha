"""load the dirty table and compare it with the clean copy when available.

cell positions start at zero. both files need to have the same rows in the
same order.
"""

import csv
import html
import re

import pandas as pd


def normalize_value(value):
    """handle html escapes and whitespace the same way the reference code does."""
    value = html.unescape(value)
    value = re.sub(r"[ \t\n]+", " ", value)
    return value.strip(" \t\n")


def _read_table(path):
    """read every cell as text, keeping blanks and leading zeros intact."""
    # read the raw strings first so pandas doesn't fill in missing cells
    # or rename duplicate headers before we check them.
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        try:
            headers = next(reader, None)
            if not headers or any(not name.strip() for name in headers):
                raise ValueError(f"{path}: a nonempty header is required for every column")
            if len(set(headers)) != len(headers):
                raise ValueError(f"{path}: column headers must be unique")

            rows = []
            for row_number, row in enumerate(reader, start=2):
                if len(row) != len(headers):
                    raise ValueError(
                        f"{path}: CSV record {row_number} has {len(row)} cells; "
                        f"expected {len(headers)}"
                    )
                rows.append([normalize_value(value) for value in row])
        except csv.Error as error:
            raise ValueError(f"{path}: invalid CSV format: {error}") from error

    if not rows:
        raise ValueError(f"{path}: at least one data row is required")
    return pd.DataFrame(rows, columns=headers)


def load_dataset(name, dirty_path, clean_path=None, clean_column_aliases=None):
    """load the table and return the dataset plus its known error positions."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("The dataset name must be a nonempty string")
    if clean_path is None and clean_column_aliases:
        raise ValueError("Header aliases require a clean file")

    dirty = _read_table(dirty_path)
    dataset = {
        "name": name,
        "dirty": dirty,
        "n_rows": dirty.shape[0],
        "n_columns": dirty.shape[1],
    }
    if clean_path is None:
        return dataset, None

    clean = _read_table(clean_path)
    if clean_column_aliases:
        unknown_headers = set(clean_column_aliases) - set(clean.columns)
        if unknown_headers:
            raise ValueError(f"Unknown clean headers in aliases: {sorted(unknown_headers)}")
        clean = clean.rename(columns=clean_column_aliases)

    if dirty.shape != clean.shape:
        raise ValueError("Dirty and clean tables must have the same shape")
    if list(dirty.columns) != list(clean.columns):
        raise ValueError("Dirty and clean headers must match in the same order")

    actual_errors = set()
    for row in range(dataset["n_rows"]):
        for column in range(dataset["n_columns"]):
            if dirty.iat[row, column] != clean.iat[row, column]:
                actual_errors.add((row, column))

    return dataset, actual_errors
