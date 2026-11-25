"""Cells, feature values, and conversion of raw text to a typed cell."""

from __future__ import annotations

from typing import TypeAlias

# a cell is what a file holds: one field, converted to a number where possible
Cell: TypeAlias = int | float | str

# a feature value is what a rule returns: a cell, plus booleans and None
FeatureValue: TypeAlias = bool | int | float | str | None


def autoconv(field: str, floats_only: bool = False) -> Cell:
    """Try int, then float, then keep the raw string."""
    # int first, so "5" stays an int rather than becoming 5.0
    converters = (float,) if floats_only else (int, float)
    for convert in converters:
        try:
            return convert(field)
        except ValueError:
            pass  # wrong type, so try the next converter
    return field