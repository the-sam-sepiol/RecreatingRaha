"""Structured detection findings and concise text/JSON renderers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TypeAlias

CellValue: TypeAlias = int | float | str
FeatureRef: TypeAlias = tuple[int, int]
ModelRef: TypeAlias = tuple[int, int]


@dataclass(frozen=True, slots=True)
class CellBlame:
    """One original cell implicated by an expanded-feature discrepancy."""

    column_id: int
    value: CellValue
    feature_names: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "column": self.column_id,
            "value": self.value,
            "features": list(self.feature_names),
        }


@dataclass(frozen=True, slots=True)
class HistogramEvidence:
    """A stable, printable snapshot of a fitted histogram."""

    bins: tuple[tuple[str, int], ...]
    denominator: int

    def to_dict(self) -> dict[str, object]:
        return {
            "denominator": self.denominator,
            "bins": [
                {"value": value, "count": count} for value, count in self.bins
            ],
        }


@dataclass(frozen=True, slots=True)
class FeatureFinding:
    """A model-level discrepancy resolved to input columns and feature names."""

    model_reference: ModelRef
    source_features: tuple[FeatureRef, ...]
    feature_names: tuple[str, ...]
    cells: tuple[CellBlame, ...]
    histogram: HistogramEvidence | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "model_reference": list(self.model_reference),
            "source_features": [list(ref) for ref in self.source_features],
            "feature_names": list(self.feature_names),
            "cells": [cell.to_dict() for cell in self.cells],
            "histogram": (
                None if self.histogram is None else self.histogram.to_dict()
            ),
        }


@dataclass(frozen=True, slots=True)
class RowFinding:
    """All model findings for one zero-based input row."""

    row_id: int
    values: tuple[CellValue, ...]
    findings: tuple[FeatureFinding, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "row_id": self.row_id,
            "values": list(self.values),
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True, slots=True)
class DetectionReport:
    """Detections, cell-level blame, and optional model evidence."""

    model: str
    dataset_shape: tuple[int, int]
    detections: tuple[RowFinding, ...]
    source: str | None = None

    @property
    def flagged_cells(self) -> tuple[tuple[int, int], ...]:
        seen: set[tuple[int, int]] = set()
        ordered: list[tuple[int, int]] = []
        for detection in self.detections:
            for finding in detection.findings:
                for cell in finding.cells:
                    ref = (detection.row_id, cell.column_id)
                    if ref not in seen:
                        seen.add(ref)
                        ordered.append(ref)
        return tuple(ordered)

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "source": self.source,
            "dataset_shape": list(self.dataset_shape),
            "row_index_base": 0,
            "summary": {
                "detected_rows": len(self.detections),
                "implicated_cells": len(self.flagged_cells),
            },
            "flagged_cells": [list(ref) for ref in self.flagged_cells],
            "detections": [item.to_dict() for item in self.detections],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_text(self) -> str:
        """Render a compact report that includes retained histogram bins."""
        lines = [
            f"model: {self.model}",
            f"dataset: {self.dataset_shape[0]} rows × {self.dataset_shape[1]} columns",
            (
                f"detections: {len(self.detections)} rows, "
                f"{len(self.flagged_cells)} implicated cells"
            ),
        ]
        if self.source is not None:
            lines.append(f"source: {self.source}")
        if not self.detections:
            lines.append("no outliers detected")
            return "\n".join(lines)

        for detection in self.detections:
            lines.append(f"row {detection.row_id} (zero-based):")
            for finding in detection.findings:
                lines.append(
                    "  features: " + ", ".join(finding.feature_names)
                )
                for cell in finding.cells:
                    lines.append(
                        f"    column {cell.column_id}, value {cell.value!r}: "
                        + ", ".join(cell.feature_names)
                    )
                if finding.histogram is not None:
                    bins = ", ".join(
                        f"{value}={count}"
                        for value, count in finding.histogram.bins
                    )
                    lines.append(
                        "    histogram: "
                        f"{finding.histogram.denominator} non-null values; {bins}"
                    )
        return "\n".join(lines)
