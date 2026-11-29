"""Independent per-feature Gaussian outlier model.

The model consumes the running statistics produced by ``StatisticalAnalyzer``.
It intentionally does not use correlation hints.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, TypeAlias


class _FeatureStats(Protocol):
    @property
    def avg(self) -> float: ...

    @property
    def sigma(self) -> float: ...


GaussianStats: TypeAlias = tuple[tuple[_FeatureStats | None, ...], ...]
ModelRow: TypeAlias = tuple[tuple[object, ...], ...]
FeatureRef: TypeAlias = tuple[int, int]
Discrepancy: TypeAlias = tuple[FeatureRef, ...]


class Gaussian:
    """Flag numeric features farther than ``tolerance`` standard deviations."""

    ID = "gaussian"

    def __init__(self, tolerance: float) -> None:
        self.tolerance = tolerance
        self.model: GaussianStats | None = None

    def fit(self, Xs: Iterable[ModelRow], analyzer: object) -> None:
        """Reuse analyzer statistics rather than retaining the training rows."""
        del Xs
        stats = getattr(analyzer, "stats", None)
        if stats is None:
            raise ValueError("Gaussian modeling requires fitted analyzer statistics")
        self.model = stats

    @staticmethod
    def test_one(value: int | float, stats: _FeatureStats | None, tolerance: float) -> bool:
        """Return whether a value is within the inclusive Gaussian interval."""
        if stats is None:
            return True
        return abs(value - stats.avg) <= tolerance * stats.sigma

    def find_discrepancies(
        self, X: ModelRow, row_id: object = None
    ) -> list[Discrepancy]:
        """Return references to numeric features outside their fitted ranges."""
        del row_id
        if self.model is None:
            raise RuntimeError("fit the Gaussian model before classification")

        discrepancies: list[Discrepancy] = []
        for field_id, (values, field_stats) in enumerate(zip(X, self.model)):
            for feature_id, (value, stats) in enumerate(zip(values, field_stats)):
                # A missing feature is not a numeric observation to score.
                if value is None or stats is None:
                    continue
                if not self.test_one(value, stats, self.tolerance):
                    discrepancies.append(((field_id, feature_id),))
        return discrepancies
