"""Online feature statistics and covariance accumulators."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from dboost_project.values import FeatureValue

MAX_CARDINALITY = 25


@dataclass(slots=True)
class FeatureStats:
    """Running sums, extrema, and capped distinct values for a feature."""

    count: int = 0
    min: float = math.inf
    max: float = -math.inf
    sum: int | float = 0
    sum2: int | float = 0
    _elems: set[FeatureValue] | None = field(default_factory=set)

    def update(self, value: int | float) -> None:
        self.count += 1
        self.sum += value
        self.sum2 += value * value

        if value < self.min:
            self.min = value
        if value > self.max:
            self.max = value

        if self._elems is not None:
            self._elems.add(value)
            if len(self._elems) > MAX_CARDINALITY:
                # drop the tracked set once the cardinality cap is exceeded
                self._elems = None

    @property
    def mean(self) -> float:
        if self.count == 0:
            raise ValueError("mean is undefined for empty stats")
        return self.sum / self.count

    @property
    def variance(self) -> float:
        if self.count == 0:
            raise ValueError("variance is undefined for empty stats")
        return (self.sum2 / self.count) - (self.sum / self.count) ** 2

    @property
    def sigma(self) -> float:
        return math.sqrt(self.variance)

    @property
    def elems(self) -> set[FeatureValue] | None:
        return self._elems

    @property
    def cardinality(self) -> int | float:
        if self._elems is None:
            return math.inf
        return len(self._elems)

    @property
    def avg(self) -> float:
        """Alias for mean, matching the reference Stats API."""
        return self.mean


@dataclass(slots=True)
class PairCovariance:
    """Running pairwise product sum for two numeric features."""

    count: int = 0
    sum_products: int | float = 0

    def update(self, x: int | float, y: int | float) -> None:
        self.count += 1
        self.sum_products += x * y

    def pearson(self, left: FeatureStats, right: FeatureStats) -> float | None:
        if left.count != self.count or right.count != self.count:
            raise ValueError("feature stats counts do not match pair count")
        if self.count == 0:
            return None

        denom = left.sigma * right.sigma
        if denom == 0.0:
            return None

        return (
            self.sum_products / self.count - left.mean * right.mean
        ) / denom
