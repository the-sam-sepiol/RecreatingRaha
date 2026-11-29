"""Diagonal Gaussian-mixture outlier model for correlated feature groups.

This is a standard-library implementation of deterministic EM. It is written
from the model equations rather than wrapping the reference's obsolete
scikit-learn API.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

ModelRow: TypeAlias = tuple[tuple[object, ...], ...]
FeatureRef: TypeAlias = tuple[int, int]
Discrepancy: TypeAlias = tuple[FeatureRef, ...]
Vector: TypeAlias = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _DiagonalMixture:
    means: tuple[Vector, ...]
    variances: tuple[Vector, ...]
    weights: tuple[float, ...]


class GaussianMixture:
    """Fit one diagonal GMM per analyzer correlation hint.

    The fitted component is selected by posterior responsibility. Its score is
    the component weight multiplied by the reference-paper tail expression
    based on diagonal Mahalanobis distance.
    """

    ID = "mixture"

    def __init__(
        self,
        n_components: int,
        cutoff: float,
        *,
        max_iter: int = 100,
        tolerance: float = 1e-6,
        variance_floor: float = 1e-9,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        if tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        self.n_components = n_components
        self.cutoff = cutoff
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.variance_floor = variance_floor
        self.gmms: tuple[_DiagonalMixture, ...] | None = None

    def fit(self, Xs: Iterable[ModelRow], analyzer: object | None = None) -> None:
        """Fit an independent mixture to the values for each correlation hint."""
        del analyzer
        rows = list(Xs)
        if not rows:
            self.gmms = ()
            return
        if any(not row for row in rows):
            raise ValueError("mixture rows must contain the prepended hint field")

        n_hints = len(rows[0][0])
        if any(len(row[0]) != n_hints for row in rows):
            raise ValueError("the number of correlation hints must be consistent")

        samples: list[list[Vector]] = [[] for _ in range(n_hints)]
        for row in rows:
            for hint_id, raw_vector in enumerate(row[0]):
                vector = self._as_vector(raw_vector)
                if samples[hint_id] and len(vector) != len(samples[hint_id][0]):
                    raise ValueError("hint vectors must have a consistent dimension")
                samples[hint_id].append(vector)

        self.gmms = tuple(self._fit_one(group) for group in samples)

    def _as_vector(self, value: object) -> Vector:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise TypeError("each correlation hint must contain a numeric vector")
        vector = tuple(float(item) for item in value)
        if not vector or any(not math.isfinite(item) for item in vector):
            raise ValueError("hint vectors must be non-empty and finite")
        return vector

    def _fit_one(self, data: Sequence[Vector]) -> _DiagonalMixture:
        if not data:
            raise ValueError("cannot fit a mixture without samples")
        if self.n_components > len(data):
            raise ValueError("n_components cannot exceed the number of samples")

        dimension = len(data[0])
        if any(len(row) != dimension for row in data):
            raise ValueError("all samples in a hint group must have equal dimension")

        global_mean = tuple(
            sum(row[column] for row in data) / len(data)
            for column in range(dimension)
        )
        global_variance = tuple(
            max(
                self.variance_floor,
                sum((row[column] - global_mean[column]) ** 2 for row in data)
                / len(data),
            )
            for column in range(dimension)
        )

        ordered = sorted(data, key=lambda row: tuple(row))
        means = [
            ordered[
                min(
                    len(ordered) - 1,
                    int((component + 0.5) * len(ordered) / self.n_components),
                )
            ]
            for component in range(self.n_components)
        ]
        variances = [global_variance for _ in range(self.n_components)]
        weights = [1.0 / self.n_components for _ in range(self.n_components)]
        previous_log_likelihood: float | None = None

        for _ in range(self.max_iter):
            responsibilities: list[list[float]] = []
            log_likelihood = 0.0
            for sample in data:
                row_resp, row_log_likelihood = self._posterior(
                    sample, means, variances, weights
                )
                responsibilities.append(row_resp)
                log_likelihood += row_log_likelihood

            if previous_log_likelihood is not None and abs(
                log_likelihood - previous_log_likelihood
            ) <= self.tolerance * (1.0 + abs(previous_log_likelihood)):
                break
            previous_log_likelihood = log_likelihood

            masses = [
                sum(row[component] for row in responsibilities)
                for component in range(self.n_components)
            ]
            updated_weights = [
                max(mass / len(data), 1e-12) for mass in masses
            ]
            normalizer = sum(updated_weights)
            weights = [weight / normalizer for weight in updated_weights]

            for component, mass in enumerate(masses):
                if mass <= 1e-12:
                    continue
                means[component] = tuple(
                    sum(
                        responsibilities[row_id][component] * data[row_id][column]
                        for row_id in range(len(data))
                    )
                    / mass
                    for column in range(dimension)
                )
                variances[component] = tuple(
                    max(
                        self.variance_floor,
                        sum(
                            responsibilities[row_id][component]
                            * (data[row_id][column] - means[component][column]) ** 2
                            for row_id in range(len(data))
                        )
                        / mass,
                    )
                    for column in range(dimension)
                )

        return _DiagonalMixture(
            means=tuple(tuple(vector) for vector in means),
            variances=tuple(tuple(vector) for vector in variances),
            weights=tuple(weights),
        )

    @staticmethod
    def _log_density(
        sample: Vector, mean: Vector, variance: Vector, weight: float
    ) -> float:
        if weight <= 0.0:
            return -math.inf
        return math.log(weight) - 0.5 * sum(
            math.log(2.0 * math.pi * var) + (value - center) ** 2 / var
            for value, center, var in zip(sample, mean, variance)
        )

    @classmethod
    def _posterior(
        cls,
        sample: Vector,
        means: Sequence[Vector],
        variances: Sequence[Vector],
        weights: Sequence[float],
    ) -> tuple[list[float], float]:
        log_values = [
            cls._log_density(sample, mean, variance, weight)
            for mean, variance, weight in zip(means, variances, weights)
        ]
        peak = max(log_values)
        scaled = [math.exp(value - peak) for value in log_values]
        scale_sum = sum(scaled)
        return [value / scale_sum for value in scaled], peak + math.log(scale_sum)

    @staticmethod
    def mahalanobis(
        sample: Vector, mean: Vector, variance: Vector
    ) -> float:
        if not (len(sample) == len(mean) == len(variance)):
            raise ValueError("sample and Gaussian dimensions must agree")
        squared_distance = sum(
            (value - center) ** 2 / var
            for value, center, var in zip(sample, mean, variance)
        )
        return math.sqrt(squared_distance)

    def test_one(self, value: object, gmm_pos: int) -> tuple[int, float]:
        """Return the best component and its weighted tail score."""
        if self.gmms is None:
            raise RuntimeError("fit the mixture model before classification")
        gmm = self.gmms[gmm_pos]
        sample = self._as_vector(value)
        if len(sample) != len(gmm.means[0]):
            raise ValueError("sample dimension does not match the fitted mixture")
        posterior, _ = self._posterior(
            sample, gmm.means, gmm.variances, gmm.weights
        )
        component = max(range(len(posterior)), key=posterior.__getitem__)
        distance = self.mahalanobis(
            sample, gmm.means[component], gmm.variances[component]
        )
        tail_score = gmm.weights[component] * (
            1.0 - math.erf(distance / math.sqrt(2.0))
        )
        return component, tail_score

    def find_discrepancies(
        self, X: ModelRow, row_id: object = None
    ) -> list[Discrepancy]:
        """Return IDs of correlation hints with scores below ``cutoff``."""
        del row_id
        if self.gmms is None:
            raise RuntimeError("fit the mixture model before classification")
        if not X:
            return []

        discrepancies: list[Discrepancy] = []
        for hint_id, (value, _) in enumerate(zip(X[0], self.gmms)):
            _, score = self.test_one(value, hint_id)
            if score < self.cutoff:
                discrepancies.append(((0, hint_id),))
        return discrepancies
