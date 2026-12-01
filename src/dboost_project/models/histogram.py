"""Discrete histogram models and peak-selection heuristics.

Rows passed to these models have the reference pipeline's expanded shape:
field 0 contains correlated hint tuples and later fields contain per-column
features. The standard model checks ordinary fields first and consults hints
only when no ordinary feature is anomalous.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from typing import TypeAlias

HashableValue: TypeAlias = Hashable
FeatureRef: TypeAlias = tuple[int, int]
Discrepancy: TypeAlias = tuple[FeatureRef, ...]
ModelRow: TypeAlias = tuple[tuple[object, ...], ...]
HistogramCounter: TypeAlias = Counter[HashableValue] | None


class Histogram:
    """Reference-compatible distribution-independent histogram model."""

    ID = "histogram"
    MAX_HIST_SIZE = 16

    def __init__(self, peak_threshold: float, outlier_threshold: float) -> None:
        self.peak_threshold = peak_threshold
        self.outlier_threshold = outlier_threshold
        self.all_counters: tuple[tuple[HistogramCounter, ...], ...] | None = None
        self.counters: tuple[tuple[HistogramCounter, ...], ...] | None = None
        self.sizes: tuple[tuple[int, ...], ...] | None = None
        self._counter_buffer: list[list[HistogramCounter]] | None = None
        self._size_buffer: list[list[int]] | None = None

    @staticmethod
    def add(counter: HistogramCounter, value: HashableValue) -> HistogramCounter:
        """Increment a bin and permanently discard histograms over the cap."""
        if counter is not None:
            counter[value] += 1
            if len(counter) > Histogram.MAX_HIST_SIZE:
                return None
        return counter

    @staticmethod
    def NbPeaks(distribution: Counter[HashableValue]) -> int:
        """Number of bins considered top bins by the reference heuristic."""
        return max(1, min(3, len(distribution) // 2))

    @staticmethod
    def IsPeaked(
        distribution: Counter[HashableValue] | None, peak_threshold: float
    ) -> bool:
        """Return whether the largest bins strictly exceed the peak share."""
        if distribution is None or len(distribution) > Histogram.MAX_HIST_SIZE:
            return False
        nb_peaks = Histogram.NbPeaks(distribution)
        total_weight = sum(distribution.values())
        peaks_weight = sum(
            sorted(distribution.values(), reverse=True)[:nb_peaks]
        )
        return peaks_weight > peak_threshold * total_weight

    def is_peaked(self, distribution: Counter[HashableValue] | None) -> bool:
        return Histogram.IsPeaked(distribution, self.peak_threshold)

    def fit(self, Xs: Iterable[ModelRow], analyzer: object | None = None) -> None:
        """Accumulate per-feature histograms, then retain only peaked ones."""
        del analyzer
        self.all_counters = None
        self.counters = None
        self.sizes = None
        self._counter_buffer = None
        self._size_buffer = None

        for row in Xs:
            self.fit_one(row)
        self.finish_fit()

    def fit_one(self, X: ModelRow) -> None:
        if self._counter_buffer is None:
            self._counter_buffer = [
                [Counter() for _ in features] for features in X
            ]
            self._size_buffer = [
                [0 for _ in features] for features in X
            ]

        assert self._size_buffer is not None
        for features, counters, sizes in zip(
            X, self._counter_buffer, self._size_buffer
        ):
            for feature_id, value in enumerate(features):
                counter = self.add(counters[feature_id], value)
                counters[feature_id] = counter
                if value is not None:
                    sizes[feature_id] += 1

    def finish_fit(self) -> None:
        if self._counter_buffer is None or self._size_buffer is None:
            self.all_counters = ()
            self.counters = ()
            self.sizes = ()
            return

        self.all_counters = tuple(
            tuple(field_counters) for field_counters in self._counter_buffer
        )
        self.sizes = tuple(tuple(field_sizes) for field_sizes in self._size_buffer)
        self.counters = tuple(
            tuple(
                counter if self.is_peaked(counter) else None
                for counter in field_counters
            )
            for field_counters in self.all_counters
        )
        self._counter_buffer = None
        self._size_buffer = None

    def find_discrepancies_in_features(
        self,
        field_id: int,
        features: Sequence[object],
        counters: Sequence[HistogramCounter],
        sizes: Sequence[int],
        discrepancies: list[Discrepancy],
    ) -> None:
        for feature_id, (value, counter, size) in enumerate(
            zip(features, counters, sizes)
        ):
            if counter is None:
                continue
            if counter.get(value, 0) < self.outlier_threshold * size:
                discrepancies.append(((field_id, feature_id),))

    def find_discrepancies(
        self, X: ModelRow, row_id: object = None
    ) -> list[Discrepancy]:
        """Return anomalous feature references for one expanded row."""
        del row_id
        discrepancies: list[Discrepancy] = []
        if not self.counters or self.sizes is None or not X:
            return discrepancies

        for field_id, (features, counters, sizes) in enumerate(
            zip(X, self.counters, self.sizes)
        ):
            if field_id > 0:
                self.find_discrepancies_in_features(
                    field_id, features, counters, sizes, discrepancies
                )

        # Correlated features are a fallback, not an additional alarm source.
        if not discrepancies and X:
            self.find_discrepancies_in_features(
                0, X[0], self.counters[0], self.sizes[0], discrepancies
            )
        return discrepancies
