"""Single-pass statistical and discrete correlation analyzers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from numbers import Number
from typing import cast

from dboost_project.stats.accumulator import FeatureStats, PairCovariance
from dboost_project.stats.correlation import (
    ExpandedRow,
    FeatureRef,
    Hint,
    cross_column_refs,
    numeric_pair_refs,
)
from dboost_project.values import FeatureValue


class StatisticalAnalyzer:
    """Collect per-feature stats and cross-column Pearson hints in one pass."""

    def __init__(self, corr_threshold: float) -> None:
        self.corr_threshold = float(corr_threshold)
        self.mask: tuple[tuple[bool, ...], ...] | None = None
        self.stats: tuple[tuple[FeatureStats | None, ...], ...] = ()
        self.pearsons: dict[tuple[FeatureRef, FeatureRef], float | None] = {}
        self.hints: tuple[Hint, ...] = ()

    def fit(self, expanded_rows: Iterable[ExpandedRow]) -> StatisticalAnalyzer:
        stats: tuple[tuple[FeatureStats | None, ...], ...] | None = None
        pairs: dict[tuple[FeatureRef, FeatureRef], PairCovariance] = {}
        mask: tuple[tuple[bool, ...], ...] | None = None

        for row in expanded_rows:
            if mask is None:
                mask = tuple(
                    tuple(isinstance(value, Number) for value in column)
                    for column in row
                )
                stats = tuple(
                    tuple(FeatureStats() if is_num else None for is_num in col_mask)
                    for col_mask in mask
                )
                pairs = {
                    pair: PairCovariance()
                    for pair in numeric_pair_refs(row, mask)
                }

            for col_stats, col_values, col_mask in zip(stats, row, mask):
                for slot, value, is_num in zip(col_stats, col_values, col_mask):
                    if is_num and slot is not None:
                        slot.update(cast(int | float, value))

            for (ref_a, ref_b), cov in pairs.items():
                cov.update(
                    cast(int | float, row[ref_a[0]][ref_a[1]]),
                    cast(int | float, row[ref_b[0]][ref_b[1]]),
                )

        self.mask = mask
        if stats is None:
            self.stats = ()
            self.pearsons = {}
            self.hints = ()
            return self

        self.stats = stats
        pearsons: dict[tuple[FeatureRef, FeatureRef], float | None] = {}
        hints: list[Hint] = []
        for pair, cov in pairs.items():
            (col_a, feat_a), (col_b, feat_b) = pair
            left = stats[col_a][feat_a]
            right = stats[col_b][feat_b]
            assert left is not None and right is not None
            r = cov.pearson(left, right)
            pearsons[pair] = r
            if r is not None and abs(r) > self.corr_threshold:
                hints.append(pair)

        hints.sort()
        self.pearsons = pearsons
        self.hints = tuple(hints)
        return self

    def expand_stats(self) -> None:
        """Prefix stats with None slots matching the prepended hint column."""
        self.stats = ((None,) * len(self.hints),) + self.stats


class DiscreteAnalyzer:
    """Find cross-column feature combinations with bounded joint cardinality."""

    def __init__(self, max_buckets: int, fundep_size: int = 2) -> None:
        if fundep_size < 1:
            raise ValueError(f"fundep_size must be at least 1, got {fundep_size}")
        self.max_buckets = max_buckets
        self.fundep_size = fundep_size
        self.histograms: dict[Hint, Counter[tuple[FeatureValue, ...]]] = {}
        self.stats = None
        self.hints: tuple[Hint, ...] = ()

    def fit(self, expanded_rows: Iterable[ExpandedRow]) -> DiscreteAnalyzer:
        histograms: dict[Hint, Counter[tuple[FeatureValue, ...]]] | None = None

        for row in expanded_rows:
            if histograms is None:
                histograms = {
                    ref_tuple: Counter()
                    for ref_tuple in cross_column_refs(row, self.fundep_size)
                }

            overflowed: list[Hint] = []
            for ids, hist in histograms.items():
                bucket_key = tuple(row[column][feature] for column, feature in ids)
                hist[bucket_key] += 1
                if len(hist) > self.max_buckets:
                    overflowed.append(ids)

            for ids in overflowed:
                del histograms[ids]

        if histograms is None:
            self.histograms = {}
            self.hints = ()
        else:
            self.histograms = histograms
            self.hints = tuple(histograms.keys())
        return self

    def expand_stats(self) -> None:
        """Discrete analysis adds no per-feature statistics."""
        return None
