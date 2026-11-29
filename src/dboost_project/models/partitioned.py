"""Per-context meta-modeling over correlated feature groups.

A hint vector is split into a context key and a residual subpopulation vector.
The residual vectors are projected into rows for a fresh underlying model per
context. The wrapper itself is independent of any particular base model.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from numbers import Number
from typing import Protocol, TypeAlias

from dboost_project.stats.accumulator import FeatureStats

ModelRow: TypeAlias = tuple[tuple[object, ...], ...]
HintVector: TypeAlias = tuple[Hashable, ...]
FeatureRef: TypeAlias = tuple[int, int]
Discrepancy: TypeAlias = tuple[FeatureRef, ...]
Projector: TypeAlias = Callable[[tuple[Hashable, ...]], ModelRow]
AnalyzerFactory: TypeAlias = Callable[[Sequence[ModelRow]], object]


class _UnderlyingModel(Protocol):
    def fit(self, Xs: Iterable[ModelRow], analyzer: object | None = None) -> None: ...

    def find_discrepancies(
        self, X: ModelRow, row_id: object = None
    ) -> list[Discrepancy]: ...


class _AnalyzerView:
    """Minimal stats carrier for base models that need per-context moments."""

    def __init__(self, stats: tuple[tuple[FeatureStats | None, ...], ...]) -> None:
        self.stats = stats
        self.hints: tuple[()] = ()


class PartitionedModel:
    """Fit one independent base model per value of each hint's key feature.

    By default, each residual feature becomes one ordinary feature field. A
    custom ``projector`` can adapt the residual vector to a base model's input
    convention (for example, a single joint hint vector for a mixture model).
    """

    ID = "partitioned"

    def __init__(
        self,
        model_factory: Callable[[], _UnderlyingModel],
        *,
        key_index: int = 0,
        projector: Projector | None = None,
        analyzer_factory: AnalyzerFactory | None = None,
    ) -> None:
        if key_index < 0:
            raise ValueError("key_index must be non-negative")
        self.model_factory = model_factory
        self.key_index = key_index
        self.projector = projector or self._ordinary_feature_row
        self.analyzer_factory = analyzer_factory
        self.models: tuple[dict[Hashable, _UnderlyingModel], ...] | None = None

    @staticmethod
    def _ordinary_feature_row(values: tuple[Hashable, ...]) -> ModelRow:
        """Place each remaining attribute in its own expanded feature field."""
        return ((),) + tuple((value,) for value in values)

    @staticmethod
    def _as_hint(value: object) -> HintVector:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise TypeError("each correlation hint must be a sequence of values")
        hint = tuple(value)
        if not hint:
            raise ValueError("correlation hint vectors cannot be empty")
        try:
            hash(hint[0])
        except TypeError as error:
            raise TypeError("partition keys must be hashable") from error
        return hint

    def _project(self, hint: HintVector) -> tuple[Hashable, ModelRow]:
        if self.key_index >= len(hint):
            raise ValueError(
                f"key_index {self.key_index} is outside a hint of length {len(hint)}"
            )
        key = hint[self.key_index]
        residual = hint[: self.key_index] + hint[self.key_index + 1 :]
        return key, self.projector(residual)

    @staticmethod
    def _stats_analyzer(rows: Sequence[ModelRow]) -> _AnalyzerView:
        if not rows:
            return _AnalyzerView(())
        shape = tuple(len(field) for field in rows[0])
        if any(tuple(len(field) for field in row) != shape for row in rows):
            raise ValueError("projected rows must have a consistent feature shape")

        fields: list[tuple[FeatureStats | None, ...]] = []
        for field_id, feature_count in enumerate(shape):
            field_stats: list[FeatureStats | None] = []
            for feature_id in range(feature_count):
                first = rows[0][field_id][feature_id]
                if not isinstance(first, Number):
                    field_stats.append(None)
                    continue
                stats = FeatureStats()
                for row in rows:
                    value = row[field_id][feature_id]
                    if isinstance(value, (int, float)):
                        stats.update(value)
                field_stats.append(stats if stats.count else None)
            fields.append(tuple(field_stats))
        return _AnalyzerView(tuple(fields))

    def fit(self, Xs: Iterable[ModelRow], analyzer: object | None = None) -> None:
        """Group each hint by key and fit an independent model for every group."""
        del analyzer
        rows = list(Xs)
        if not rows:
            self.models = ()
            return
        if any(not row for row in rows):
            raise ValueError("partitioned rows must contain a hint field at index 0")

        n_hints = len(rows[0][0])
        if any(len(row[0]) != n_hints for row in rows):
            raise ValueError("the number of hints must be consistent across rows")

        grouped: list[dict[Hashable, list[ModelRow]]] = [
            {} for _ in range(n_hints)
        ]
        for row in rows:
            for hint_id, raw_hint in enumerate(row[0]):
                key, projected = self._project(self._as_hint(raw_hint))
                grouped[hint_id].setdefault(key, []).append(projected)

        fitted: list[dict[Hashable, _UnderlyingModel]] = []
        for groups in grouped:
            per_key: dict[Hashable, _UnderlyingModel] = {}
            for key, projected_rows in groups.items():
                model = self.model_factory()
                analyzer_view = (
                    self.analyzer_factory(projected_rows)
                    if self.analyzer_factory is not None
                    else self._stats_analyzer(projected_rows)
                )
                model.fit(projected_rows, analyzer_view)
                per_key[key] = model
            fitted.append(per_key)
        self.models = tuple(fitted)

    def find_discrepancies(
        self, X: ModelRow, row_id: object = None
    ) -> list[Discrepancy]:
        """Map any context-model anomaly back to its original hint reference."""
        if self.models is None:
            raise RuntimeError("fit the partitioned model before classification")
        if not X:
            return []

        discrepancies: list[Discrepancy] = []
        for hint_id, (raw_hint, per_key) in enumerate(zip(X[0], self.models)):
            key, projected = self._project(self._as_hint(raw_hint))
            model = per_key.get(key)
            if model is not None and model.find_discrepancies(projected, row_id):
                discrepancies.append(((0, hint_id),))
        return discrepancies
