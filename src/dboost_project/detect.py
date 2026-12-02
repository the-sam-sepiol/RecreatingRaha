"""End-to-end loading, expansion, analysis, model fitting, and blame mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dboost_project.dataset import Dataset
from dboost_project.expansion.engine import Expansion
from dboost_project.io.csv_source import read_csv
from dboost_project.models.gaussian import Gaussian
from dboost_project.models.histogram import Histogram
from dboost_project.report import (
    CellBlame,
    DetectionReport,
    FeatureFinding,
    HistogramEvidence,
    RowFinding,
)
from dboost_project.stats.analyzer import DiscreteAnalyzer, StatisticalAnalyzer
from dboost_project.values import FeatureValue

ModelName = Literal["histogram", "gaussian"]
AnalyzerName = Literal["discrete", "statistical"]
ExpandedRow = tuple[tuple[FeatureValue, ...], ...]


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Parameters for the current model and analyzer selection."""

    model: ModelName = "histogram"
    peak_threshold: float = 0.8
    outlier_threshold: float = 0.05
    max_buckets: int = 8
    fundep_size: int = 2
    corr_threshold: float = 0.7
    gaussian_tolerance: float = 1.5
    # None keeps the historical pairing: discrete for histogram, statistical
    # for gaussian. Set it to run either analyzer with either model.
    analyzer: AnalyzerName | None = None


def _make_pipeline(config: DetectionConfig) -> tuple[object, object]:
    if config.model not in ("histogram", "gaussian"):
        raise ValueError(f"unsupported model: {config.model!r}")

    analyzer_name = config.analyzer
    if analyzer_name is None:
        analyzer_name = "discrete" if config.model == "histogram" else "statistical"
    if analyzer_name == "discrete":
        analyzer: object = DiscreteAnalyzer(config.max_buckets, config.fundep_size)
    elif analyzer_name == "statistical":
        analyzer = StatisticalAnalyzer(config.corr_threshold)
    else:
        raise ValueError(f"unsupported analyzer: {analyzer_name!r}")

    if config.model == "histogram":
        return analyzer, Histogram(config.peak_threshold, config.outlier_threshold)
    return analyzer, Gaussian(config.gaussian_tolerance)


def _prepend_hints(row: ExpandedRow, hints: tuple[tuple[tuple[int, int], ...], ...]) -> ExpandedRow:
    return (tuple(tuple(row[column][feature] for column, feature in hint) for hint in hints),) + row


def _source_features(
    model_reference: tuple[int, int],
    hints: tuple[tuple[tuple[int, int], ...], ...],
) -> tuple[tuple[int, int], ...]:
    field_id, feature_id = model_reference
    if field_id == 0:
        if not 0 <= feature_id < len(hints):
            raise ValueError(f"model referred to unknown hint {feature_id}")
        return hints[feature_id]
    return ((field_id - 1, feature_id),)


def _histogram_evidence(
    model: object,
    model_reference: tuple[int, int],
) -> HistogramEvidence | None:
    field_id, feature_id = model_reference
    if isinstance(model, Histogram):
        if model.counters is None or model.sizes is None:
            return None
        if field_id >= len(model.counters) or feature_id >= len(model.counters[field_id]):
            return None
        counter = model.counters[field_id][feature_id]
        denominator = model.sizes[field_id][feature_id]
    else:
        return None

    if counter is None:
        return None
    bins = tuple(
        sorted(
            ((repr(value), int(count)) for value, count in counter.items()),
            key=lambda entry: (-entry[1], entry[0]),
        )
    )
    return HistogramEvidence(bins=bins, denominator=denominator)


def _make_finding(
    *,
    reference: tuple[int, int],
    raw_row: tuple[int | float | str, ...],
    feature_names: tuple[tuple[str, ...], ...],
    hints: tuple[tuple[tuple[int, int], ...], ...],
    model: object,
) -> FeatureFinding:
    source_refs = _source_features(reference, hints)
    names: list[str] = []
    by_column: dict[int, list[str]] = {}
    for column_id, feature_id in source_refs:
        if not 0 <= column_id < len(feature_names):
            raise ValueError(f"model referred to unknown input column {column_id}")
        if not 0 <= feature_id < len(feature_names[column_id]):
            raise ValueError(
                f"model referred to unknown feature {feature_id} in column {column_id}"
            )
        name = feature_names[column_id][feature_id]
        names.append(name)
        column_names = by_column.setdefault(column_id, [])
        if name not in column_names:
            column_names.append(name)

    cells = tuple(
        CellBlame(
            column_id=column_id,
            value=raw_row[column_id],
            feature_names=tuple(column_names),
        )
        for column_id, column_names in by_column.items()
    )
    return FeatureFinding(
        model_reference=reference,
        source_features=source_refs,
        feature_names=tuple(names),
        cells=cells,
        histogram=_histogram_evidence(model, reference),
    )


def detect_dataset(
    dataset: Dataset,
    config: DetectionConfig = DetectionConfig(),
    *,
    source: str | None = None,
) -> DetectionReport:
    """Fit the selected model and return row-level findings with cell blame."""
    expansion = Expansion.for_types(dataset.column_types)
    expanded_rows = tuple(expansion.rows(dataset))
    analyzer, model = _make_pipeline(config)
    analyzer.fit(expanded_rows)
    analyzer.expand_stats()
    hints = tuple(analyzer.hints)
    hinted_rows = tuple(_prepend_hints(row, hints) for row in expanded_rows)
    model.fit(hinted_rows, analyzer)

    detections: list[RowFinding] = []
    for row_id, (raw_row, hinted_row) in enumerate(zip(dataset.rows, hinted_rows)):
        discrepancies = model.find_discrepancies(hinted_row, row_id)
        if not discrepancies:
            continue
        findings = tuple(
            _make_finding(
                reference=reference,
                raw_row=raw_row,
                feature_names=expansion.feature_names,
                hints=hints,
                model=model,
            )
            for discrepancy in discrepancies
            for reference in discrepancy
        )
        detections.append(
            RowFinding(
                row_id=row_id,
                values=raw_row,
                findings=findings,
            )
        )

    return DetectionReport(
        model=config.model,
        dataset_shape=dataset.shape,
        detections=tuple(detections),
        source=source,
    )


def detect_file(
    path: str | Path,
    config: DetectionConfig = DetectionConfig(),
    *,
    delimiter: str = ",",
) -> DetectionReport:
    """Load a headerless CSV and run the configured detection pipeline."""
    path = Path(path)
    dataset = read_csv(path, delimiter=delimiter)
    return detect_dataset(dataset, config, source=str(path))
