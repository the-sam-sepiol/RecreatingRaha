"""Tests for the dBoost pipeline."""

from __future__ import annotations

import json

import pytest

from dboost_project.cli import main
from dboost_project.dataset import Dataset
from dboost_project.detect import DetectionConfig, detect_dataset
from dboost_project.expansion import Expansion
from dboost_project.io import read_csv
from dboost_project.stats import StatisticalAnalyzer, expand_hints


def test_csv_loading_and_expansion_preserve_headerless_typed_data(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("32-G414,10\nplain,20\nbad,not-an-int\n", encoding="utf-8")
    warnings = []

    dataset = read_csv(path, warn=warnings.append)
    expansion = Expansion.for_types(dataset.column_types)
    expanded = expansion.expand_row(dataset.row(0))

    assert dataset.column_types == (str, int)
    assert dataset.rows == (("32-G414", 10), ("plain", 20))
    assert len(warnings) == 1 and "invalid types" in warnings[0]
    assert expanded[0][expansion.feature_names[0].index("strp")] == "<num>-G<num>"
    assert expanded[1][expansion.feature_names[1].index("id")] == 10


def test_statistical_analysis_builds_and_expands_a_correlation_hint():
    rows = [((float(value),), (float(2 * value + 1),)) for value in range(5)]
    analyzer = StatisticalAnalyzer(0.7).fit(rows)

    hint = ((0, 0), (1, 0))
    assert analyzer.hints == (hint,)
    assert analyzer.pearsons[hint] == pytest.approx(1.0)
    assert expand_hints(rows[0], analyzer.hints)[0] == ((0.0, 1.0),)

    analyzer.expand_stats()
    assert analyzer.stats[0] == (None,)


def test_histogram_cli_reports_row_cell_and_distribution_evidence(tmp_path, capsys):
    path = tmp_path / "categorical.csv"
    path.write_text("\n".join(["common"] * 39 + ["rare"]) + "\n", encoding="utf-8")

    assert main(["detect", str(path), "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)

    assert report["model"] == "histogram"
    assert report["dataset_shape"] == [40, 1]
    assert report["flagged_cells"] == [[39, 0]]
    finding = report["detections"][0]["findings"][0]
    assert finding["cells"][0]["value"] == "rare"
    assert finding["histogram"]["denominator"] == 40
    assert finding["histogram"]["bins"]


def test_gaussian_detection_maps_a_numeric_outlier_to_its_input_cell():
    dataset = Dataset.from_rows([(0.0,)] * 20 + [(100.0,)], (float,))
    report = detect_dataset(dataset, DetectionConfig(model="gaussian"))

    assert report.model == "gaussian"
    assert report.flagged_cells == ((20, 0),)
    assert all(
        finding.histogram is None
        for detection in report.detections
        for finding in detection.findings
    )
