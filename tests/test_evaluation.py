"""Tests for the evaluation module of the Raha project."""

"""Unit and integration tests for evaluation.py."""

import pandas as pd

from dboost_project.detect import DetectionConfig
from raha_project.evaluation import (
    compute_metrics,
    dataframe_to_dboost_dataset,
    evaluate_feature_ablation,
    evaluate_main_and_budget,
    evaluate_runtime,
    infer_strategy_family,
    run_dboost_baseline,
)


def _mock_benchmark_fixture():
    # 12 rows x 2 columns; row 10 has a formatting error "0.09%" inside a float-like column
    # to verify dBoost adapter never drops rows or shifts row indices.
    df = pd.DataFrame(
        {
            "abv": ["0.05"] * 10 + ["0.09%", "0.05"],
            "state": ["FL"] * 11 + ["999"],
        }
    )
    dataset = {"name": "mock_beers", "dirty": df, "n_rows": 12, "n_columns": 2}
    actual_errors = {(10, 0), (11, 1)}
    strategies = [
        {"strategy_id": "od_hist_0", "family": "OD", "flagged_cells": {(10, 0)}},
        {"strategy_id": "pvd_clean_0", "family": "PVD", "flagged_cells": {(r, 0) for r in range(12) if r != 10}},
        {"strategy_id": "rvd_fd_1", "family": "RVD", "flagged_cells": {(11, 1)}},
        {"strategy_id": "pvd_clean_1", "family": "PVD", "flagged_cells": {(r, 1) for r in range(11)}},
    ]
    return dataset, actual_errors, strategies


def test_compute_metrics_standard_and_edge_cases():
    m = compute_metrics({(0, 0), (1, 0), (2, 0)}, {(0, 0), (1, 0), (3, 0)})
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 1
    assert abs(m["precision"] - 2 / 3) < 1e-9
    assert abs(m["recall"] - 2 / 3) < 1e-9
    assert abs(m["f1"] - 2 / 3) < 1e-9

    assert compute_metrics(set(), set())["f1"] == 1.0
    assert compute_metrics(set(), {(0, 0)})["f1"] == 0.0
    assert compute_metrics({(0, 0)}, set())["f1"] == 0.0


def test_dataframe_to_dboost_preserves_all_rows_with_dirty_mixed_types():
    dataset, _, _ = _mock_benchmark_fixture()
    db_ds = dataframe_to_dboost_dataset(dataset["dirty"])

    assert db_ds.shape == (12, 2)
    assert db_ds.column_types == (str, str)
    assert db_ds.cell(10, 0) == "0.09%"


def test_run_dboost_baseline_returns_valid_coordinates():
    dataset, _, _ = _mock_benchmark_fixture()
    out = run_dboost_baseline(
        dataset,
        config=DetectionConfig(model="histogram", peak_threshold=0.8, outlier_threshold=0.2),
    )
    assert isinstance(out["predicted_errors"], set)
    assert out["runtime"] >= 0.0
    for row, col in out["predicted_errors"]:
        assert 0 <= row < 12 and 0 <= col < 2


def test_infer_strategy_family():
    assert infer_strategy_family({"strategy_id": "x", "family": "OD"}) == "OD"
    assert infer_strategy_family({"strategy_id": "hist_0.2"}) == "OD"
    assert infer_strategy_family({"strategy_id": "char_check_a"}) == "PVD"
    assert infer_strategy_family({"strategy_id": "fd_city->state"}) == "RVD"


def test_all_three_experiments_generate_csvs_and_pngs(tmp_path):
    dataset, actual_errors, strategies = _mock_benchmark_fixture()
    datasets_map = {"mock_beers": (dataset, actual_errors)}
    strat_map = {"mock_beers": strategies}

    evaluate_main_and_budget(
        datasets_map,
        strat_map,
        budget=4,
        n_runs=2,
        output_dir=tmp_path,
    )
    evaluate_feature_ablation(
        datasets_map,
        strat_map,
        budget=4,
        n_runs=1,
        output_dir=tmp_path,
    )
    evaluate_runtime(
        datasets_map,
        detector_fn=lambda ds: strategies,
        budget=4,
        output_dir=tmp_path,
    )

    for filename in (
        "table1_main_comparison.csv",
        "table2_feature_ablation.csv",
        "table3_runtime_breakdown.csv",
        "chart1_budget_sampling.png",
        "chart2_feature_ablation.png",
        "chart3_runtime_breakdown.png",
    ):
        target = tmp_path / filename
        assert target.exists() and target.stat().st_size > 0