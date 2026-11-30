"""Test module for the Raha project pipeline."""

"""Integration tests for pipeline.py against the Raha project modules."""

import pandas as pd
import pytest

from raha_project.pipeline import prepare_pipeline_state, run_raha


def _synthetic_fixture():
    # 10 rows x 2 columns.
    # Col 0: rows 0..6 clean, rows 7..9 dirty.
    # Col 1: rows 0..7 clean, rows 8..9 dirty.
    # Strategies give every row at least one non-zero feature so clustering runs.
    df = pd.DataFrame(
        {
            "a": [f"ok_{i}" for i in range(7)] + ["ERR_1", "ERR_2", "ERR_3"],
            "b": [f"good_{i}" for i in range(8)] + ["BAD_1", "BAD_2"],
        }
    )
    dataset = {"name": "synthetic", "dirty": df, "n_rows": 10, "n_columns": 2}
    actual_errors = {(7, 0), (8, 0), (9, 0), (8, 1), (9, 1)}

    strategies = [
        {
            "strategy_id": "pvd_clean_col0",
            "flagged_cells": {(r, 0) for r in range(7)},
        },
        {
            "strategy_id": "od_dirty_col0",
            "flagged_cells": {(7, 0), (8, 0), (9, 0)},
        },
        {
            "strategy_id": "pvd_clean_col1",
            "flagged_cells": {(r, 1) for r in range(8)},
        },
        {
            "strategy_id": "od_dirty_col1",
            "flagged_cells": {(8, 1), (9, 1)},
        },
    ]
    return dataset, actual_errors, strategies


def test_pipeline_end_to_end_cluster_mode():
    dataset, actual_errors, strategies = _synthetic_fixture()
    result = run_raha(dataset, actual_errors, strategies, budget=4, seed=7)

    assert len(result["labeled_rows"]) == 4
    assert len(set(result["labeled_rows"])) == 4
    assert result["skipped_columns"] == {}
    assert result["predicted_errors"] == actual_errors
    assert 4 in result["predictions_by_budget"]
    assert result["timings"]["total_time"] >= 0.0


def test_pipeline_cached_state_matches_uncached():
    dataset, actual_errors, strategies = _synthetic_fixture()
    uncached = run_raha(dataset, actual_errors, strategies, budget=3, seed=11)

    state = prepare_pipeline_state((dataset["n_rows"], dataset["n_columns"]), strategies)
    cached = run_raha(dataset, actual_errors, prepared_state=state, budget=3, seed=11)

    assert cached["labeled_rows"] == uncached["labeled_rows"]
    assert cached["predicted_errors"] == uncached["predicted_errors"]


def test_pipeline_record_budgets_and_random_baseline():
    dataset, actual_errors, strategies = _synthetic_fixture()
    result = run_raha(
        dataset,
        actual_errors,
        strategies,
        budget=5,
        sampling_method="random",
        seed=3,
        record_budgets=[1, 3, 5],
    )
    assert sorted(result["predictions_by_budget"]) == [1, 3, 5]
    assert result["predictions_by_budget"][5] == result["predicted_errors"]
    assert len(result["labeled_rows"]) == 5


def test_pipeline_handles_budget_larger_than_rows():
    dataset, actual_errors, strategies = _synthetic_fixture()
    result = run_raha(dataset, actual_errors, strategies, budget=25, seed=0)

    assert len(result["labeled_rows"]) == dataset["n_rows"]
    assert result["predicted_errors"] == actual_errors


def test_pipeline_handles_skipped_zero_vector_column():
    dataset, actual_errors, _ = _synthetic_fixture()
    # Only flag dirty cells -> clean rows have all-zero vectors, triggering skip.
    sparse_strategies = [
        {"strategy_id": "only_dirty_0", "flagged_cells": {(7, 0), (8, 0), (9, 0)}},
        {"strategy_id": "only_dirty_1", "flagged_cells": {(8, 1), (9, 1)}},
    ]
    result = run_raha(dataset, actual_errors, sparse_strategies, budget=4, seed=1)
    assert result["skipped_columns"] == {0: "zero_vector", 1: "zero_vector"}
    assert isinstance(result["predicted_errors"], set)


def test_pipeline_rejects_invalid_args():
    dataset, actual_errors, strategies = _synthetic_fixture()
    with pytest.raises(ValueError):
        run_raha(dataset, None, strategies, budget=2)
    with pytest.raises(ValueError):
        run_raha(dataset, actual_errors, None, budget=2)
    with pytest.raises(ValueError):
        run_raha(dataset, actual_errors, strategies, budget=0)
    with pytest.raises(ValueError):
        run_raha(dataset, actual_errors, strategies, sampling_method="invalid")