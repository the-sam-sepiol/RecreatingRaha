""" Tests for the classifier functions in the Raha project. """

"""Unit tests for classifier.py."""

import numpy as np
import pytest

from raha_project.classifier import classify_column, classify_dataset
from raha_project.labeling import propagate_labels


def test_classify_column_learns_separable_pattern():
    # Feature 0 cleanly separates clean (0) from dirty (1).
    X = np.array(
        [[0, 0], [0, 1], [0, 0], [1, 0], [1, 1], [1, 0], [0, 1], [1, 1]],
        dtype=np.uint8,
    )
    train = {0: 0, 1: 0, 3: 1, 4: 1}
    preds = classify_column(X, train, direct_row_labels=train, random_state=0)
    assert preds.tolist() == [0, 0, 0, 1, 1, 1, 0, 1]


def test_classify_column_single_class_fast_paths():
    X = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=np.uint8)

    all_clean = classify_column(X, {0: 0, 1: 0})
    assert all_clean.tolist() == [0, 0, 0, 0]

    all_dirty = classify_column(X, {0: 1, 2: 1})
    assert all_dirty.tolist() == [1, 1, 1, 1]


def test_classify_column_zero_features_falls_back_to_majority():
    X = np.empty((5, 0), dtype=np.uint8)
    train = {0: 1, 1: 1, 2: 0}
    preds = classify_column(X, train, direct_row_labels=train)
    assert preds.tolist() == [1, 1, 0, 1, 1]


def test_classify_column_preserves_propagated_and_direct_labels():
    # Even if row 2 looks like class 0 in feature space, its training label stays 1.
    X = np.array([[0], [0], [0], [1], [1]], dtype=np.uint8)
    train = {0: 0, 1: 0, 2: 1, 3: 1}
    preds = classify_column(X, train, direct_row_labels={0: 0, 3: 1}, random_state=0)
    assert preds[2] == 1
    assert preds[4] == 1


def test_classify_column_no_training_labels_defaults_to_clean():
    X = np.array([[0], [1], [1]], dtype=np.uint8)
    preds = classify_column(X, {})
    assert preds.tolist() == [0, 0, 0]


def test_classify_dataset_end_to_end_with_propagation():
    column_features = {
        0: np.array([[0], [0], [1], [1], [0], [1]], dtype=np.uint8),
        1: np.empty((6, 0), dtype=np.uint8),  # zero-feature column
    }
    clusters = {
        0: {0: [0, 1], 1: [2, 3], 2: [4, 5]},
        1: {},  # skipped column
    }
    direct = {(0, 0): 0, (2, 0): 1, (0, 1): 0, (2, 1): 0}
    propagated = propagate_labels(clusters, direct, n_rows=6, n_columns=2)

    predicted_errors = classify_dataset(column_features, propagated, direct_labels=direct, random_state=0)
    # Column 0: rows 2, 3 (propagated) and 5 (predicted) are dirty. Column 1: all clean.
    assert predicted_errors == {(2, 0), (3, 0), (5, 0)}


def test_classify_dataset_rejects_invalid_inputs():
    good = {0: np.zeros((3, 1), dtype=np.uint8)}
    with pytest.raises(ValueError):
        classify_dataset({1: np.zeros((3, 1))}, {})
    with pytest.raises(ValueError):
        classify_dataset(
            {0: np.zeros((3, 1)), 1: np.zeros((4, 1))},
            {},
        )
    with pytest.raises(ValueError):
        classify_dataset(good, {(0, 0): 2})
    with pytest.raises(ValueError):
        classify_dataset(good, {(0, 5): 1})