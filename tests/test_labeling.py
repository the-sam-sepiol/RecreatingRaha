""" Tests for the labeling functions in the Raha project. """

"""Unit tests for labeling.py."""

import pytest

from raha_project.labeling import label_row, propagate_labels


def test_label_row_marks_clean_and_dirty_cells():
    actual_errors = {(2, 0), (2, 3), (5, 1)}
    result = label_row(row_index=2, n_columns=4, actual_errors=actual_errors)
    assert result == {(2, 0): 1, (2, 1): 0, (2, 2): 0, (2, 3): 1}


def test_label_row_all_clean():
    result = label_row(row_index=0, n_columns=3, actual_errors={(1, 1)})
    assert result == {(0, 0): 0, (0, 1): 0, (0, 2): 0}


def test_label_row_rejects_missing_ground_truth_and_bad_args():
    with pytest.raises(ValueError):
        label_row(0, 3, None)
    with pytest.raises(ValueError):
        label_row(-1, 3, set())
    with pytest.raises(ValueError):
        label_row(True, 3, set())
    with pytest.raises(ValueError):
        label_row(0, 0, set())


def test_propagate_labels_homogeneity_and_unlabeled_clusters():
    clusters = {
        0: {0: [0, 1, 2], 1: [3, 4], 2: [5]},
        1: {},  # skipped column
    }
    direct_labels = {
        (0, 0): 0,
        (3, 0): 1,
        (0, 1): 1,
        (3, 1): 0,
    }
    result = propagate_labels(clusters, direct_labels, n_rows=6, n_columns=2, method="homogeneity")

    # Column 0: cluster 0 -> 0, cluster 1 -> 1, cluster 2 stays unlabeled.
    assert result[(0, 0)] == 0
    assert result[(1, 0)] == 0
    assert result[(2, 0)] == 0
    assert result[(3, 0)] == 1
    assert result[(4, 0)] == 1
    assert (5, 0) not in result

    # Column 1 (skipped): only direct labels remain.
    assert result[(0, 1)] == 1
    assert result[(3, 1)] == 0
    assert (1, 1) not in result
    assert (2, 1) not in result


def test_propagate_labels_conflict_homogeneity_vs_majority():
    # Cluster 0 has two 1s and one 0; row 3 is unlabeled.
    clusters = {0: {0: [0, 1, 2, 3]}}
    direct_labels = {(0, 0): 1, (1, 0): 1, (2, 0): 0}

    hom = propagate_labels(clusters, direct_labels, n_rows=4, n_columns=1, method="homogeneity")
    assert (3, 0) not in hom
    assert hom[(0, 0)] == 1 and hom[(2, 0)] == 0

    maj = propagate_labels(clusters, direct_labels, n_rows=4, n_columns=1, method="majority")
    assert maj[(3, 0)] == 1
    # Direct minority label must never be overwritten.
    assert maj[(2, 0)] == 0


def test_propagate_labels_majority_tie_does_not_propagate():
    clusters = {0: {0: [0, 1, 2]}}
    direct_labels = {(0, 0): 0, (1, 0): 1}
    result = propagate_labels(clusters, direct_labels, n_rows=3, n_columns=1, method="majority")
    assert (2, 0) not in result


def test_propagate_labels_rejects_invalid_inputs():
    clusters = {0: {0: [0, 1]}}
    with pytest.raises(ValueError):
        propagate_labels(clusters, {}, n_rows=2, n_columns=1, method="invalid")
    with pytest.raises(ValueError):
        propagate_labels({1: {0: [0, 1]}}, {}, n_rows=2, n_columns=1)
    with pytest.raises(ValueError):
        propagate_labels(clusters, {(0, 0): True}, n_rows=2, n_columns=1)
    with pytest.raises(ValueError):
        propagate_labels(clusters, {(5, 0): 1}, n_rows=2, n_columns=1)
    with pytest.raises(ValueError):
        propagate_labels({0: {0: [0, 1], 1: [1]}}, {}, n_rows=2, n_columns=1)