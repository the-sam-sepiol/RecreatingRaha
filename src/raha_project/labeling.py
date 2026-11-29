""" Labeling functions for the Raha project. """

"""Simulate user row labeling and propagate labels across column clusters."""

import numpy as np


def _validate_non_negative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def label_row(row_index, n_columns, actual_errors):
    """Label every cell in a sampled row as 0 (clean) or 1 (error).

    Parameters
    ----------
    row_index : int
        Zero-indexed row chosen by sampling.sample_row().
    n_columns : int
        Number of columns in the dataset.
    actual_errors : set[tuple[int, int]]
        Ground-truth (row, column) error coordinates from dataset.load_dataset().

    Returns
    -------
    dict[tuple[int, int], int]
        Mapping of (row_index, column) -> 0 or 1 for every column in the row.
    """
    row_index = _validate_non_negative_int(row_index, "row_index")
    n_columns = _validate_positive_int(n_columns, "n_columns")
    if actual_errors is None:
        raise ValueError("actual_errors is required for simulated user labeling")

    return {
        (row_index, col): (1 if (row_index, col) in actual_errors else 0)
        for col in range(n_columns)
    }


def propagate_labels(clusters, direct_labels, n_rows, n_columns, method="homogeneity"):
    """Propagate direct user labels to unlabeled cells in the same cluster.

    Parameters
    ----------
    clusters : dict[int, dict[int, list[int]]]
        Output of clustering.get_clusters() from the final sampling iteration.
        An empty dict for a column indicates that column was skipped.
    direct_labels : dict[tuple[int, int], int]
        Directly labeled (row, column) positions mapped to 0 or 1.
    n_rows, n_columns : int
        Dataset dimensions.
    method : {"homogeneity", "majority"}
        Conflict resolution policy for clusters containing mixed user labels.
        "homogeneity" propagates only in conflict-free clusters; "majority"
        propagates the strict majority class.

    Returns
    -------
    dict[tuple[int, int], int]
        Combined dictionary of direct and propagated labels. Directly labeled
        cells always keep their original labels.
    """
    n_rows = _validate_positive_int(n_rows, "n_rows")
    n_columns = _validate_positive_int(n_columns, "n_columns")
    if method not in ("homogeneity", "majority"):
        raise ValueError("method must be 'homogeneity' or 'majority'")
    if not clusters or sorted(clusters) != list(range(n_columns)):
        raise ValueError("clusters must have consecutive column keys starting at zero")

    propagated = {}
    for cell, label in direct_labels.items():
        if not isinstance(cell, (tuple, list)) or len(cell) != 2:
            raise ValueError("direct_labels keys must be (row, column) coordinates")
        row = _validate_non_negative_int(cell[0], "row")
        col = _validate_non_negative_int(cell[1], "column")
        if not (0 <= row < n_rows and 0 <= col < n_columns):
            raise ValueError(f"Label coordinate {cell} is outside dataset bounds")
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError(f"Label for {cell} must be 0 or 1")
        propagated[(row, col)] = int(label)

    direct_set = set(propagated)

    for col in range(n_columns):
        column_clusters = clusters[col]
        if not column_clusters:
            continue

        seen_rows = set()
        for members in column_clusters.values():
            if len(members) == 0:
                raise ValueError(f"Column {col} contains an empty cluster")

            validated_members = []
            for row in members:
                row = _validate_non_negative_int(row, "row")
                if row >= n_rows:
                    raise ValueError(f"Cluster row {row} is outside dataset bounds")
                if row in seen_rows:
                    raise ValueError(f"Row {row} appears in multiple clusters in column {col}")
                seen_rows.add(row)
                validated_members.append(row)

            observed = [
                propagated[(row, col)]
                for row in validated_members
                if (row, col) in direct_set
            ]
            if not observed:
                continue

            if method == "homogeneity":
                unique_labels = set(observed)
                if len(unique_labels) != 1:
                    continue
                cluster_label = next(iter(unique_labels))
            else:
                ones = sum(observed)
                zeros = len(observed) - ones
                if ones == zeros:
                    continue
                cluster_label = 1 if ones > zeros else 0

            for row in validated_members:
                if (row, col) not in direct_set:
                    propagated[(row, col)] = cluster_label

    return propagated