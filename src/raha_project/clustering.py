"""build a clustering tree for each column and reuse it during row selection."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


def build_hierarchies(column_features):
    """return each column's tree, row count, and reason for skipping it.

    each entry contains n_rows, linkage, and skip_reason. use average linkage
    with cosine distance. skip columns with no features or an all-zero row,
    since cosine distance cannot be computed for them. these columns can
    still be passed to the classifier.
    """
    if not column_features or sorted(column_features) != list(range(len(column_features))):
        raise ValueError("Feature columns must have consecutive keys starting at zero")

    hierarchies = {}
    expected_rows = None
    for column in range(len(column_features)):
        matrix = np.asarray(column_features[column], dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError("Each feature matrix must be two-dimensional with at least one row")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Feature matrices must contain only finite numbers")
        n_rows, n_features = matrix.shape
        if expected_rows is not None and n_rows != expected_rows:
            raise ValueError("All feature matrices must have the same number of rows")
        expected_rows = n_rows

        tree = None
        skip_reason = None
        if n_features == 0:
            skip_reason = "no_features"
        elif np.any(np.linalg.norm(matrix, axis=1) == 0):
            skip_reason = "zero_vector"
        elif n_rows > 1:
            tree = linkage(matrix, method="average", metric="cosine")

        hierarchies[column] = {
            "n_rows": n_rows,
            "linkage": tree,
            "skip_reason": skip_reason,
        }

    return hierarchies


def get_clusters(hierarchies, k):
    """return cluster memberships for each column, with at most k groups.

    the result is {column: {cluster_id: [row_indices]}}. an empty dictionary
    means the column was skipped. cluster ids start at zero within each
    column, and tied feature vectors can produce fewer than k groups.
    keep the clusters from the final row selection for label propagation.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    if not hierarchies or sorted(hierarchies) != list(range(len(hierarchies))):
        raise ValueError("Hierarchy columns must have consecutive keys starting at zero")

    clusters = {}
    expected_rows = None
    for column in range(len(hierarchies)):
        hierarchy = hierarchies[column]
        n_rows = hierarchy["n_rows"]
        if isinstance(n_rows, bool) or not isinstance(n_rows, (int, np.integer)) or n_rows < 1:
            raise ValueError("Each hierarchy needs a positive integer n_rows")
        if expected_rows is not None and n_rows != expected_rows:
            raise ValueError("All hierarchies must have the same number of rows")
        expected_rows = n_rows

        clusters[column] = {}
        if hierarchy["skip_reason"] is not None:
            continue
        if n_rows == 1:
            clusters[column] = {0: [0]}
            continue
        if hierarchy["linkage"] is None:
            raise ValueError("An available multi-row hierarchy needs a linkage matrix")

        labels = fcluster(hierarchy["linkage"], min(k, n_rows), criterion="maxclust")
        # number clusters in the order their first rows appear.
        cluster_ids = {}
        for row, label in enumerate(labels):
            if label not in cluster_ids:
                cluster_ids[label] = len(cluster_ids)
            cluster_id = cluster_ids[label]
            if cluster_id not in clusters[column]:
                clusters[column][cluster_id] = []
            clusters[column][cluster_id].append(row)

    return clusters
