import numpy as np


def compute_sampling_probabilities(clusters, labeled_rows, n_rows, method="cluster"):
    """give each row a probability, with zero for rows already labeled.

    clusters[column][cluster_id] holds the rows in that cluster. a skipped
    column is an empty dictionary. only include directly labeled rows in
    labeled_rows, since propagated labels shouldn't affect sampling.
    """
    if not isinstance(n_rows, (int, np.integer)) or isinstance(n_rows, bool) or n_rows < 1:
        raise ValueError("n_rows must be a positive integer")
    if method not in ("cluster", "random"):
        raise ValueError("method must be 'cluster' or 'random'")

    labeled_rows = set(labeled_rows)
    for row in labeled_rows:
        if not isinstance(row, (int, np.integer)) or isinstance(row, bool) or not 0 <= row < n_rows:
            raise ValueError("labeled_rows contains an invalid row index")

    # check that each row appears exactly once in every usable column.
    for column_clusters in clusters.values():
        if not column_clusters:
            continue
        seen_rows = set()
        for members in column_clusters.values():
            if len(members) == 0:
                raise ValueError("clusters cannot contain an empty group")
            for row in members:
                if not isinstance(row, (int, np.integer)) or isinstance(row, bool) or not 0 <= row < n_rows:
                    raise ValueError("cluster contains an invalid row index")
                if row in seen_rows:
                    raise ValueError("a row appears in more than one cluster")
                seen_rows.add(row)
        if seen_rows != set(range(n_rows)):
            raise ValueError("each usable column must include every row")

    candidates = [row for row in range(n_rows) if row not in labeled_rows]
    probabilities = np.zeros(n_rows, dtype=float)
    if not candidates:
        return probabilities

    scores = np.zeros(n_rows, dtype=float)
    if method == "cluster":
        for column_clusters in clusters.values():
            for members in column_clusters.values():
                label_count = sum(row in labeled_rows for row in members)
                # give more weight to clusters with fewer direct labels.
                contribution = np.exp(-label_count)
                for row in members:
                    scores[row] += contribution

    # subtract the largest score before taking exp to avoid overflow.
    # random sampling starts with equal scores, so the remaining rows
    # are equally likely.
    candidate_scores = scores[candidates]
    weights = np.exp(candidate_scores - candidate_scores.max())
    probabilities[candidates] = weights / weights.sum()
    return probabilities


def sample_row(probabilities, rng):
    """pick a row, or return none when every probability is zero.

    create rng once with np.random.default_rng(seed) and reuse it in the loop.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("probabilities must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    total = probabilities.sum()
    if total == 0:
        return None
    if not np.isclose(total, 1.0):
        raise ValueError("probabilities must sum to 1, or all be zero")
    # remove small rounding differences before passing probabilities to choice.
    return int(rng.choice(len(probabilities), p=probabilities / total))
