""" Classifier functions for the Raha project. """

"""Train one Gradient Boosting classifier per column and predict unlabeled cells."""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier


def _validate_binary_label(label, context):
    if isinstance(label, bool) or not isinstance(label, (int, np.integer)) or label not in (0, 1):
        raise ValueError(f"Label for {context} must be 0 or 1")
    return int(label)


def classify_column(
    feature_matrix,
    training_row_labels,
    direct_row_labels=None,
    random_state=42,
):
    """Predict 0/1 labels for every row in a single column.

    Follows Raha Algorithm 1: fits GradientBoostingClassifier on
    training_row_labels (direct + propagated) and predicts only the remaining
    unlabeled rows. Safely handles fully-labeled columns, single-class training
    sets, and zero-feature columns.
    """
    matrix = np.asarray(feature_matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("feature_matrix must be 2D with at least one row")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("feature_matrix must contain only finite values")

    n_rows, n_features = matrix.shape
    direct_row_labels = {} if direct_row_labels is None else direct_row_labels

    predictions = np.zeros(n_rows, dtype=int)
    validated_train = {}
    for row, label in training_row_labels.items():
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)) or not (0 <= row < n_rows):
            raise ValueError(f"Training row {row} is out of bounds")
        r = int(row)
        validated_train[r] = _validate_binary_label(label, f"row {r}")
        predictions[r] = validated_train[r]

    unlabeled_rows = [row for row in range(n_rows) if row not in validated_train]

    if unlabeled_rows and validated_train:
        train_rows = sorted(validated_train)
        y_train = np.array([validated_train[r] for r in train_rows], dtype=int)
        unique_classes = np.unique(y_train)

        if len(unique_classes) == 1:
            # Single-class training set: skip sklearn fit() to prevent ValueError.
            predictions[unlabeled_rows] = int(unique_classes[0])
        elif n_features == 0:
            # No surviving features: fall back to majority class in training set.
            ones = int(np.sum(y_train == 1))
            zeros = len(y_train) - ones
            predictions[unlabeled_rows] = 1 if ones > zeros else 0
        else:
            model = GradientBoostingClassifier(random_state=random_state)
            model.fit(matrix[train_rows], y_train)
            predictions[unlabeled_rows] = model.predict(matrix[unlabeled_rows])

    # Direct user labels always take precedence.
    for row, label in direct_row_labels.items():
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)) or not (0 <= row < n_rows):
            raise ValueError(f"Direct label row {row} is out of bounds")
        predictions[int(row)] = _validate_binary_label(label, f"direct row {row}")

    return predictions


def classify_dataset(
    column_features,
    training_labels,
    direct_labels=None,
    random_state=42,
):
    """Run per-column classification across the entire dataset.

    Parameters
    ----------
    column_features : dict[int, np.ndarray]
        Output of features.build_features().
    training_labels : dict[tuple[int, int], int]
        Direct + propagated labels from labeling.propagate_labels(), or direct
        labels alone for the uniform random baseline.
    direct_labels : dict[tuple[int, int], int] | None
        Directly labeled cells that must not be overwritten.

    Returns
    -------
    set[tuple[int, int]]
        Predicted erroneous (row, column) cell coordinates.
    """
    if not column_features or sorted(column_features) != list(range(len(column_features))):
        raise ValueError("column_features must have consecutive keys starting at zero")

    n_columns = len(column_features)
    expected_rows = None
    for col in range(n_columns):
        matrix = np.asarray(column_features[col])
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError(f"Column {col} feature matrix must be 2D with at least one row")
        if expected_rows is not None and matrix.shape[0] != expected_rows:
            raise ValueError("All column feature matrices must have the same number of rows")
        expected_rows = matrix.shape[0]

    def _split_by_column(cell_labels, name):
        by_col = {col: {} for col in range(n_columns)}
        for cell, label in cell_labels.items():
            if not isinstance(cell, (tuple, list)) or len(cell) != 2:
                raise ValueError(f"{name} keys must be (row, column) coordinates")
            row, col = cell
            if isinstance(col, bool) or not isinstance(col, (int, np.integer)) or col not in by_col:
                raise ValueError(f"{name} column {col} is out of bounds")
            by_col[int(col)][row] = label
        return by_col

    train_by_col = _split_by_column(training_labels, "training_labels")
    direct_by_col = (
        _split_by_column(direct_labels, "direct_labels")
        if direct_labels is not None
        else {col: {} for col in range(n_columns)}
    )

    predicted_errors = set()
    for col in range(n_columns):
        col_seed = None if random_state is None else random_state + col
        col_preds = classify_column(
            feature_matrix=column_features[col],
            training_row_labels=train_by_col[col],
            direct_row_labels=direct_by_col[col],
            random_state=col_seed,
        )
        for row in np.flatnonzero(col_preds == 1):
            predicted_errors.add((int(row), col))

    return predicted_errors