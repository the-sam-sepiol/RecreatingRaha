"""build binary features from the cells flagged by each detector configuration."""

import numpy as np


def build_features(dataset_shape, strategy_results):
    """return one feature matrix per data column, keeping the original row order."""

    
    if len(dataset_shape) != 2:
        raise ValueError("dataset_shape must contain a row count and column count")
    n_rows, n_columns = dataset_shape
    for size in (n_rows, n_columns):
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("dataset dimensions must be positive integers")

    strategies = list(strategy_results)
    if not strategies:
        raise ValueError("No detector strategies were supplied")

    strategy_ids = [strategy["strategy_id"] for strategy in strategies]
    if any(not isinstance(name, str) or not name.strip() for name in strategy_ids):
        raise ValueError("Every strategy needs a nonempty string strategy_id")
    if len(set(strategy_ids)) != len(strategy_ids):
        raise ValueError("strategy_id values must be unique")
    strategies = sorted(strategies, key=lambda strategy: strategy["strategy_id"])

    features = {}
    for column in range(n_columns):
        features[column] = np.zeros((n_rows, len(strategies)), dtype=np.uint8)

    for strategy_index, strategy in enumerate(strategies):
        for cell in strategy["flagged_cells"]:
            if not isinstance(cell, (tuple, list)) or len(cell) != 2:
                raise ValueError("flagged_cells must contain (row, column) coordinates")
            row, column = cell
            for coordinate in (row, column):
                if isinstance(coordinate, bool) or not isinstance(coordinate, (int, np.integer)):
                    raise ValueError("Cell coordinates must be integers")
            if not (0 <= row < n_rows and 0 <= column < n_columns):
                raise ValueError(f"Flagged cell {cell} is outside the dataset")
            features[column][row, strategy_index] = 1

    for column, matrix in features.items():
        # drop features that give every row the same value, whether zero or one.
        keep = np.any(matrix != matrix[0, :], axis=0)
        features[column] = matrix[:, keep]

    return features
