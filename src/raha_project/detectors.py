"""run the initial detectors and collect their results for raha's features."""

from dboost_project.dataset import Dataset as DBoostDataset
from dboost_project.detect import DetectionConfig, detect_dataset


def run_detectors(dirty, config=None):
    """use the string dataframe from load_dataset; config only selects families."""
    if dirty.empty:
        raise ValueError("dirty must have at least one row and column")
    if config is None:
        config = {}
    if not isinstance(config, dict) or set(config) - {"families"}:
        raise ValueError("config only supports a families list")

    families = config.get("families", ["OD", "PVD", "RVD"])
    if not isinstance(families, (list, tuple)) or not families:
        raise ValueError("families must be a nonempty list of detector names")
    if any(family not in ("OD", "PVD", "RVD") for family in families):
        raise ValueError("supported families are OD, PVD, and RVD")

    results = []
    if "OD" in families:
        dataset = _prepare_dboost_dataset(dirty)
        results.extend(_run_dboost(dataset, _build_dboost_configs()))
    if "PVD" in families:
        results.extend(_run_pattern_detectors(dirty))
    if "RVD" in families:
        results.extend(_run_rule_detectors(dirty))

    if not results:
        raise ValueError("the selected families generated no strategies for this table")
    return results


def _prepare_dboost_dataset(dirty):
    """pack the table into dboost's format."""
    rows = []
    for row in dirty.itertuples(index=False, name=None):
        rows.append(tuple(str(value) for value in row))
    column_types = tuple(str for _ in range(dirty.shape[1]))
    return DBoostDataset.from_rows(rows, column_types)


def _build_dboost_configs():
    """use the agreed 25 histogram and 9 gaussian configurations."""
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    tolerances = [1.0, 1.3, 1.5, 1.7, 2.0, 2.3, 2.5, 2.7, 3.0]
    configurations = []

    for peak in thresholds:
        for outlier in thresholds:
            strategy_id = f"OD:histogram:peak={peak}:outlier={outlier}"
            settings = DetectionConfig(
                model="histogram",
                peak_threshold=peak,
                outlier_threshold=outlier,
            )
            configurations.append((strategy_id, settings))

    for tolerance in tolerances:
        strategy_id = f"OD:gaussian:tolerance={tolerance}"
        settings = DetectionConfig(model="gaussian", gaussian_tolerance=tolerance)
        configurations.append((strategy_id, settings))
    return configurations


def _run_dboost(dataset, configurations):
    """call the existing dboost code once for each configuration."""
    results = []
    for strategy_id, settings in configurations:
        try:
            report = detect_dataset(dataset, settings)
        except Exception as error:
            raise RuntimeError(f"{strategy_id} failed: {error}") from error

        if report.dataset_shape != dataset.shape:
            raise ValueError(f"{strategy_id} returned a different dataset shape")
        flagged_cells = set(report.flagged_cells)
        for row, column in flagged_cells:
            if not (0 <= row < dataset.n_rows and 0 <= column < dataset.n_columns):
                raise ValueError(f"{strategy_id} returned an out-of-bounds cell")

        results.append({
            "strategy_id": strategy_id,
            "family": "OD",
            "flagged_cells": flagged_cells,
        })
    return results


def _run_pattern_detectors(dirty):
    """make a separate detector for each character found in each column."""
    results = []
    for column in range(dirty.shape[1]):
        values = dirty.iloc[:, column].tolist()
        characters = set()
        for value in values:
            characters.update(value)

        for character in sorted(characters):
            flagged_cells = set()
            for row, value in enumerate(values):
                if character in value:
                    flagged_cells.add((row, column))

            results.append({
                "strategy_id": f"PVD:column={column}:char={ord(character)}",
                "family": "PVD",
                "flagged_cells": flagged_cells,
            })
    return results


def _run_rule_detectors(dirty):
    """check whether a value in one column maps to several in another column."""
    results = []
    rows = list(dirty.itertuples(index=False, name=None))
    n_columns = dirty.shape[1]

    for left in range(n_columns):
        for right in range(n_columns):
            if left == right:
                continue

            values_by_left = {}
            for row in rows:
                left_value, right_value = row[left], row[right]
                if left_value and right_value:
                    if left_value not in values_by_left:
                        values_by_left[left_value] = set()
                    values_by_left[left_value].add(right_value)

            conflicts = set()
            for value, related_values in values_by_left.items():
                if len(related_values) > 1:
                    conflicts.add(value)

            flagged_cells = set()
            for row_index, row in enumerate(rows):
                if row[left] in conflicts:
                    flagged_cells.add((row_index, left))
                    flagged_cells.add((row_index, right))

            results.append({
                "strategy_id": f"RVD:{left}->{right}",
                "family": "RVD",
                "flagged_cells": flagged_cells,
            })
    return results
