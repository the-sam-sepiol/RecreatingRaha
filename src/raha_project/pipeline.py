"""Pipeline module for the Raha project."""

"""Orchestrate Raha's end-to-end error detection pipeline (Algorithm 1)."""

from time import perf_counter

import numpy as np

from raha_project.classifier import classify_dataset
from raha_project.clustering import build_hierarchies, get_clusters
from raha_project.features import build_features
from raha_project.labeling import label_row, propagate_labels
from raha_project.sampling import compute_sampling_probabilities, sample_row


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def prepare_pipeline_state(dataset_shape, strategy_results):
    """Build per-column feature matrices and clustering trees once for reuse.

    Caching this state across repeated trials (and across budgets 1..20)
    avoids recomputing deterministic detector features and linkage trees.
    """
    t0 = perf_counter()
    column_features = build_features(dataset_shape, strategy_results)
    feature_time = perf_counter() - t0

    t1 = perf_counter()
    hierarchies = build_hierarchies(column_features)
    hierarchy_time = perf_counter() - t1

    skipped_columns = {
        col: info["skip_reason"]
        for col, info in hierarchies.items()
        if info["skip_reason"] is not None
    }

    return {
        "n_rows": int(dataset_shape[0]),
        "n_columns": int(dataset_shape[1]),
        "features": column_features,
        "hierarchies": hierarchies,
        "skipped_columns": skipped_columns,
        "timings": {
            "feature_time": feature_time,
            "hierarchy_time": hierarchy_time,
        },
    }


def run_raha(
    dataset,
    actual_errors,
    strategy_results=None,
    *,
    prepared_state=None,
    budget=20,
    sampling_method="cluster",
    propagation_method="homogeneity",
    use_propagation=None,
    seed=42,
    record_budgets=None,
):
    """Run Raha's iterative clustering, sampling, labeling, propagation, and classification.

    Parameters
    ----------
    dataset : dict
        Dataset dictionary returned by dataset.load_dataset().
    actual_errors : set[tuple[int, int]]
        Ground-truth (row, column) error coordinates for simulated user labeling.
    strategy_results : list[dict] | None
        Detector outputs passed to features.build_features() when prepared_state
        is not supplied.
    prepared_state : dict | None
        Optional cached output from prepare_pipeline_state().
    budget : int
        Maximum number of rows to sample and label (default 20).
    sampling_method : {"cluster", "random"}
        Row selection policy passed to sampling.compute_sampling_probabilities().
    propagation_method : {"homogeneity", "majority"}
        Conflict resolution policy passed to labeling.propagate_labels().
    use_propagation : bool | None
        Whether to propagate labels through clusters before classification.
        Defaults to True for "cluster" and False for "random" (Section 6.4).
    seed : int | None
        Seed for numpy RNG and per-column GBDT classifiers.
    record_budgets : iterable[int] | None
        Optional checkpoints (e.g. range(1, 21)) at which to run propagation
        and classification along the same sampling trajectory.

    Returns
    -------
    dict
        Keys: predicted_errors, predictions_by_budget, labeled_rows,
        skipped_columns, timings.
    """
    budget = _validate_positive_int(budget, "budget")
    if sampling_method not in ("cluster", "random"):
        raise ValueError("sampling_method must be 'cluster' or 'random'")
    if propagation_method not in ("homogeneity", "majority"):
        raise ValueError("propagation_method must be 'homogeneity' or 'majority'")
    if actual_errors is None:
        raise ValueError("actual_errors is required to simulate user labeling")

    n_rows = _validate_positive_int(dataset["n_rows"], "dataset['n_rows']")
    n_columns = _validate_positive_int(dataset["n_columns"], "dataset['n_columns']")

    if prepared_state is None:
        if strategy_results is None:
            raise ValueError("Provide either strategy_results or prepared_state")
        state = prepare_pipeline_state((n_rows, n_columns), strategy_results)
    else:
        if prepared_state["n_rows"] != n_rows or prepared_state["n_columns"] != n_columns:
            raise ValueError("prepared_state dimensions do not match dataset")
        state = prepared_state

    if use_propagation is None:
        use_propagation = sampling_method == "cluster"

    checkpoint_set = set()
    if record_budgets is not None:
        for b in record_budgets:
            b_int = _validate_positive_int(b, "record_budgets entry")
            if b_int <= budget:
                checkpoint_set.add(b_int)

    column_features = state["features"]
    hierarchies = state["hierarchies"]
    empty_clusters = {col: {} for col in range(n_columns)}
    need_clusters = (sampling_method == "cluster") or use_propagation

    rng = np.random.default_rng(seed)
    labeled_rows = []
    direct_labels = {}
    last_clusters = empty_clusters
    predictions_by_budget = {}

    sampling_time = 0.0
    propagation_time = 0.0
    classification_time = 0.0

    max_steps = min(budget, n_rows)

    for step in range(1, max_steps + 1):
        t_sample = perf_counter()
        k = len(labeled_rows) + 2
        clusters = get_clusters(hierarchies, k) if need_clusters else empty_clusters
        probabilities = compute_sampling_probabilities(
            clusters,
            labeled_rows,
            n_rows,
            method=sampling_method,
        )
        chosen_row = sample_row(probabilities, rng)
        if chosen_row is None:
            sampling_time += perf_counter() - t_sample
            break

        last_clusters = clusters
        labeled_rows.append(chosen_row)
        direct_labels.update(label_row(chosen_row, n_columns, actual_errors))
        sampling_time += perf_counter() - t_sample

        is_final_step = step == max_steps
        if is_final_step or step in checkpoint_set:
            t_prop = perf_counter()
            if use_propagation:
                training_labels = propagate_labels(
                    last_clusters,
                    direct_labels,
                    n_rows,
                    n_columns,
                    method=propagation_method,
                )
            else:
                training_labels = dict(direct_labels)
            prop_elapsed = perf_counter() - t_prop

            t_clf = perf_counter()
            step_preds = classify_dataset(
                column_features,
                training_labels,
                direct_labels=direct_labels,
                random_state=seed,
            )
            clf_elapsed = perf_counter() - t_clf

            predictions_by_budget[step] = step_preds
            if is_final_step:
                propagation_time = prop_elapsed
                classification_time = clf_elapsed

    final_budget = len(labeled_rows)
    final_predictions = predictions_by_budget[final_budget]

    feature_time = state["timings"]["feature_time"]
    hierarchy_time = state["timings"]["hierarchy_time"]
    timings = {
        "feature_time": feature_time,
        "hierarchy_time": hierarchy_time,
        "sampling_time": sampling_time,
        "propagation_time": propagation_time,
        "classification_time": classification_time,
        "total_time": (
            feature_time
            + hierarchy_time
            + sampling_time
            + propagation_time
            + classification_time
        ),
    }

    return {
        "predicted_errors": final_predictions,
        "predictions_by_budget": predictions_by_budget,
        "labeled_rows": labeled_rows,
        "skipped_columns": state["skipped_columns"],
        "timings": timings,
    }