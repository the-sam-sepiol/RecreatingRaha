from __future__ import annotations
"""Evaluation module for the Raha project."""

"""Benchmark runner, metrics, tables, and charts for Raha vs. dBoost."""

import argparse
import csv
import importlib
import math
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dboost_project.dataset import Dataset as DBoostDataset
from dboost_project.detect import DetectionConfig, detect_dataset
from raha_project.dataset import load_dataset
from raha_project.pipeline import prepare_pipeline_state, run_raha

DEFAULT_DATASETS = ("hospital", "flights", "beers")

# Table 8 configurations from the SIGMOD '19 Raha paper.
DBOOST_CONFIGS = {
    "hospital": DetectionConfig(model="histogram", peak_threshold=0.9, outlier_threshold=0.1),
    "flights": DetectionConfig(model="gaussian", gaussian_tolerance=1.3),
    "beers": DetectionConfig(model="histogram", peak_threshold=0.9, outlier_threshold=0.3),
}

CLEAN_COLUMN_ALIASES = {
    "hospital": {
        "ProviderNumber": "provider_number",
        "HospitalName": "name",
        "Address1": "address_1",
        "Address2": "address_2",
        "Address3": "address_3",
        "City": "city",
        "State": "state",
        "ZipCode": "zip",
        "CountyName": "county",
        "PhoneNumber": "phone",
        "HospitalType": "type",
        "HospitalOwner": "owner",
        "EmergencyService": "emergency_service",
        "Condition": "condition",
        "MeasureCode": "measure_code",
        "MeasureName": "measure_name",
        "Score": "score",
        "Sample": "sample",
        "Stateavg": "state_average",
    },
}

# Published reference numbers (Precision, Recall, F1) for Table 1 comparison.
REFERENCE_RESULTS = {
    "Paper Raha (Table 5)": {
        "hospital": (0.94, 0.59, 0.72),
        "flights": (0.82, 0.81, 0.81),
        "beers": (0.99, 0.99, 0.99),
    },
    "Repro Raha (Fig 1)": {
        "hospital": (0.81, 0.63, 0.70),
        "flights": (0.79, 0.88, 0.83),
        "beers": (0.99, 1.00, 0.99),
    },
    "Paper dBoost (Table 5)": {
        "hospital": (0.54, 0.45, 0.49),
        "flights": (0.78, 0.57, 0.66),
        "beers": (0.54, 0.56, 0.55),
    },
    "Repro dBoost (Fig 1)": {
        "hospital": (0.41, 0.32, 0.36),
        "flights": (0.76, 0.58, 0.65),
        "beers": (0.59, 1.00, 0.75),
    },
}


def compute_metrics(predicted_errors, actual_errors):
    """Compute cell-level Precision, Recall, F1, and confusion counts."""
    pred = set(predicted_errors)
    actual = set(actual_errors)
    tp = len(pred & actual)
    fp = len(pred - actual)
    fn = len(actual - pred)

    if len(pred) == 0:
        precision = 1.0 if len(actual) == 0 else 0.0
    else:
        precision = tp / len(pred)

    if len(actual) == 0:
        recall = 1.0 if len(pred) == 0 else 0.0
    else:
        recall = tp / len(actual)

    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _infer_column_conversion(values):
    """Convert a full column to int, finite float, or str without dropping rows."""
    try:
        converted = [int(v) for v in values]
        return int, converted
    except ValueError:
        pass

    try:
        converted = []
        for v in values:
            parsed = float(v)
            if not math.isfinite(parsed):
                raise ValueError("non-finite float")
            converted.append(parsed)
        return float, converted
    except ValueError:
        pass

    return str, [str(v) for v in values]


def dataframe_to_dboost_dataset(dirty_df):
    """Convert Ethan's pandas DataFrame into Ian's dBoost Dataset with exact row alignment."""
    n_rows, n_cols = dirty_df.shape
    col_types = []
    converted_cols = []
    for col_idx in range(n_cols):
        raw_col = [dirty_df.iat[row_idx, col_idx] for row_idx in range(n_rows)]
        col_type, converted = _infer_column_conversion(raw_col)
        col_types.append(col_type)
        converted_cols.append(converted)

    rows = [
        tuple(converted_cols[col_idx][row_idx] for col_idx in range(n_cols))
        for row_idx in range(n_rows)
    ]
    return DBoostDataset.from_rows(rows, tuple(col_types))


def run_dboost_baseline(dataset, config=None):
    """Run Ian's dBoost implementation on an already-loaded dataset dict."""
    if config is None:
        config = DBOOST_CONFIGS.get(dataset["name"].lower(), DetectionConfig())

    t0 = perf_counter()
    db_dataset = dataframe_to_dboost_dataset(dataset["dirty"])
    report = detect_dataset(db_dataset, config, source=dataset["name"])
    predicted_errors = set(report.flagged_cells)
    runtime = perf_counter() - t0

    return {
        "predicted_errors": predicted_errors,
        "runtime": runtime,
        "config": config,
    }


def infer_strategy_family(strategy):
    """Identify a strategy's detector family (OD, PVD, RVD) for ablation studies."""
    for key in ("family", "group", "detector_family", "category"):
        val = strategy.get(key)
        if isinstance(val, str) and val.strip():
            upper = val.strip().upper()
            if upper in ("OD", "OUTLIER", "OUTLIER_DETECTION"):
                return "OD"
            if upper in ("PVD", "PATTERN", "PATTERN_VIOLATION"):
                return "PVD"
            if upper in ("RVD", "RULE", "RULE_VIOLATION", "FD"):
                return "RVD"
            return upper

    sid = str(strategy.get("strategy_id", "")).lower()
    if any(tok in sid for tok in ("od_", "outlier", "hist", "gauss", "dboost")):
        return "OD"
    if any(tok in sid for tok in ("pvd_", "pattern", "char", "regex", "missing")):
        return "PVD"
    if any(tok in sid for tok in ("rvd_", "rule", "fd_", "_fd", "->")):
        return "RVD"
    return "OTHER"


def load_detector_runner():
    """Discover the strategy generator in raha_project.detectors once implemented."""
    try:
        module = importlib.import_module("raha_project.detectors")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "src/raha_project/detectors.py is not present yet. "
            "Run with --dboost-only to test the dBoost baseline now."
        ) from exc

    for candidate in (
        "run_detectors",
        "generate_strategies",
        "build_strategies",
        "run_all_detectors",
        "detect_strategies",
    ):
        fn = getattr(module, candidate, None)
        if callable(fn):
            return fn

    raise RuntimeError(
        "Found raha_project.detectors, but none of the expected entrypoints "
        "(run_detectors / generate_strategies / build_strategies). "
        "Update load_detector_runner() in evaluation.py with Ethan's function name."
    )


def call_detectors(detector_fn, dataset):
    """Call Ethan's detector runner, supporting either dataset dict or dirty DataFrame."""
    try:
        return detector_fn(dataset)
    except (TypeError, KeyError, AttributeError):
        return detector_fn(dataset["dirty"])


def _load_benchmark_datasets(data_dir, dataset_names):
    loaded = {}
    data_root = Path(data_dir)
    for name in dataset_names:
        ds_dir = data_root / name
        dirty_path = ds_dir / "dirty.csv"
        clean_path = ds_dir / "clean.csv"
        if not dirty_path.exists() or not clean_path.exists():
            raise FileNotFoundError(
                f"Expected {dirty_path} and {clean_path}. "
                "Download dirty.csv and clean.csv from BigDaMa/raha/datasets/."
            )
        dataset, actual_errors = load_dataset(
            name,
            str(dirty_path),
            str(clean_path),
            clean_column_aliases=CLEAN_COLUMN_ALIASES.get(name.lower()),
        )
        loaded[name] = (dataset, actual_errors)
    return loaded
    # return loaded
    # return loaded


def _mean_metrics(metrics_list):
    return {
        "precision": float(np.mean([m["precision"] for m in metrics_list])),
        "recall": float(np.mean([m["recall"] for m in metrics_list])),
        "f1": float(np.mean([m["f1"] for m in metrics_list])),
        "f1_std": float(np.std([m["f1"] for m in metrics_list])),
    }


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_table(title, headers, rows):
    print(f"\n=== {title} ===")
    widths = [
        max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h))
        for i, h in enumerate(headers)
    ]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def evaluate_main_and_budget(
    datasets_map,
    strategies_by_dataset,
    *,
    budget=20,
    n_runs=10,
    base_seed=42,
    output_dir=Path("results"),
):
    """Experiment 1: Raha vs. dBoost vs. Paper + 1..budget sampling convergence."""
    budgets = list(range(1, budget + 1))
    summary = {}
    curves = {}

    for name, (dataset, actual_errors) in datasets_map.items():
        dboost_out = run_dboost_baseline(dataset)
        dboost_metrics = compute_metrics(dboost_out["predicted_errors"], actual_errors)

        if strategies_by_dataset is None:
            summary[name] = {"dboost": dboost_metrics, "dboost_time": dboost_out["runtime"]}
            continue

        strategies = strategies_by_dataset[name]
        state = prepare_pipeline_state((dataset["n_rows"], dataset["n_columns"]), strategies)

        cluster_by_b = {b: [] for b in budgets}
        random_by_b = {b: [] for b in budgets}

        for run_idx in range(n_runs):
            seed = base_seed + run_idx * 100
            c_res = run_raha(
                dataset,
                actual_errors,
                prepared_state=state,
                budget=budget,
                sampling_method="cluster",
                seed=seed,
                record_budgets=budgets,
            )
            r_res = run_raha(
                dataset,
                actual_errors,
                prepared_state=state,
                budget=budget,
                sampling_method="random",
                seed=seed,
                record_budgets=budgets,
            )
            for b in budgets:
                if b in c_res["predictions_by_budget"]:
                    cluster_by_b[b].append(
                        compute_metrics(c_res["predictions_by_budget"][b], actual_errors)
                    )
                if b in r_res["predictions_by_budget"]:
                    random_by_b[b].append(
                        compute_metrics(r_res["predictions_by_budget"][b], actual_errors)
                    )

        final_b = min(budget, dataset["n_rows"])
        summary[name] = {
            "raha": _mean_metrics(cluster_by_b[final_b]),
            "random": _mean_metrics(random_by_b[final_b]),
            "dboost": dboost_metrics,
            "dboost_time": dboost_out["runtime"],
            "skipped_columns": state["skipped_columns"],
        }
        curves[name] = {
            "budgets": [b for b in budgets if cluster_by_b[b]],
            "raha_f1": [float(np.mean([m["f1"] for m in cluster_by_b[b]])) for b in budgets if cluster_by_b[b]],
            "random_f1": [float(np.mean([m["f1"] for m in random_by_b[b]])) for b in budgets if random_by_b[b]],
            "dboost_f1": dboost_metrics["f1"],
        }

    # Build Table 1 CSV and stdout summary.
    ds_names = list(datasets_map)
    csv_rows = []
    print_rows = []

    def _fmt_prf(p, r, f1):
        return f"{p:.2f} / {r:.2f} / {f1:.2f}"

    if strategies_by_dataset is not None:
        for label, key in (("Our Raha (Cluster)", "raha"), ("Our Raha (Random)", "random")):
            row_dict = {"Approach": label}
            p_row = [label]
            for name in ds_names:
                m = summary[name][key]
                row_dict[f"{name}_P"] = f"{m['precision']:.4f}"
                row_dict[f"{name}_R"] = f"{m['recall']:.4f}"
                row_dict[f"{name}_F1"] = f"{m['f1']:.4f}"
                p_row.append(_fmt_prf(m["precision"], m["recall"], m["f1"]))
            csv_rows.append(row_dict)
            print_rows.append(p_row)

    dboost_dict = {"Approach": "Our dBoost"}
    dboost_prow = ["Our dBoost"]
    for name in ds_names:
        m = summary[name]["dboost"]
        dboost_dict[f"{name}_P"] = f"{m['precision']:.4f}"
        dboost_dict[f"{name}_R"] = f"{m['recall']:.4f}"
        dboost_dict[f"{name}_F1"] = f"{m['f1']:.4f}"
        dboost_prow.append(_fmt_prf(m["precision"], m["recall"], m["f1"]))
    csv_rows.append(dboost_dict)
    print_rows.append(dboost_prow)

    for ref_label, ref_map in REFERENCE_RESULTS.items():
        if not any(name in ref_map for name in ds_names):
            continue
        row_dict = {"Approach": ref_label}
        p_row = [ref_label]
        for name in ds_names:
            if name in ref_map:
                p, r, f1 = ref_map[name]
                row_dict[f"{name}_P"] = f"{p:.4f}"
                row_dict[f"{name}_R"] = f"{r:.4f}"
                row_dict[f"{name}_F1"] = f"{f1:.4f}"
                p_row.append(_fmt_prf(p, r, f1))
            else:
                row_dict[f"{name}_P"] = row_dict[f"{name}_R"] = row_dict[f"{name}_F1"] = ""
                p_row.append("N/A")
        csv_rows.append(row_dict)
        print_rows.append(p_row)

    fieldnames = ["Approach"] + [
        f"{name}_{metric}" for name in ds_names for metric in ("P", "R", "F1")
    ]
    _write_csv(Path(output_dir) / "table1_main_comparison.csv", fieldnames, csv_rows)
    _print_table(
        f"Table 1: Main Effectiveness Comparison (budget={budget}, runs={n_runs})",
        ["Approach"] + [f"{name} (P/R/F1)" for name in ds_names],
        print_rows,
    )

    # Diagnostic warning if Ethan's clustering.py skipped columns.
    if strategies_by_dataset is not None:
        for name in ds_names:
            skipped = summary[name]["skipped_columns"]
            if skipped:
                print(
                    f"[WARNING] {name}: {len(skipped)}/{datasets_map[name][0]['n_columns']} "
                    f"columns skipped in clustering: {skipped}"
                )

        # Save Chart 1: 3-panel sampling & budget curve.
        fig, axes = plt.subplots(1, len(ds_names), figsize=(5 * len(ds_names), 4), sharey=True)
        if len(ds_names) == 1:
            axes = [axes]
        for ax, name in zip(axes, ds_names):
            c = curves[name]
            ax.plot(c["budgets"], c["raha_f1"], marker="o", linewidth=2, label="Raha (Cluster)")
            ax.plot(
                c["budgets"],
                c["random_f1"],
                marker="s",
                linewidth=1.8,
                linestyle="--",
                label="Uniform Random",
            )
            ax.axhline(
                c["dboost_f1"],
                color="tab:red",
                linestyle=":",
                linewidth=2,
                label=f"dBoost ({c['dboost_f1']:.2f})",
            )
            ax.set_title(name.capitalize())
            ax.set_xlabel("Labeled Tuples")
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower right", fontsize=8)
        axes[0].set_ylabel("Cell-Level F1 Score")
        fig.suptitle(f"Labeling Budget & Sampling Convergence (mean of {n_runs} runs)")
        fig.tight_layout()
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(output_dir) / "chart1_budget_sampling.png", dpi=180)
        plt.close(fig)

    return summary, curves


def evaluate_feature_ablation(
    datasets_map,
    strategies_by_dataset,
    *,
    budget=20,
    n_runs=10,
    base_seed=42,
    output_dir=Path("results"),
):
    """Experiment 2: Drop one detector family at a time (All, All - OD, All - PVD, All - RVD)."""
    families_present = []
    for strategies in strategies_by_dataset.values():
        for s in strategies:
            fam = infer_strategy_family(s)
            if fam != "OTHER" and fam not in families_present:
                families_present.append(fam)

    ordered_families = [f for f in ("OD", "PVD", "RVD") if f in families_present]
    ordered_families += [f for f in families_present if f not in ordered_families]
    variants = ["All"] + [f"All - {fam}" for fam in ordered_families]

    ds_names = list(datasets_map)
    results = {v: {} for v in variants}

    for name, (dataset, actual_errors) in datasets_map.items():
        all_strategies = strategies_by_dataset[name]
        for variant in variants:
            if variant == "All":
                subset = all_strategies
            else:
                drop_fam = variant.replace("All - ", "")
                subset = [s for s in all_strategies if infer_strategy_family(s) != drop_fam]

            if not subset:
                results[variant][name] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "f1_std": 0.0}
                continue

            state = prepare_pipeline_state((dataset["n_rows"], dataset["n_columns"]), subset)
            run_metrics = []
            for run_idx in range(n_runs):
                res = run_raha(
                    dataset,
                    actual_errors,
                    prepared_state=state,
                    budget=budget,
                    sampling_method="cluster",
                    seed=base_seed + run_idx * 100,
                )
                run_metrics.append(compute_metrics(res["predicted_errors"], actual_errors))
            results[variant][name] = _mean_metrics(run_metrics)

    csv_rows = []
    print_rows = []
    for variant in variants:
        r_dict = {"Variant": variant}
        p_row = [variant]
        for name in ds_names:
            m = results[variant][name]
            r_dict[f"{name}_P"] = f"{m['precision']:.4f}"
            r_dict[f"{name}_R"] = f"{m['recall']:.4f}"
            r_dict[f"{name}_F1"] = f"{m['f1']:.4f}"
            p_row.append(f"{m['precision']:.2f} / {m['recall']:.2f} / {m['f1']:.2f}")
        csv_rows.append(r_dict)
        print_rows.append(p_row)

    fieldnames = ["Variant"] + [
        f"{name}_{metric}" for name in ds_names for metric in ("P", "R", "F1")
    ]
    _write_csv(Path(output_dir) / "table2_feature_ablation.csv", fieldnames, csv_rows)
    _print_table(
        f"Table 2: Detector Family Ablation (budget={budget}, runs={n_runs})",
        ["Variant"] + [f"{name} (P/R/F1)" for name in ds_names],
        print_rows,
    )

    # Save Chart 2: Grouped bar chart.
    x = np.arange(len(ds_names))
    width = 0.8 / max(len(variants), 1)
    fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(ds_names)), 4.5))
    for idx, variant in enumerate(variants):
        offset = (idx - (len(variants) - 1) / 2.0) * width
        vals = [results[variant][name]["f1"] for name in ds_names]
        ax.bar(x + offset, vals, width, label=variant)
    ax.set_xticks(x)
    ax.set_xticklabels([name.capitalize() for name in ds_names])
    ax.set_ylabel("Cell-Level F1 Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Detector Family Ablation (budget={budget}, mean of {n_runs} runs)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(output_dir) / "chart2_feature_ablation.png", dpi=180)
    plt.close(fig)

    return results


def evaluate_runtime(
    datasets_map,
    detector_fn,
    *,
    budget=20,
    seed=42,
    output_dir=Path("results"),
):
    """Experiment 3: Uncached stage-by-stage runtime profiling (Raha vs. dBoost)."""
    ds_names = list(datasets_map)
    timings_by_ds = {}
    csv_rows = []
    print_rows = []

    for name, (dataset, actual_errors) in datasets_map.items():
        dboost_out = run_dboost_baseline(dataset)

        t_det = perf_counter()
        strategies = call_detectors(detector_fn, dataset)
        detector_time = perf_counter() - t_det

        raha_out = run_raha(
            dataset,
            actual_errors,
            strategy_results=strategies,
            budget=budget,
            sampling_method="cluster",
            seed=seed,
        )
        t = raha_out["timings"]
        extract_s = detector_time + t["feature_time"]
        cluster_sample_s = t["hierarchy_time"] + t["sampling_time"]
        prop_clf_s = t["propagation_time"] + t["classification_time"]
        raha_total_s = extract_s + cluster_sample_s + prop_clf_s
        dboost_s = dboost_out["runtime"]

        timings_by_ds[name] = {
            "detector_and_features_s": extract_s,
            "clustering_and_sampling_s": cluster_sample_s,
            "propagation_and_classification_s": prop_clf_s,
            "raha_total_s": raha_total_s,
            "dboost_total_s": dboost_s,
        }
        csv_rows.append(
            {
                "Dataset": name,
                "Detector_Features_s": f"{extract_s:.4f}",
                "Clustering_Sampling_s": f"{cluster_sample_s:.4f}",
                "Prop_Classification_s": f"{prop_clf_s:.4f}",
                "Raha_Total_s": f"{raha_total_s:.4f}",
                "dBoost_Total_s": f"{dboost_s:.4f}",
            }
        )
        print_rows.append(
            [
                name,
                f"{extract_s:.2f}s",
                f"{cluster_sample_s:.2f}s",
                f"{prop_clf_s:.2f}s",
                f"{raha_total_s:.2f}s",
                f"{dboost_s:.2f}s",
            ]
        )

    _write_csv(
        Path(output_dir) / "table3_runtime_breakdown.csv",
        [
            "Dataset",
            "Detector_Features_s",
            "Clustering_Sampling_s",
            "Prop_Classification_s",
            "Raha_Total_s",
            "dBoost_Total_s",
        ],
        csv_rows,
    )
    _print_table(
        f"Table 3: Stage-by-Stage Runtime Profiling (uncached, budget={budget})",
        ["Dataset", "Detect+Feat", "Cluster+Sample", "Prop+GBDT", "Raha Total", "dBoost Total"],
        print_rows,
    )

    # Save Chart 3: Stacked Raha stages vs. dBoost bar chart.
    x = np.arange(len(ds_names))
    width = 0.35
    s1 = np.array([timings_by_ds[n]["detector_and_features_s"] for n in ds_names])
    s2 = np.array([timings_by_ds[n]["clustering_and_sampling_s"] for n in ds_names])
    s3 = np.array([timings_by_ds[n]["propagation_and_classification_s"] for n in ds_names])
    db = np.array([timings_by_ds[n]["dboost_total_s"] for n in ds_names])

    fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(ds_names)), 4.5))
    ax.bar(x - width / 2, s1, width, label="Raha: Detectors + Features")
    ax.bar(x - width / 2, s2, width, bottom=s1, label="Raha: Clustering + Sampling")
    ax.bar(x - width / 2, s3, width, bottom=s1 + s2, label="Raha: Propagation + GBDT")
    ax.bar(x + width / 2, db, width, label="dBoost Total", color="tab:red")
    ax.set_xticks(x)
    ax.set_xticklabels([n.capitalize() for n in ds_names])
    ax.set_ylabel("Wall-Clock Runtime (seconds)")
    ax.set_title("Stage-by-Stage Runtime Breakdown: Raha vs. dBoost")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(output_dir) / "chart3_runtime_breakdown.png", dpi=180)
    plt.close(fig)

    return timings_by_ds


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run Raha vs. dBoost benchmark experiments.")
    parser.add_argument(
        "--exp",
        choices=("main", "ablation", "runtime", "all"),
        default="all",
        help="Experiment to run (default: all).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Dataset folder names under --data-dir (default: hospital flights beers).",
    )
    parser.add_argument(
        "--data-dir",
        default="datasets",
        help="Root directory containing <dataset>/dirty.csv and clean.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to write CSV tables and PNG charts.",
    )
    parser.add_argument("--budget", type=int, default=20, help="Labeling budget (default: 20).")
    parser.add_argument("--runs", type=int, default=10, help="Number of trials (default: 10).")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Shortcut for --runs 1 (mirrors Raha reproducibility fast mode).",
    )
    parser.add_argument(
        "--dboost-only",
        action="store_true",
        help="Evaluate only Ian's dBoost baseline (no detectors.py required).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    args = parser.parse_args(argv)

    n_runs = 1 if args.fast else args.runs
    output_dir = Path(args.output_dir)
    datasets_map = _load_benchmark_datasets(args.data_dir, args.datasets)

    if args.dboost_only:
        evaluate_main_and_budget(
            datasets_map,
            strategies_by_dataset=None,
            budget=args.budget,
            n_runs=n_runs,
            base_seed=args.seed,
            output_dir=output_dir,
        )
        return

    detector_fn = load_detector_runner()

    # Cache detector outputs once for effectiveness experiments (main + ablation).
    strategies_by_dataset = None
    if args.exp in ("main", "ablation", "all"):
        strategies_by_dataset = {}
        for name, (dataset, _) in datasets_map.items():
            t0 = perf_counter()
            strategies_by_dataset[name] = call_detectors(detector_fn, dataset)
            print(
                f"Generated {len(strategies_by_dataset[name])} strategies for {name} "
                f"in {perf_counter() - t0:.2f}s"
            )

    if args.exp in ("main", "all"):
        evaluate_main_and_budget(
            datasets_map,
            strategies_by_dataset,
            budget=args.budget,
            n_runs=n_runs,
            base_seed=args.seed,
            output_dir=output_dir,
        )

    if args.exp in ("ablation", "all"):
        evaluate_feature_ablation(
            datasets_map,
            strategies_by_dataset,
            budget=args.budget,
            n_runs=n_runs,
            base_seed=args.seed,
            output_dir=output_dir,
        )

    if args.exp in ("runtime", "all"):
        evaluate_runtime(
            datasets_map,
            detector_fn,
            budget=args.budget,
            seed=args.seed,
            output_dir=output_dir,
        )


if __name__ == "__main__":
    main()