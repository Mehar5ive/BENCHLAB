
"""
BenchLab — Intelligent, Resource-Aware Model Ranking

Ranks successful model runs using normalized predictive and
computational metrics, and identifies Pareto-optimal models.

The ranking is decision support, not a universal measure of model quality.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. Metric definitions
# ---------------------------------------------------------------------

# Canonical metric name: (direction, possible column names)
# direction = "higher" means larger values are better.
# direction = "lower" means smaller values are better.

METRIC_ALIASES = {
    "Accuracy": (
        "higher",
        ["Accuracy", "accuracy"],
    ),
    "F1 Score": (
        "higher",
        ["F1 Score", "f1_score", "F1"],
    ),
    "ROC-AUC": (
        "higher",
        ["ROC-AUC", "ROC AUC", "roc_auc", "AUC"],
    ),
    "R2 Score": (
        "higher",
        ["R2 Score", "R² Score", "R2", "r2"],
    ),
    "MAE": (
        "lower",
        ["MAE", "mae", "Mean Absolute Error"],
    ),
    "RMSE": (
        "lower",
        ["RMSE", "rmse", "Root Mean Squared Error"],
    ),
    "Training Time (s)": (
        "lower",
        [
            "training_time_seconds",
            "Training Time (s)",
            "Training Time (seconds)",
            "Training Time",
        ],
    ),
    "Inference per Sample (ms)": (
        "lower",
        [
            "inference_per_sample_ms",
            "Inference per Sample (ms)",
            "Inference Time per Sample (ms)",
            "Inference Time (ms/sample)",
        ],
    ),
    "Model Size (MB)": (
        "lower",
        [
            "model_size_mb",
            "Model Size (MB)",
            "Model Size",
        ],
    ),
}


# Balanced defaults: predictive performance = 50%;
# computational efficiency = 50%.

DEFAULT_WEIGHTS = {
    "classification": {
        "Accuracy": 0.10,
        "F1 Score": 0.25,
        "ROC-AUC": 0.15,
        "Training Time (s)": 0.15,
        "Inference per Sample (ms)": 0.20,
        "Model Size (MB)": 0.15,
    },
    "regression": {
        "R2 Score": 0.25,
        "MAE": 0.15,
        "RMSE": 0.10,
        "Training Time (s)": 0.15,
        "Inference per Sample (ms)": 0.20,
        "Model Size (MB)": 0.15,
    },
}


# ---------------------------------------------------------------------
# 2. Resolve metric names from benchmark results
# ---------------------------------------------------------------------

def resolve_metric_columns(results_df):
    """
    Map canonical metric names to the actual columns in results_df.

    This allows the ranking module to work with either snake_case
    or display-friendly column names.
    """
    resolved = {}

    for canonical_name, (_, aliases) in METRIC_ALIASES.items():
        for alias in aliases:
            if alias in results_df.columns:
                resolved[canonical_name] = alias
                break

    return resolved


# ---------------------------------------------------------------------
# 3. Normalize metrics to a common 0–1 scale
# ---------------------------------------------------------------------

def normalize_metrics(results_df, task_type, weights=None):
    """
    Normalize available metrics so that larger normalized values
    always indicate better performance.

    Returns:
        normalized_df: Copy of results_df with normalized metric columns.
        active_weights: Weights for metrics that are available.
        resolved_columns: Mapping of canonical names to source columns.
    """
    task_type = task_type.lower()

    if task_type not in DEFAULT_WEIGHTS:
        raise ValueError(
            "task_type must be either 'classification' or 'regression'."
        )

    if weights is None:
        weights = DEFAULT_WEIGHTS[task_type].copy()

    normalized_df = results_df.copy()
    resolved_columns = resolve_metric_columns(results_df)

    active_weights = {}

    for metric_name, weight in weights.items():
        if metric_name not in METRIC_ALIASES:
            continue

        if metric_name not in resolved_columns:
            continue

        if weight <= 0:
            continue

        source_column = resolved_columns[metric_name]

        values = pd.to_numeric(
            results_df[source_column],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        valid_values = values.dropna()

        # No usable values: exclude this metric.
        if valid_values.empty:
            continue

        direction = METRIC_ALIASES[metric_name][0]

        minimum = valid_values.min()
        maximum = valid_values.max()

        # Constant metric: neutral score for all available rows.
        if np.isclose(minimum, maximum):
            normalized_values = pd.Series(
                np.where(values.notna(), 0.5, np.nan),
                index=values.index,
                dtype=float
            )
        elif direction == "higher":
            normalized_values = (values - minimum) / (maximum - minimum)
        else:
            normalized_values = (maximum - values) / (maximum - minimum)

        normalized_df[f"{metric_name} Score"] = normalized_values
        active_weights[metric_name] = float(weight)

    if not active_weights:
        raise ValueError(
            "No usable ranking metrics were found. "
            "Check the benchmark result columns."
        )

    return normalized_df, active_weights, resolved_columns


# ---------------------------------------------------------------------
# 4. Calculate weighted overall scores
# ---------------------------------------------------------------------

def calculate_weighted_scores(normalized_df, active_weights):
    """
    Calculate a weighted score for each model.

    If a model is missing a metric, its remaining available metric
    weights are re-normalized for that model.
    """
    scores = []

    total_configured_weight = sum(active_weights.values())

    for _, row in normalized_df.iterrows():
        weighted_sum = 0.0
        available_weight = 0.0

        for metric_name, weight in active_weights.items():
            score_column = f"{metric_name} Score"
            value = row.get(score_column, np.nan)

            if pd.notna(value):
                weighted_sum += float(value) * weight
                available_weight += weight

        if available_weight == 0:
            scores.append(np.nan)
        else:
            scores.append(weighted_sum / available_weight)

    result = normalized_df.copy()
    result["Overall Score"] = scores

    return result


# ---------------------------------------------------------------------
# 5. Identify the Pareto frontier
# ---------------------------------------------------------------------

def identify_pareto_frontier(
    normalized_df,
    active_weights,
    tolerance=1e-12
):
    """
    Identify non-dominated models.

    All normalized objectives are maximized.

    Model A dominates Model B when:
      1. A is at least as good as B on every objective.
      2. A is strictly better on at least one objective.

    Models missing any active objective are not classified as
    Pareto-optimal because a complete comparison cannot be made.
    """
    score_columns = [
        f"{metric_name} Score"
        for metric_name in active_weights
    ]

    objective_data = normalized_df[score_columns].copy()

    complete_mask = objective_data.notna().all(axis=1)
    complete_data = objective_data.loc[complete_mask]

    pareto_flags = pd.Series(
        False,
        index=normalized_df.index,
        dtype=bool
    )

    values = complete_data.to_numpy(dtype=float)
    indexes = complete_data.index.tolist()

    for i in range(len(values)):
        current = values[i]
        dominated = False

        for j in range(len(values)):
            if i == j:
                continue

            other = values[j]

            at_least_as_good = np.all(
                other >= current - tolerance
            )

            strictly_better = np.any(
                other > current + tolerance
            )

            if at_least_as_good and strictly_better:
                dominated = True
                break

        pareto_flags.loc[indexes[i]] = not dominated

    return pareto_flags


# ---------------------------------------------------------------------
# 6. Main ranking function
# ---------------------------------------------------------------------

def rank_models(results_df, task_type, weights=None):
    """
    Rank successful benchmark runs.

    Parameters:
        results_df: DataFrame returned by run_benchmark().
        task_type: 'classification' or 'regression'.
        weights: Optional dictionary of metric weights.

    Returns:
        Ranked DataFrame with:
          - normalized metric scores
          - Overall Score
          - Rank
          - Pareto Optimal
    """
    if results_df is None or results_df.empty:
        raise ValueError("No benchmark results were supplied.")

    if "Model" not in results_df.columns:
        raise ValueError("Benchmark results must contain a 'Model' column.")

    # Exclude failed runs.
    successful_df = results_df.copy()

    if "Status" in successful_df.columns:
        successful_df = successful_df[
            successful_df["Status"].astype(str).str.lower() == "success"
        ]

    if successful_df.empty:
        raise ValueError("There are no successful models to rank.")

    normalized_df, active_weights, resolved_columns = normalize_metrics(
        successful_df,
        task_type,
        weights
    )

    ranked_df = calculate_weighted_scores(
        normalized_df,
        active_weights
    )

    ranked_df["Pareto Optimal"] = identify_pareto_frontier(
        ranked_df,
        active_weights
    )

    ranked_df = ranked_df.dropna(subset=["Overall Score"])

    ranked_df = ranked_df.sort_values(
        by="Overall Score",
        ascending=False
    ).reset_index(drop=True)

    ranked_df["Rank"] = np.arange(1, len(ranked_df) + 1)

    # Keep useful metadata for the Streamlit interface.
    ranked_df.attrs["active_weights"] = active_weights
    ranked_df.attrs["resolved_columns"] = resolved_columns
    ranked_df.attrs["task_type"] = task_type.lower()

    return ranked_df

    