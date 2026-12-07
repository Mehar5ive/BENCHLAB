import streamlit as st
import pandas as pd
import json
import sklearn
import psutil

from core.preprocessing import prepare_dataset
from benchmarking.ranking import rank_models, DEFAULT_WEIGHTS

from core.data_loader import (
    load_dataset,
    load_kaggle_dataset,
    profile_dataset,
    get_column_summary
)

from benchmarking.benchmark_runner import run_benchmark
from benchmarking.model_registry import get_models

from benchmarking.experiment_tracker import (
    initialize_database,
    save_experiment,
    get_experiment_history,
    get_experiment_results,
    get_reproducibility_report
)
from benchmarking.reproducibility import (
    generate_reproducibility_report
)
# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="BenchLab | ML Benchmarking Platform",
    page_icon="🧪",
    layout="wide"
)

initialize_database()

st.title("BenchLab")
st.caption(
    "A Reproducible and Resource-Aware Machine Learning "
    "Experiment Benchmarking Platform"
)

st.write(
    "Evaluate machine learning models using predictive "
    "performance, computational cost and reproducible "
    "experiment tracking."
)


# ==================================================
# 2. SESSION STATE INITIALIZATION
# ==================================================

if "uploaded_dataset" not in st.session_state:
    st.session_state["uploaded_dataset"] = None

if "dataset_name" not in st.session_state:
    st.session_state["dataset_name"] = None


def clear_previous_results():
    """Clear results when a different dataset is loaded."""

    keys_to_clear = [
        "preprocessing_results",
        "preprocessing_config",
        "benchmark_results",
        "trained_models",
        "last_experiment_id"
    ]

    for key in keys_to_clear:
        st.session_state.pop(key, None)


def set_dataset(df, name):
    """Store a newly loaded dataset and reset dependent results."""

    clear_previous_results()

    st.session_state["uploaded_dataset"] = df
    st.session_state["dataset_name"] = name


# ==================================================
# 3. DATASET LOADING
# ==================================================

st.sidebar.header("Dataset Configuration")

dataset_source = st.sidebar.radio(
    "Choose Dataset Source",
    ["Upload CSV", "Download from Kaggle"]
)

if dataset_source == "Upload CSV":

    uploaded_file = st.sidebar.file_uploader(
        "Upload your dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        if (
            st.session_state["dataset_name"] != uploaded_file.name
            or st.session_state["uploaded_dataset"] is None
        ):

            try:

                df = load_dataset(uploaded_file)

                set_dataset(df, uploaded_file.name)

                st.sidebar.success("Dataset uploaded successfully!")

            except Exception as e:

                st.sidebar.error(
                    f"Unable to load dataset: {e}"
                )

elif dataset_source == "Download from Kaggle":

    st.sidebar.write(
        "Load the Breast Cancer Wisconsin dataset "
        "from Kaggle."
    )

    if st.sidebar.button("Load Kaggle Dataset"):

        try:

            with st.spinner("Loading Kaggle dataset..."):

                df = load_kaggle_dataset()

                set_dataset(
                    df,
                    "Breast Cancer Wisconsin Dataset"
                )

            st.sidebar.success(
                "Kaggle dataset loaded successfully!"
            )

        except Exception as e:

            st.sidebar.error(
                f"Unable to load Kaggle dataset: {e}"
            )


# ==================================================
# 4. DATASET OVERVIEW AND PROFILING
# ==================================================

st.divider()

st.header("1. Dataset Overview")

df = st.session_state["uploaded_dataset"]

if df is None:

    st.info(
        "Upload a CSV dataset or load the Kaggle dataset "
        "to begin using BenchLab."
    )

else:

    st.subheader(
        f"Dataset: {st.session_state['dataset_name']}"
    )

    profile = profile_dataset(df)

    # ----------------------------------------------
    # DATASET METRICS
    # ----------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Rows",
        profile["rows"]
    )

    col2.metric(
        "Total Columns",
        profile["columns"]
    )

    col3.metric(
        "Missing Values",
        profile["missing_values"]
    )

    col4.metric(
        "Duplicate Rows",
        profile["duplicate_rows"]
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # FEATURE INFORMATION
    # ----------------------------------------------

    st.subheader("Feature Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Numerical Features")

        st.write(
            profile["numerical_features"]
        )

    with col2:

        st.write("Categorical Features")

        st.write(
            profile["categorical_features"]
        )

    st.subheader("Column Data Types")

    dtype_df = pd.DataFrame({
        "Column": list(profile["data_types"].keys()),
        "Data Type": list(profile["data_types"].values())
    })

    st.dataframe(
        dtype_df,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # MISSING VALUE ANALYSIS
    # ----------------------------------------------

    st.subheader("Missing Value Analysis")

    missing_df = pd.DataFrame({
        "Column": list(profile["missing_by_column"].keys()),
        "Missing Values": list(profile["missing_by_column"].values())
    })

    missing_df = missing_df[
        missing_df["Missing Values"] > 0
    ]

    if missing_df.empty:

        st.success("No missing values detected.")

    else:

        st.dataframe(
            missing_df,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            missing_df.set_index("Column")
        )

    # ----------------------------------------------
    # STATISTICAL SUMMARY
    # ----------------------------------------------

    st.subheader("Statistical Summary")

    summary_df = get_column_summary(df)

    st.dataframe(
        summary_df,
        use_container_width=True
    )

    st.caption(
        f"Dataset memory usage: "
        f"{profile['memory_usage_mb']} MB"
    )


# ==================================================
# 5. AUTOMATED DATA PREPROCESSING
# ==================================================

st.divider()

st.header("2. Automated Data Preprocessing")

if df is None:

    st.info(
        "Load a dataset before starting preprocessing."
    )

else:

    st.write(
        "Configure the target variable, feature exclusions "
        "and train/test split."
    )

    columns = df.columns.tolist()

    default_target = (
        "diagnosis" if "diagnosis" in columns else columns[0]
    )

    target_index = columns.index(default_target)

    target_column = st.selectbox(
        "Select Target Column",
        options=columns,
        index=target_index
    )

    default_exclusions = [
        col for col in ["id"]
        if col in columns and col != target_column
    ]

    exclude_columns = st.multiselect(
        "Exclude Columns",
        options=[
            col for col in columns
            if col != target_column
        ],
        default=default_exclusions
    )

    task_type = st.selectbox(
        "Machine Learning Task",
        ["Classification", "Regression"]
    )

    test_size = st.slider(
        "Test Set Proportion",
        min_value=0.1,
        max_value=0.4,
        value=0.2,
        step=0.05
    )

    random_state = st.number_input(
        "Random State",
        min_value=0,
        max_value=10000,
        value=42,
        step=1
    )

    if st.button(
        "Run Data Preprocessing",
        type="primary"
    ):

        try:

            with st.spinner(
                "Preprocessing dataset..."
            ):

                preprocessing_results = prepare_dataset(
                    df=df,
                    target_column=target_column,
                    task_type=task_type,
                    exclude_columns=exclude_columns,
                    test_size=test_size,
                    random_state=int(random_state)
                )

                st.session_state[
                    "preprocessing_results"
                ] = preprocessing_results

                st.session_state[
                    "preprocessing_config"
                ] = {
                    "target": target_column,
                    "task": task_type,
                    "test_size": test_size,
                    "random_state": int(random_state),
                    "excluded_columns": exclude_columns
                }

                # A new preprocessing configuration means
                # old benchmark results are no longer current.
                st.session_state.pop(
                    "benchmark_results", None
                )

                st.session_state.pop(
                    "trained_models", None
                )

                st.session_state.pop(
                    "last_experiment_id", None
                )

            st.success(
                "Data preprocessing completed successfully!"
            )

        except Exception as e:

            st.error(
                f"Preprocessing failed: {e}"
            )

    # ----------------------------------------------
    # DISPLAY PREPROCESSING RESULTS
    # ----------------------------------------------

    if "preprocessing_results" in st.session_state:

        preprocessing_results = st.session_state[
            "preprocessing_results"
        ]

        st.subheader("Preprocessing Results")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Training Rows",
            preprocessing_results["train_rows"]
        )

        col2.metric(
            "Testing Rows",
            preprocessing_results["test_rows"]
        )

        col3.metric(
            "Original Features",
            preprocessing_results["original_feature_count"]
        )

        col4.metric(
            "Processed Features",
            preprocessing_results["processed_feature_count"]
        )

        st.write("Numerical Features")

        st.write(
            preprocessing_results["numerical_features"]
        )

        st.write("Categorical Features")

        st.write(
            preprocessing_results["categorical_features"]
        )

        st.write("Excluded Features")

        st.write(
            preprocessing_results["excluded_features"]
        )

        st.write(
            "Stratified Split:",
            preprocessing_results["stratified"]
        )

        st.write(
            "Training Data Shape:",
            preprocessing_results["X_train"].shape
        )

        st.write(
            "Testing Data Shape:",
            preprocessing_results["X_test"].shape
        )

        if (
            st.session_state["preprocessing_config"]["task"]
            == "Classification"
        ):

            st.subheader("Training Class Distribution")

            class_distribution = (
                preprocessing_results["y_train"]
                .value_counts()
            )

            st.bar_chart(class_distribution)


# ==================================================
# 6. MACHINE LEARNING MODEL BENCHMARKING
# ==================================================

st.divider()

st.header("3. Machine Learning Model Benchmarking")

st.write(
    "Compare machine learning models using predictive "
    "performance and computational resource metrics."
)

if "preprocessing_results" not in st.session_state:

    st.info(
        "Complete dataset preprocessing before running "
        "the benchmarking engine."
    )

else:

    preprocessing_results = st.session_state[
        "preprocessing_results"
    ]

    preprocessing_config = st.session_state[
        "preprocessing_config"
    ]

    task_type = preprocessing_config["task"]

    available_models = get_models(task_type)

    selected_models = st.multiselect(
        "Select Models to Benchmark",
        options=list(available_models.keys()),
        default=list(available_models.keys())
    )

    if st.button(
        "Run Benchmark",
        type="primary",
        disabled=len(selected_models) == 0
    ):

        try:

            with st.spinner(
                "Training and benchmarking models..."
            ):

                results_df, trained_models = run_benchmark(
                    X_train=preprocessing_results["X_train"],
                    X_test=preprocessing_results["X_test"],
                    y_train=preprocessing_results["y_train"],
                    y_test=preprocessing_results["y_test"],
                    task_type=task_type,
                    selected_models=selected_models
                )

                st.session_state[
                    "benchmark_results"
                ] = results_df

                st.session_state[
                    "trained_models"
                ] = trained_models

            # --------------------------------------
            # SAVE EXPERIMENT TO SQLITE
            # --------------------------------------

            metadata = {
                "dataset_name": st.session_state.get(
                    "dataset_name",
                    "Unknown Dataset"
                ),
                "task_type": task_type,
                "target_column": preprocessing_config["target"],
                "test_size": preprocessing_config["test_size"],
                "random_state": preprocessing_config["random_state"],
                "selected_models": selected_models,
                "preprocessing_config": preprocessing_config,
                "train_rows": preprocessing_results["train_rows"],
                "test_rows": preprocessing_results["test_rows"],
                "feature_count": preprocessing_results[
                    "processed_feature_count"
                ]
            }

            # --------------------------------------
            # GENERATE REPRODUCIBILITY REPORT
            # --------------------------------------

            try:
                dataset_df = st.session_state["uploaded_dataset"]

                reproducibility_report = generate_reproducibility_report(
                    df=dataset_df,
                    dataset_name=st.session_state.get(
                        "dataset_name",
                        "Unknown Dataset"
                    ),
                    task_type=task_type,
                    target_column=preprocessing_config["target"],
                    test_size=preprocessing_config["test_size"],
                    random_state=preprocessing_config["random_state"],
                    excluded_columns=preprocessing_config.get(
                        "excluded_columns", []
                    ),
                    selected_models=selected_models
                )

                metadata["reproducibility_report"] = (
                    reproducibility_report
                )

            except Exception as report_error:
                # Preserve the benchmark results even if report
                # generation encounters an unexpected problem.
                metadata["reproducibility_report"] = {}

                st.warning(
                    "Benchmark completed, but its reproducibility "
                    f"report could not be generated: {report_error}"
                )

            # --------------------------------------
            # SAVE EXPERIMENT TO SQLITE
            # --------------------------------------

            try:

                experiment_id = save_experiment(
                    results_df=results_df,
                    metadata=metadata
                )

                st.session_state[
                    "last_experiment_id"
                ] = experiment_id

                st.success(
                    f"Benchmark completed successfully! "
                    f"Experiment ID: {experiment_id}"
                )

            except Exception as db_error:

                st.warning(
                    "Benchmark completed, but the experiment "
                    f"could not be saved: {db_error}"
                )

        except Exception as e:

            st.error(
                f"Benchmarking failed: {e}"
            )


# ==================================================
# 7. DISPLAY BENCHMARK RESULTS
# ==================================================

if "benchmark_results" in st.session_state:

    results_df = st.session_state["benchmark_results"]

    successful_results = results_df[
        results_df["Status"] == "Success"
    ].copy()

    failed_results = results_df[
        results_df["Status"] == "Failed"
    ].copy()

    st.subheader("Benchmark Results")

    if "last_experiment_id" in st.session_state:

        st.caption(
            f"Saved Experiment ID: "
            f"{st.session_state['last_experiment_id']}"
        )

    if not successful_results.empty:

        display_columns = [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "MAE",
            "MSE",
            "RMSE",
            "R2 Score",
            "training_time_seconds",
            "inference_per_sample_ms",
            "model_size_mb",
            "memory_after_mb"
        ]

        display_columns = [
            col for col in display_columns
            if col in successful_results.columns
        ]

        st.dataframe(
            successful_results[display_columns],
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------
        # COMPUTATIONAL PERFORMANCE
        # --------------------------------------

        st.subheader("Computational Performance")

        if "training_time_seconds" in successful_results:

            st.write("Training Time (seconds)")

            st.bar_chart(
                successful_results.set_index("Model")[
                    "training_time_seconds"
                ]
            )

        if "inference_per_sample_ms" in successful_results:

            st.write("Inference Latency (ms per sample)")

            st.bar_chart(
                successful_results.set_index("Model")[
                    "inference_per_sample_ms"
                ]
            )

        if "model_size_mb" in successful_results:

            st.subheader("Model Size")

            st.bar_chart(
                successful_results.set_index("Model")[
                    "model_size_mb"
                ]
            )

        # --------------------------------------
        # PREDICTIVE PERFORMANCE
        # --------------------------------------

        st.subheader("Predictive Performance")

        metric_columns = [
            col for col in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC",
                "MAE",
                "RMSE",
                "R2 Score"
            ]
            if col in successful_results.columns
        ]

        if metric_columns:

            st.bar_chart(
                successful_results.set_index("Model")[
                    metric_columns
                ]
            )

    if not failed_results.empty:

        st.subheader("Models with Errors")

        st.dataframe(
            failed_results,
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "Training time, inference latency and model size are "
        "measured independently. Process memory readings "
        "represent application-level RSS, not isolated model memory."
    )


# ============================================================
# PHASE 6 — INTELLIGENT, RESOURCE-AWARE MODEL RANKING
# ============================================================

st.header("Intelligent Model Ranking")

st.write(
    """
    Compare successful models using both predictive performance
    and computational efficiency. BenchLab calculates a weighted
    score and identifies Pareto-optimal models.
    """
)

benchmark_results = st.session_state.get("benchmark_results")
preprocessing_config = st.session_state.get("preprocessing_config", {})

if benchmark_results is not None and not benchmark_results.empty:

    task_type = preprocessing_config.get("task", "Classification").lower()

    if task_type not in ("classification", "regression"):
        task_type = "classification"

    default_weights = DEFAULT_WEIGHTS[task_type]

    st.subheader("Ranking configuration")

    st.caption(
        "Balanced ranking is the default. Adjust individual metric "
        "weights to reflect the requirements of your application. "
        "Weights are normalized automatically."
    )

    with st.expander("Customize metric weights", expanded=False):

        metric_weights = {}

        # Predictive performance
        st.markdown("**Predictive performance**")

        predictive_metrics = (
            ["Accuracy", "F1 Score", "ROC-AUC"]
            if task_type == "classification"
            else ["R2 Score", "MAE", "RMSE"]
        )

        for metric in predictive_metrics:
            metric_weights[metric] = st.slider(
                metric,
                min_value=0.0,
                max_value=0.50,
                value=float(default_weights[metric]),
                step=0.05,
                key=f"ranking_weight_{task_type}_{metric}"
            )

        # Computational efficiency
        st.markdown("**Computational efficiency**")

        resource_metrics = [
            "Training Time (s)",
            "Inference per Sample (ms)",
            "Model Size (MB)",
        ]

        for metric in resource_metrics:
            metric_weights[metric] = st.slider(
                metric,
                min_value=0.0,
                max_value=0.50,
                value=float(default_weights[metric]),
                step=0.05,
                key=f"ranking_weight_{task_type}_{metric}"
            )

        st.caption(
            "A weight of zero excludes that metric from the ranking. "
            "The remaining weights are automatically re-scaled."
        )

    # Use balanced defaults when the user has not opened the expander.
    if "metric_weights" not in locals():
        metric_weights = default_weights.copy()

    try:
        ranking_df = rank_models(
            results_df=benchmark_results,
            task_type=task_type,
            weights=metric_weights
        )

        st.subheader("Ranking results")

        if ranking_df.empty:
            st.warning("No models could be ranked.")
        else:

            # Best model
            best_model = ranking_df.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Top-ranked model",
                best_model["Model"]
            )

            col2.metric(
                "Overall score",
                f"{best_model['Overall Score']:.3f}"
            )

            pareto_count = int(
                ranking_df["Pareto Optimal"].sum()
            )

            col3.metric(
                "Pareto-optimal models",
                pareto_count
            )

            st.success(
                f"Top-ranked model: {best_model['Model']} "
                f"with an overall score of "
                f"{best_model['Overall Score']:.3f}."
            )

            # Ranking table
            st.markdown("**Model ranking table**")

            display_columns = [
                "Rank",
                "Model",
                "Overall Score",
                "Pareto Optimal",
            ]

            # Include available original benchmark metrics.
            resolved_columns = ranking_df.attrs.get(
                "resolved_columns", {}
            )

            for metric, source_column in resolved_columns.items():
                if source_column in ranking_df.columns:
                    if source_column not in display_columns:
                        display_columns.append(source_column)

            st.dataframe(
                ranking_df[display_columns].style.format(
                    {
                        "Overall Score": "{:.4f}",
                    },
                    na_rep="N/A"
                ),
                use_container_width=True,
                hide_index=True
            )

            # Overall score visualization
            st.markdown("**Overall model scores**")

            score_chart = ranking_df[
                ["Model", "Overall Score"]
            ].set_index("Model")

            st.bar_chart(score_chart)

            # Pareto-optimal models
            st.markdown("**Pareto-optimal models**")

            pareto_models = ranking_df[
                ranking_df["Pareto Optimal"]
            ]

            if not pareto_models.empty:
                st.write(
                    "These models represent non-dominated trade-offs "
                    "across the selected predictive and resource metrics."
                )

                st.dataframe(
                    pareto_models[
                        [
                            "Rank",
                            "Model",
                            "Overall Score",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info(
                    "No complete Pareto comparison was possible "
                    "for the available metrics."
                )

            # Explain the active metrics and weights.
            with st.expander("How was this ranking calculated?"):

                active_weights = ranking_df.attrs.get(
                    "active_weights", {}
                )

                weight_table = pd.DataFrame(
                    [
                        {
                            "Metric": metric,
                            "Configured weight": weight,
                            "Normalized weight": (
                                weight / sum(active_weights.values())
                            ),
                        }
                        for metric, weight in active_weights.items()
                    ]
                )

                st.dataframe(
                    weight_table,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown(
                    """
                    **Scoring method**

                    1. Available metrics are normalized to a 0–1 scale.
                    2. Higher predictive values and lower resource costs
                       receive better normalized scores.
                    3. The normalized scores are combined using the
                       configured metric weights.
                    4. Models are sorted by their overall weighted score.

                    **Pareto method**

                    A model is Pareto-optimal when no other model is
                    at least as good across all selected objectives
                    and strictly better in at least one.
                    """
                )

                st.caption(
                    "Scores are relative to the models in this benchmark "
                    "run. They are decision-support indicators, not "
                    "absolute measures of model quality."
                )

    except ValueError as error:
        st.warning(f"Ranking could not be completed: {error}")

else:
    st.info(
        "Run a model benchmark first. BenchLab will display the "
        "resource-aware ranking here."
    )

# ==================================================
# 8. EXPERIMENT HISTORY
# ==================================================

st.divider()

st.header("4. Experiment History")

st.write(
    "View previously executed experiments stored in "
    "the BenchLab SQLite database."
)

history_df = get_experiment_history()

if history_df.empty:

    st.info(
        "No experiments have been saved yet. "
        "Run a benchmark to create your first experiment."
    )

else:

    # ----------------------------------------------
    # EXPERIMENT SUMMARY
    # ----------------------------------------------

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Experiments",
        len(history_df)
    )

    col2.metric(
        "Total Model Runs",
        int(history_df["total_models"].fillna(0).sum())
    )

    # ----------------------------------------------
    # HISTORY TABLE
    # ----------------------------------------------

    st.subheader("Saved Experiments")

    history_columns = [
        "experiment_id",
        "created_at",
        "dataset_name",
        "task_type",
        "target_column",
        "total_models",
        "successful_models"
    ]

    history_columns = [
        col for col in history_columns
        if col in history_df.columns
    ]

    st.dataframe(
        history_df[history_columns],
        use_container_width=True,
        hide_index=True
    )

    experiment_ids = (
        history_df["experiment_id"]
        .astype(int)
        .tolist()
    )

    # ----------------------------------------------
    # VIEW EXPERIMENT DETAILS
    # ----------------------------------------------

    st.subheader("View Experiment Details")

    selected_experiment = st.selectbox(
        "Select an Experiment",
        options=experiment_ids,
        format_func=lambda x: f"Experiment #{x}"
    )

    selected_results = get_experiment_results(
        selected_experiment
    )

    st.write(
        f"Results for Experiment #{selected_experiment}"
    )

    st.dataframe(
        selected_results,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # REPRODUCIBILITY REPORT
    # ----------------------------------------------

    st.subheader("Reproducibility Report")

    reproducibility_report = get_reproducibility_report(
        selected_experiment
    )

    if reproducibility_report:

        dataset_metadata = reproducibility_report.get("dataset", {})
        environment_metadata = reproducibility_report.get("environment", {})
        configuration = reproducibility_report.get("configuration", {})

        report_col1, report_col2, report_col3 = st.columns(3)

        report_col1.metric(
            "Dataset Rows",
            dataset_metadata.get("rows", "N/A")
        )

        report_col2.metric(
            "Dataset Columns",
            dataset_metadata.get("columns_count", "N/A")
        )

        report_col3.metric(
            "Missing Values",
            dataset_metadata.get("missing_values", "N/A")
        )

        fingerprint = dataset_metadata.get(
            "dataset_fingerprint",
            "Not available"
        )

        st.markdown("**Dataset SHA-256 fingerprint**")
        st.code(fingerprint, language="text")

        st.caption(
            "The fingerprint identifies the loaded DataFrame's schema, "
            "row values and row order. It is not a hash of the original "
            "CSV file bytes."
        )

        with st.expander("View experiment configuration"):
            st.json(configuration)

        with st.expander("View dataset metadata"):
            st.json(dataset_metadata)

        with st.expander("View execution environment and package versions"):
            st.json(environment_metadata)

        report_json = json.dumps(
            reproducibility_report,
            indent=4,
            ensure_ascii=False,
            default=str
        )

        st.download_button(
            label="Download Reproducibility Report (JSON)",
            data=report_json,
            file_name=(
                f"benchlab_experiment_{selected_experiment}_"
                "reproducibility.json"
            ),
            mime="application/json",
            key=f"download_reproducibility_{selected_experiment}"
        )

    else:
        st.info(
            "No reproducibility report is stored for this experiment. "
            "This may be an experiment created before the reproducibility "
            "engine was integrated."
        )

    # ----------------------------------------------
    # EXPORT EXPERIMENT RESULTS
    # ----------------------------------------------

    st.subheader("Export Results")

    csv_data = selected_results.to_csv(index=False)

    st.download_button(
        label="Download Experiment Results (CSV)",
        data=csv_data,
        file_name=(
            f"benchlab_experiment_{selected_experiment}.csv"
        ),
        mime="text/csv"
    )

    # ----------------------------------------------
    # COMPARE EXPERIMENTS
    # ----------------------------------------------

    st.subheader("Compare Experiments")

    if len(experiment_ids) >= 2:

        comparison_ids = st.multiselect(
            "Select two experiments to compare",
            options=experiment_ids,
            default=experiment_ids[:2],
            format_func=lambda x: f"Experiment #{x}",
            max_selections=2
        )

        if len(comparison_ids) == 2:

            first_results = get_experiment_results(
                comparison_ids[0]
            )

            second_results = get_experiment_results(
                comparison_ids[1]
            )

            comparison_df = first_results.merge(
                second_results,
                on="Model",
                how="outer",
                suffixes=(
                    f"_Exp_{comparison_ids[0]}",
                    f"_Exp_{comparison_ids[1]}"
                )
            )

            st.write("Historical Model Comparison")

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            comparison_csv = comparison_df.to_csv(
                index=False
            )

            st.download_button(
                label="Download Comparison (CSV)",
                data=comparison_csv,
                file_name="benchlab_experiment_comparison.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "Select exactly two experiments to compare."
            )

    else:

        st.info(
            "Run at least two experiments to enable "
            "historical comparison."
        )


# ==================================================
# 9. SYSTEM INFORMATION
# ==================================================

st.divider()

st.header("5. System Information")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Scikit-learn Version",
    sklearn.__version__
)

col2.metric(
    "CPU Cores",
    psutil.cpu_count()
)

col3.metric(
    "Available RAM",
    f"{psutil.virtual_memory().available / (1024 ** 3):.2f} GB"
)


# ==================================================
# 10. FOOTER
# ==================================================

st.divider()

st.caption(
    "BenchLab | Reproducible and Resource-Aware "
    "Machine Learning Experiment Benchmarking Platform"
)