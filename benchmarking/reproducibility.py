
"""
BenchLab — Reproducibility Engine

Captures dataset identity, experiment configuration,
software versions, and execution environment.

This module does not depend on Streamlit.
"""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import pandas as pd


# ---------------------------------------------------------
# 1. Dataset fingerprinting
# ---------------------------------------------------------

def generate_dataset_fingerprint(df):
    """
    Generate a SHA-256 fingerprint for a pandas DataFrame.

    The fingerprint incorporates:
      - Column names
      - Data types
      - Dataset dimensions
      - Row values and row order

    The DataFrame index is excluded.

    Returns:
        A hexadecimal SHA-256 hash string.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot fingerprint an empty dataset.")

    schema = {
        "columns": [str(column) for column in df.columns],
        "dtypes": [str(dtype) for dtype in df.dtypes],
        "shape": list(df.shape),
    }

    schema_bytes = json.dumps(
        schema,
        sort_keys=True,
        ensure_ascii=False
    ).encode("utf-8")

    # Hash the schema first.
    hasher = hashlib.sha256()
    hasher.update(schema_bytes)

    # Then hash the actual row values.
    row_hashes = pd.util.hash_pandas_object(
        df,
        index=False,
        categorize=True
    )

    hasher.update(row_hashes.to_numpy().tobytes())

    return hasher.hexdigest()


# ---------------------------------------------------------
# 2. Dataset metadata
# ---------------------------------------------------------

def get_dataset_metadata(df, dataset_name="Unknown"):
    """
    Capture basic dataset information and its fingerprint.
    """

    return {
        "dataset_name": dataset_name,
        "fingerprint_algorithm": "SHA-256",
        "dataset_fingerprint": generate_dataset_fingerprint(df),
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "columns": [str(column) for column in df.columns],
        "data_types": {
            str(column): str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


# ---------------------------------------------------------
# 3. Software version tracking
# ---------------------------------------------------------

def get_package_versions():
    """
    Capture versions of important BenchLab dependencies.
    """

    packages = [
        "pandas",
        "numpy",
        "scikit-learn",
        "streamlit",
        "joblib",
        "psutil",
        "plotly",
    ]

    versions = {}

    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "Not installed"

    return versions


# ---------------------------------------------------------
# 4. Environment metadata
# ---------------------------------------------------------

def get_environment_metadata():
    """
    Capture the software and operating-system environment.
    """

    return {
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "operating_system": platform.system(),
        "os_release": platform.release(),
        "machine_architecture": platform.machine(),
        "processor": platform.processor(),
        "platform": platform.platform(),
        "package_versions": get_package_versions(),
    }


# ---------------------------------------------------------
# 5. Experiment configuration
# ---------------------------------------------------------

def get_experiment_configuration(
    task_type,
    target_column,
    test_size,
    random_state,
    excluded_columns=None,
    selected_models=None,
):
    """
    Capture configuration choices that influence an experiment.
    """

    return {
        "task_type": task_type,
        "target_column": target_column,
        "test_size": float(test_size),
        "random_state": int(random_state),
        "excluded_columns": excluded_columns or [],
        "selected_models": selected_models or [],
        "split_strategy": "train_test_split",
        "preprocessing": {
            "numeric_imputation": "median",
            "numeric_scaling": "StandardScaler",
            "categorical_imputation": "most_frequent",
            "categorical_encoding": "OneHotEncoder",
        },
    }


# ---------------------------------------------------------
# 6. Complete reproducibility report
# ---------------------------------------------------------

def generate_reproducibility_report(
    df,
    dataset_name,
    task_type,
    target_column,
    test_size,
    random_state,
    excluded_columns=None,
    selected_models=None,
):
    """
    Combine dataset, environment, and experiment metadata.

    Returns:
        A JSON-serializable dictionary.
    """

    report = {
        "report_version": "1.0",
        "captured_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": get_dataset_metadata(
            df,
            dataset_name
        ),

        "configuration": get_experiment_configuration(
            task_type=task_type,
            target_column=target_column,
            test_size=test_size,
            random_state=random_state,
            excluded_columns=excluded_columns,
            selected_models=selected_models,
        ),

        "environment": get_environment_metadata(),
    }

    return report


# ---------------------------------------------------------
# 7. JSON export
# ---------------------------------------------------------

def export_reproducibility_report(report, output_path):
    """
    Export a reproducibility report as formatted JSON.
    """

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    return output_path