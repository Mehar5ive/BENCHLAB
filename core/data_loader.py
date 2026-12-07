
import pandas as pd
import numpy as np
import kagglehub

from pathlib import Path


KAGGLE_DATASET = "uciml/breast-cancer-wisconsin-data"

KAGGLE_CACHE = (
    Path.home()
    / ".cache/kagglehub/datasets/uciml/"
    / "breast-cancer-wisconsin-data/versions/2"
)


def clean_dataset(df):
    """Clean empty rows, empty columns and duplicate records."""

    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")

    # Remove automatically generated empty columns.
    df = df.loc[
        :, ~df.columns.astype(str).str.startswith("Unnamed:")
    ]

    df = df.drop_duplicates().reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    return df


def load_kaggle_dataset():
    """Load the Breast Cancer dataset from the local cache or Kaggle."""

    try:
        csv_files = list(KAGGLE_CACHE.rglob("*.csv"))

        # Download only if the local cached CSV is unavailable.
        if not csv_files:
            dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)
            csv_files = list(Path(dataset_path).rglob("*.csv"))

        if not csv_files:
            raise FileNotFoundError("No CSV file found.")

        # Select the CSV containing the expected target column.
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)

            if "diagnosis" in df.columns:
                return clean_dataset(df)

        raise ValueError("Could not find the diagnosis column.")

    except Exception as e:
        raise RuntimeError(f"Unable to load Kaggle dataset: {e}")


def load_dataset(file):
    """Load a user-uploaded CSV."""

    try:
        df = pd.read_csv(file)
        return clean_dataset(df)

    except Exception as e:
        raise ValueError(f"Unable to read uploaded CSV: {e}")


def profile_dataset(df):
    """Generate dataset profiling information."""

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    missing_values = df.isnull().sum()

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numerical_features": numerical_columns,
        "categorical_features": categorical_columns,
        "missing_values": int(missing_values.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": missing_values.to_dict(),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 3
        ),
        "data_types": df.dtypes.astype(str).to_dict()
    }


def get_column_summary(df):
    """Generate descriptive statistics for all columns."""

    return df.describe(include="all").transpose()