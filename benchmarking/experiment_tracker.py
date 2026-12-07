
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# --------------------------------------------------
# DATABASE CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_PATH = DATABASE_DIR / "benchlab.db"


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection():
    """
    Create and return a connection to the BenchLab SQLite database.
    """

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# --------------------------------------------------
# DATABASE INITIALIZATION AND MIGRATION
# --------------------------------------------------

def initialize_database():
    """
    Create the required database tables.

    Also checks whether the experiments table contains
    the reproducibility_report column.

    If the column is missing, it is added without
    deleting or modifying existing experiment records.
    """

    with get_connection() as connection:

        # Experiments table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                dataset_name TEXT,
                task_type TEXT,
                target_column TEXT,
                test_size REAL,
                random_state INTEGER,
                selected_models TEXT,
                preprocessing_config TEXT,
                train_rows INTEGER,
                test_rows INTEGER,
                feature_count INTEGER
            )
        """)

        # Individual model results
        connection.execute("""
            CREATE TABLE IF NOT EXISTS model_results (
                result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                status TEXT,
                metrics TEXT,
                error TEXT,
                FOREIGN KEY (experiment_id)
                    REFERENCES experiments (experiment_id)
                    ON DELETE CASCADE
            )
        """)

        # Database migration:
        # Add reproducibility_report to existing databases.

        columns = [
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(experiments)"
            ).fetchall()
        ]

        if "reproducibility_report" not in columns:

            connection.execute("""
                ALTER TABLE experiments
                ADD COLUMN reproducibility_report TEXT
            """)


# --------------------------------------------------
# JSON SERIALIZATION
# --------------------------------------------------

def make_json_safe(value):
    """
    Convert pandas and NumPy values into JSON-compatible values.

    Handles:
    - NaN
    - None
    - NumPy scalar types
    """

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(value, "item"):
        return value.item()

    return value


# --------------------------------------------------
# SAVE EXPERIMENT
# --------------------------------------------------

def save_experiment(results_df, metadata):
    """
    Save one benchmark experiment and all its model results.

    Parameters
    ----------
    results_df : pandas.DataFrame
        Benchmark results for the selected models.

    metadata : dict
        Experiment configuration and reproducibility metadata.

    Returns
    -------
    int
        Generated experiment ID.
    """

    initialize_database()

    created_at = datetime.now(timezone.utc).isoformat()

    selected_models = metadata.get("selected_models", [])

    preprocessing_config = metadata.get(
        "preprocessing_config", {}
    )

    reproducibility_report = metadata.get(
        "reproducibility_report", {}
    )

    with get_connection() as connection:

        # Save experiment-level information
        cursor = connection.execute("""
            INSERT INTO experiments (
                created_at,
                dataset_name,
                task_type,
                target_column,
                test_size,
                random_state,
                selected_models,
                preprocessing_config,
                train_rows,
                test_rows,
                feature_count,
                reproducibility_report
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            created_at,
            metadata.get("dataset_name"),
            metadata.get("task_type"),
            metadata.get("target_column"),
            metadata.get("test_size"),
            metadata.get("random_state"),
            json.dumps(selected_models),
            json.dumps(preprocessing_config, default=str),
            metadata.get("train_rows"),
            metadata.get("test_rows"),
            metadata.get("feature_count"),
            json.dumps(reproducibility_report, default=str)
        ))

        experiment_id = cursor.lastrowid

        # Save individual model results
        for _, row in results_df.iterrows():

            result = row.to_dict()

            model_name = str(
                result.pop("Model", "Unknown")
            )

            status = str(
                result.pop("Status", "Unknown")
            )

            error = result.pop("Error", None)

            safe_metrics = {
                key: make_json_safe(value)
                for key, value in result.items()
            }

            connection.execute("""
                INSERT INTO model_results (
                    experiment_id,
                    model_name,
                    status,
                    metrics,
                    error
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                experiment_id,
                model_name,
                status,
                json.dumps(safe_metrics, default=str),
                str(error) if error is not None else None
            ))

    return experiment_id


# --------------------------------------------------
# EXPERIMENT HISTORY
# --------------------------------------------------

def get_experiment_history():
    """
    Return saved experiments, newest first.

    Includes the total number of models and
    the number of successfully executed models.
    """

    initialize_database()

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                e.*,
                COUNT(r.result_id) AS total_models,
                SUM(
                    CASE
                        WHEN r.status = 'Success'
                        THEN 1
                        ELSE 0
                    END
                ) AS successful_models

            FROM experiments e

            LEFT JOIN model_results r
                ON e.experiment_id = r.experiment_id

            GROUP BY e.experiment_id

            ORDER BY e.experiment_id DESC
        """).fetchall()

    return pd.DataFrame([
        dict(row) for row in rows
    ])


# --------------------------------------------------
# RETRIEVE EXPERIMENT RESULTS
# --------------------------------------------------

def get_experiment_results(experiment_id):
    """
    Retrieve all model results associated with an experiment.

    Returns a pandas DataFrame.
    """

    initialize_database()

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                model_name,
                status,
                metrics,
                error

            FROM model_results

            WHERE experiment_id = ?

            ORDER BY result_id
        """, (int(experiment_id),)).fetchall()

    results = []

    for row in rows:

        record = dict(row)

        metrics = json.loads(
            record.pop("metrics") or "{}"
        )

        results.append({
            "Model": record["model_name"],
            "Status": record["status"],
            **metrics,
            "Error": record["error"]
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# RETRIEVE REPRODUCIBILITY REPORT
# --------------------------------------------------

def get_reproducibility_report(experiment_id):
    """
    Retrieve the reproducibility report associated
    with a particular experiment.

    Returns
    -------
    dict or None
        Reproducibility report if available.
        None if the experiment does not exist
        or has no stored report.
    """

    initialize_database()

    with get_connection() as connection:

        row = connection.execute("""
            SELECT reproducibility_report

            FROM experiments

            WHERE experiment_id = ?
        """, (int(experiment_id),)).fetchone()

    if row is None:
        return None

    report = row["reproducibility_report"]

    if not report:
        return None

    return json.loads(report)
    