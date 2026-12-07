
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def prepare_dataset(
    df,
    target_column,
    task_type,
    exclude_columns=None,
    test_size=0.2,
    random_state=42
):
    """
    Prepare a dataset for machine learning.

    Operations:
    1. Validate target and task.
    2. Remove rows with missing targets.
    3. Exclude selected identifier columns.
    4. Detect numerical and categorical features.
    5. Split raw data into training and testing sets.
    6. Fit preprocessing only on training data.
    7. Transform the test data using the fitted preprocessor.
    """

    # ------------------------------------------
    # 1. VALIDATION
    # ------------------------------------------

    if target_column not in df.columns:
        raise ValueError("Selected target column does not exist.")

    if task_type not in ["Classification", "Regression"]:
        raise ValueError("Unsupported machine learning task.")

    if not 0.1 <= test_size <= 0.4:
        raise ValueError("Test size must be between 10% and 40%.")

    # ------------------------------------------
    # 2. CLEAN TARGET
    # ------------------------------------------

    data = df.dropna(subset=[target_column]).copy()

    if data[target_column].nunique() < 2:
        raise ValueError(
            "Target must contain at least two distinct values."
        )

    # ------------------------------------------
    # 3. SEPARATE FEATURES AND TARGET
    # ------------------------------------------

    exclude_columns = exclude_columns or []

    columns_to_drop = [
        col for col in exclude_columns
        if col != target_column and col in data.columns
    ]

    X = data.drop(
        columns=[target_column] + columns_to_drop
    )

    y = data[target_column]

    # Remove rows where every feature is missing.
    valid_rows = X.notna().any(axis=1)

    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    if len(X) < 5:
        raise ValueError("Insufficient usable observations.")

    # ------------------------------------------
    # 4. DETECT FEATURE TYPES
    # ------------------------------------------

    numerical_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    supported_features = (
        numerical_features + categorical_features
    )

    unsupported_features = [
        col for col in X.columns
        if col not in supported_features
    ]

    if unsupported_features:
        raise ValueError(
            "Unsupported feature types detected: "
            + ", ".join(unsupported_features)
            + ". Remove or convert these columns first."
        )

    if not supported_features:
        raise ValueError("No usable features were found.")

    # ------------------------------------------
    # 5. STRATIFIED TRAIN/TEST SPLIT
    # ------------------------------------------

    stratify = None

    if task_type == "Classification":

        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each class needs at least two observations."
            )

        n_test = max(1, int(len(y) * test_size))
        n_train = len(y) - n_test
        number_of_classes = y.nunique()

        if (
            n_test >= number_of_classes
            and n_train >= number_of_classes
        ):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )

    # ------------------------------------------
    # 6. NUMERICAL PREPROCESSING
    # ------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # ------------------------------------------
    # 7. CATEGORICAL PREPROCESSING
    # ------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # ------------------------------------------
    # 8. COMBINE TRANSFORMERS
    # ------------------------------------------

    transformers = []

    if numerical_features:
        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    # ------------------------------------------
    # 9. FIT ONLY ON TRAINING DATA
    # ------------------------------------------

    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the learned transformations to test data.
    X_test_processed = preprocessor.transform(X_test)

    # ------------------------------------------
    # 10. RETURN RESULTS
    # ------------------------------------------

    return {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "excluded_features": columns_to_drop,
        "original_feature_count": len(supported_features),
        "processed_feature_count": X_train_processed.shape[1],
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "stratified": stratify is not None
    }