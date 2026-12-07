import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(model, X_test, y_test, task_type):

    predictions = model.predict(X_test)

    if task_type == "Classification":

        results = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, average="weighted", zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, average="weighted", zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, average="weighted", zero_division=0
            )
        }

        try:
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X_test)

                if probabilities.shape[1] == 2:
                    auc = roc_auc_score(y_test, probabilities[:, 1])
                else:
                    auc = roc_auc_score(
                        y_test, probabilities,
                        multi_class="ovr", average="weighted"
                    )

            elif hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)

                if scores.ndim == 1:
                    auc = roc_auc_score(y_test, scores)
                else:
                    auc = roc_auc_score(
                        y_test, scores,
                        multi_class="ovr", average="weighted"
                    )
            else:
                auc = np.nan

        except (ValueError, TypeError):
            auc = np.nan

        results["ROC-AUC"] = auc

        return results

    elif task_type == "Regression":

        mse = mean_squared_error(y_test, predictions)

        return {
            "MAE": mean_absolute_error(y_test, predictions),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2 Score": r2_score(y_test, predictions)
        }

    raise ValueError("Unsupported machine learning task.")
    