
import pandas as pd

from benchmarking.ranking import rank_models


sample_results = pd.DataFrame([
    {
        "Model": "Model A",
        "Status": "Success",
        "Accuracy": 0.95,
        "F1 Score": 0.94,
        "ROC-AUC": 0.98,
        "training_time_seconds": 2.5,
        "inference_per_sample_ms": 0.8,
        "model_size_mb": 1.2,
    },
    {
        "Model": "Model B",
        "Status": "Success",
        "Accuracy": 0.97,
        "F1 Score": 0.96,
        "ROC-AUC": 0.99,
        "training_time_seconds": 8.0,
        "inference_per_sample_ms": 1.5,
        "model_size_mb": 5.0,
    },
    {
        "Model": "Model C",
        "Status": "Success",
        "Accuracy": 0.91,
        "F1 Score": 0.90,
        "ROC-AUC": 0.94,
        "training_time_seconds": 1.0,
        "inference_per_sample_ms": 0.4,
        "model_size_mb": 0.5,
    },
    {
        "Model": "Model D",
        "Status": "Failed",
        "Accuracy": None,
        "F1 Score": None,
        "ROC-AUC": None,
        "training_time_seconds": None,
        "inference_per_sample_ms": None,
        "model_size_mb": None,
    },
])

ranked = rank_models(
    sample_results,
    task_type="classification"
)

print(
    ranked[
        [
            "Model",
            "Overall Score",
            "Rank",
            "Pareto Optimal",
        ]
    ].to_string(index=False)
)

print("\nActive weights:")
print(ranked.attrs["active_weights"])
