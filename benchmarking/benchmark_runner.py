
import pandas as pd

from benchmarking.model_registry import get_models
from benchmarking.evaluator import evaluate_model

from benchmarking.resource_monitor import (
    measure_training,
    measure_inference,
    measure_model_size
)


def run_benchmark(
    X_train,
    X_test,
    y_train,
    y_test,
    task_type,
    selected_models=None
):
    """
    Train and benchmark multiple ML models.

    Every model receives the same training and testing data.
    """

    models = get_models(task_type)

    if selected_models is not None:
        models = {
            name: model
            for name, model in models.items()
            if name in selected_models
        }

    if not models:
        raise ValueError("No models selected for benchmarking.")

    results = []
    trained_models = {}

    for model_name, model in models.items():

        try:

            # 1. Measure training cost.
            training_stats = measure_training(
                model,
                X_train,
                y_train
            )

            # 2. Measure inference latency.
            inference_stats = measure_inference(
                model,
                X_test
            )

            # 3. Evaluate predictive performance.
            evaluation_metrics = evaluate_model(
                model,
                X_test,
                y_test,
                task_type
            )

            # 4. Measure serialized model size.
            model_size = measure_model_size(model)

            # 5. Combine all measurements.
            result = {
                "Model": model_name,
                "Status": "Success",
                **evaluation_metrics,
                **training_stats,
                **inference_stats,
                "model_size_mb": model_size
            }

            results.append(result)

            trained_models[model_name] = model

        except Exception as e:

            results.append({
                "Model": model_name,
                "Status": "Failed",
                "Error": str(e)
            })

    results_df = pd.DataFrame(results)

    return results_df, trained_models
