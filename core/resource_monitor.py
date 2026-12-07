
import os
import time
import tempfile

import joblib
import psutil


def get_memory_usage():
    """Return current process resident memory in MB."""

    process = psutil.Process(os.getpid())

    return process.memory_info().rss / (1024 ** 2)


def measure_training(model, X_train, y_train):
    """Measure training duration and process memory."""

    memory_before = get_memory_usage()

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    memory_after = get_memory_usage()

    return {
        "training_time_seconds": training_time,
        "memory_before_mb": memory_before,
        "memory_after_mb": memory_after,
        "memory_change_mb": memory_after - memory_before
    }


def measure_inference(model, X_test, repetitions=10):
    """
    Measure prediction latency.

    The first prediction is used as a warm-up and excluded
    from the repeated timing measurements.
    """

    model.predict(X_test)

    timings = []

    for _ in range(repetitions):

        start_time = time.perf_counter()

        model.predict(X_test)

        elapsed = time.perf_counter() - start_time

        timings.append(elapsed)

    average_batch_time = sum(timings) / len(timings)

    observations = X_test.shape[0]

    return {
        "inference_batch_seconds": average_batch_time,
        "inference_per_sample_ms": (
            average_batch_time / observations
        ) * 1000
    }


def measure_model_size(model):
    """Measure serialized model size using Joblib."""

    with tempfile.TemporaryDirectory() as temp_dir:

        model_path = os.path.join(
            temp_dir,
            "benchmark_model.joblib"
        )

        joblib.dump(model, model_path)

        size_bytes = os.path.getsize(model_path)

    return size_bytes / (1024 ** 2)
