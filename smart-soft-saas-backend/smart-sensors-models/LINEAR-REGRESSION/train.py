"""Train and evaluate ordinary least squares on the shared SmartSoft benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from utils.config import TimeSeriesConfig
from utils.data_pipeline import PreparedDataset, prepare_dataset
from utils.metrics import evaluate_by_station, evaluate_regression, measure_execution, serialized_model_size
from utils.model_adapters import adapt_for_model
from utils.persistence import ExperimentRun, create_experiment
from utils.visualization import plot_regression_evaluation


MODEL_ID = "linear"
BENCHMARK_PATH = Path(__file__).resolve().parents[3] / "configs" / "shared_benchmark.json"
PREDICTION_BATCH_SIZE = 4096
BLAS_THREADS = 4


def prediction_frame(prepared: PreparedDataset, partition: str, model: LinearRegression) -> pd.DataFrame:
    adapter = adapt_for_model(prepared.partitions[partition], MODEL_ID)
    frames = []
    for batch in adapter.iter_batches(PREDICTION_BATCH_SIZE):
        predicted = model.predict(batch.inputs.astype(np.float64))
        if prepared.config.scale_target:
            predicted = prepared.scaler.inverse_transform_target(predicted)
        frames.append(pd.DataFrame({
            "timestamp": batch.target_timestamps,
            "dataset_id": prepared.dataset_id,
            "model_id": MODEL_ID,
            "partition": partition,
            "station": batch.stations,
            "sample_id": batch.sample_ids,
            "actual": batch.original_targets,
            "predicted": predicted,
            "target_unit": prepared.target_unit,
        }))
    return pd.concat(frames, ignore_index=True)


def train_dataset(dataset_id: str, config: TimeSeriesConfig) -> ExperimentRun:
    prepared = prepare_dataset(dataset_id, config=config)
    for name, partition in prepared.partitions.items():
        if len(partition) == 0:
            raise ValueError(f"{dataset_id}: no eligible {name} benchmark windows.")

    model = LinearRegression(copy_X=False)
    run = create_experiment(
        MODEL_ID,
        dataset_id,
        prepared=prepared,
        objective="Estimate the gas concentration at the input window's final hour",
        model_hyperparameters=model.get_params(),
        training_configuration={
            "estimator": "sklearn.linear_model.LinearRegression",
            "fit_partition": "train",
            "solver_input_dtype": "float64",
            "blas_threads": BLAS_THREADS,
            "prediction_batch_size": PREDICTION_BATCH_SIZE,
            "device": "cpu",
        },
    )
    run.set_status("RUNNING")
    try:
        with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
            # Full OLS needs the complete matrix. Only this fit bypasses the
            # adapter's memory guard; evaluation uses bounded batches.
            train = adapt_for_model(prepared.train, MODEL_ID).materialize(max_bytes=None)
            inputs = train.inputs.astype(np.float64)
            targets = train.targets
            training_samples = len(targets)
            del train
            timing = measure_execution(
                lambda: model.fit(inputs, targets),
                n_samples=training_samples,
                operation="training",
            )
            del inputs, targets
            validation = prediction_frame(prepared, "validation", model)
            test = prediction_frame(prepared, "test", model)

        checkpoint = run.save_sklearn_model(model)
        run.save_preparation(prepared)
        run.save_predictions(pd.concat([validation, test], ignore_index=True))
        metrics = {}
        station_metrics = {}
        for frame in (validation, test):
            name = frame.partition.iloc[0]
            kwargs = {
                "dataset_id": dataset_id,
                "target_unit": prepared.target_unit,
                "sample_ids": frame.sample_id,
                "prediction_sample_ids": frame.sample_id,
                "invalid_policy": "raise",
            }
            metrics[name] = evaluate_regression(frame.actual, frame.predicted, **kwargs)
            if frame.station.notna().any():
                station_metrics[name] = evaluate_by_station(
                    frame.actual, frame.predicted, frame.station, **kwargs
                )
        run.save_metrics(metrics)
        if station_metrics:
            run.save_json("station_metrics", "station_metrics.json", station_metrics)
        run.save_json("fit_diagnostics", "fit_diagnostics.json", {
            "train_samples": training_samples,
            "coefficients": int(model.coef_.size),
            "intercepts": 1,
            "matrix_rank": int(model.rank_),
            "checkpoint_bytes": serialized_model_size(checkpoint),
            "timing": timing,
        })
        figure = "figures/test_regression.png"
        plot_regression_evaluation(test, run.directory / figure)
        run.register_artifact("test_regression_figure", figure)
    except (Exception, KeyboardInterrupt) as error:
        run.set_status("FAILED", failure_reason=f"{type(error).__name__}: {error}")
        raise
    run.set_status("COMPLETED")
    run.generate_report()
    return run


def main() -> None:
    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    dataset_ids = benchmark["datasets"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=dataset_ids, help="Train one gas. Default: all four.")
    args = parser.parse_args()
    config = TimeSeriesConfig(**benchmark["time_series"])
    for dataset_id in ([args.dataset] if args.dataset else dataset_ids):
        print(f"Preparing and fitting {dataset_id.upper()}...", flush=True)
        run = train_dataset(dataset_id, config)
        print(f"Completed {dataset_id.upper()}: {run.directory}", flush=True)


if __name__ == "__main__":
    main()
