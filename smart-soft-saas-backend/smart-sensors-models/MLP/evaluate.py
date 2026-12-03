"""Evaluate the validation-selected MLP checkpoints on the fixed benchmark test sets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import GasMLP
from optimize import BENCHMARK_FIELDS, read_trial
from utils.animations import animate_predictions, animate_residuals, export_html
from utils.config import PROJECT_ROOT, TimeSeriesConfig
from utils.data_pipeline import prepare_dataset
from utils.metrics import evaluate_by_station, evaluate_regression
from utils.model_adapters import adapt_for_model
from utils.persistence import ExperimentRun, create_experiment, read_history, read_predictions
from utils.result_schema import safe_component, validate_inference_compatibility
from utils.visualization import plot_regression_evaluation, plot_station_errors


SELECTION_RUNS = {
    "co": "20261130T201606-a8141675101b",
    "nox": "20261130T201611-24b7b65a91a9",
    "so2": "20261130T201749-242b8ecef319",
    "o3": "20261130T201951-e05f5a807c90",
}


def load_selection(dataset_id):
    results = Path(__file__).resolve().parent / "results" / dataset_id
    selection_run = ExperimentRun(results / SELECTION_RUNS[dataset_id])
    selection = json.loads(selection_run.read_artifact("optimization_summary").read_text(encoding="utf-8"))
    if selection["dataset_id"] != dataset_id or selection["selection_metric"] != "validation_loss":
        raise ValueError("Expected a validation selection report for this gas.")

    trials = []
    for record in selection["trials"]:
        run = ExperimentRun(results / safe_component(record["run_id"]))
        trial = read_trial(record["configuration_id"], run)
        if run.manifest["dataset_id"] != dataset_id or run.manifest["model_id"] != "mlp":
            raise ValueError("Selection references a run for another model or gas.")
        trials.append(trial)

    winner = min(trials, key=lambda trial: trial["best_validation_loss"])
    if winner["run_id"] != selection["selected_run_id"]:
        raise ValueError("Selection does not match the minimum recorded validation loss.")
    return ExperimentRun(results / winner["run_id"]), winner


@torch.inference_mode()
def predict_test(model, prepared, batch_size):
    return predict_partition(model, prepared, batch_size, "test")


@torch.inference_mode()
def predict_partition(model, prepared, batch_size, partition):
    segment = prepared.partitions[partition]
    sequences = segment.sequences
    adapter = adapt_for_model(segment, "mlp")
    if not len(adapter):
        raise ValueError(f"Benchmark {partition} partition has no accepted windows.")
    model.eval()
    values, identifiers = [], []
    for batch in adapter.iter_batches(batch_size):
        prediction = model(torch.from_numpy(batch.inputs)).numpy()
        if prediction.shape != batch.sample_ids.shape:
            raise ValueError("Every prediction must have exactly one sample ID.")
        values.append(prediction)
        identifiers.append(batch.sample_ids)

    predicted = np.concatenate(values).astype(np.float64)
    prediction_ids = np.concatenate(identifiers)
    sample_ids = sequences.sample_ids
    actual = sequences.original_target_array[sequences.valid_target_indices]
    evaluation_args = dict(dataset_id=prepared.dataset_id, target_unit=prepared.target_unit,
                           sample_ids=sample_ids, prediction_sample_ids=prediction_ids, invalid_policy="raise")
    station_metrics = None
    if prepared.dataset_id in {"so2", "o3"}:
        station_metrics = evaluate_by_station(actual, predicted, sequences.stations, **evaluation_args)
        evaluation = station_metrics["global"]
    else:
        evaluation = evaluate_regression(actual, predicted, **evaluation_args)

    predictions = pd.DataFrame({
        "sample_id": prediction_ids, "timestamp": sequences.target_timestamps, "station": sequences.stations,
        "dataset_id": prepared.dataset_id, "model_id": "mlp", "partition": partition,
        "actual": actual, "predicted": predicted, "target_unit": prepared.target_unit,
    })
    return predictions, evaluation, station_metrics


def save_displays(run, predictions, include_station_figure):
    regression_path = "figures/test_regression.png"
    plot_regression_evaluation(predictions, run.directory / regression_path)
    run.register_artifact("test_regression_figure", regression_path)

    station = None
    if include_station_figure:
        station_path = "figures/test_station_errors.png"
        plot_station_errors(predictions, run.directory / station_path)
        run.register_artifact("test_station_figure", station_path)
        station = str(predictions["station"].value_counts().idxmax())

    for name, animate in (("predictions", animate_predictions), ("residuals", animate_residuals)):
        figure = animate(predictions, station=station, max_frames=48)
        relative = f"animations/test_{name}.html"
        export_html(figure, run.directory / relative)
        run.register_artifact(f"test_{name}_animation", relative)
    run.save_json("display_configuration", "display_configuration.json", {
        "animation_station": station, "animation_max_frames": 48,
        "animation_window_hours": 72, "metrics_use_all_benchmark_test_samples": True,
    })


def evaluate_dataset(dataset_id, config):
    source, winner = load_selection(dataset_id)
    source_config = json.loads(source.read_artifact("configuration").read_text(encoding="utf-8"))
    prepared = prepare_dataset(dataset_id, config=config)
    if source_config["preparation"]["time_series_configuration"] != prepared.metadata["time_series_configuration"]:
        raise ValueError("Selected run and final evaluation use different benchmark configurations.")
    if config.scale_target:
        raise ValueError("The fixed benchmark uses unscaled physical targets.")

    checkpoint = source.load_torch_checkpoint()
    model = GasMLP(**checkpoint["architecture_configuration"])
    model.load_state_dict(checkpoint["state_dict"])
    validate_inference_compatibility(
        source.manifest, dataset_id=dataset_id, feature_names=prepared.feature_names,
        window_size=config.window_size, prediction_horizon=config.prediction_horizon,
        preprocessing_configuration=prepared.metadata["preprocessing_configuration"],
        input_shape=(1, model.input_dim),
    )

    run = create_experiment(
        "mlp", dataset_id, prepared=prepared, objective="Final test evaluation of the validation-selected MLP",
        model_hyperparameters=source.manifest["model_hyperparameters"],
        training_configuration=source.manifest["training_configuration"],
    )
    run.set_status("RUNNING")
    try:
        if any(run.manifest[key] != source.manifest[key] for key in BENCHMARK_FIELDS):
            raise ValueError("Benchmark data or preparation differs from the selected training run.")
        run.save_json("evaluation_provenance", "evaluation_provenance.json", {
            "partition": "test", "selection_metric": "validation_loss", "inference_device": "cpu",
            "source_run_id": source.manifest["run_id"], "selection_run_id": SELECTION_RUNS[dataset_id],
            "source_checkpoint_sha256": source.manifest["artifact_sha256"]["model_checkpoint"],
            "best_validation_epoch": winner["best_epoch"], "best_validation_mse": winner["best_validation_loss"],
            "inference_batch_size": winner["training_configuration"]["batch_size"],
        })
        predictions, metrics, station_metrics = predict_test(model, prepared, winner["training_configuration"]["batch_size"])
        run.save_predictions(predictions)
        run.save_metrics({"test": metrics})
        if station_metrics is not None:
            run.save_json("test_station_metrics", "station_metrics.json", station_metrics)
        run.save_history(read_history(source))
        run.save_torch_checkpoint(checkpoint["state_dict"], architecture_configuration=checkpoint["architecture_configuration"])
        run.save_preparation(prepared)
        saved = read_predictions(run)
        np.testing.assert_array_equal(saved["sample_id"].to_numpy(), predictions["sample_id"].to_numpy())
        np.testing.assert_allclose(saved[["actual", "predicted"]], predictions[["actual", "predicted"]], rtol=1e-14, atol=1e-14)
        save_displays(run, saved, include_station_figure=station_metrics is not None)
    except (Exception, KeyboardInterrupt) as error:
        run.set_status("FAILED", failure_reason=f"{type(error).__name__}: {error}")
        raise
    run.set_status("COMPLETED")
    run.generate_report()
    print(f"{dataset_id.upper()}: {run.directory} | {json.dumps(metrics['metrics'])}", flush=True)


def main():
    benchmark = json.loads((PROJECT_ROOT / "configs" / "shared_benchmark.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=benchmark["datasets"], nargs="+", default=benchmark["datasets"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = TimeSeriesConfig(**benchmark["time_series"])
    for dataset_id in args.dataset:
        evaluate_dataset(dataset_id, config)


if __name__ == "__main__":
    main()
