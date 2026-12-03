"""Evaluate one explicitly selected, completed CNN run on its test partition."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import GasCNN
from utils.config import DATASETS_DIR, PROJECT_ROOT, TimeSeriesConfig, get_dataset_config
from utils.data_pipeline import load_preparation_artifacts, prepare_dataset
from utils.data_loader import PRSA_STATIONS
from utils.metrics import evaluate_by_station, evaluate_regression
from utils.model_adapters import adapt_for_model
from utils.persistence import (
    ExperimentRun,
    create_experiment,
    read_history,
    read_predictions,
)
from utils.result_schema import safe_component, validate_inference_compatibility


CNN_RESULTS_ROOT = Path(__file__).resolve().parent / "results"
SUPPORTED_DATASETS = {"co", "nox", "so2", "o3"}
PREPARATION_ARTIFACTS = {
    "preprocessing_feature_schema": "preprocessing/feature_schema.json",
    "preprocessing_metadata": "preprocessing/metadata.json",
    "preprocessing_preparation": "preprocessing/preparation.joblib",
    "preprocessing_scaler": "preprocessing/scaler.joblib",
}
REQUIRED_ARTIFACTS = {
    **PREPARATION_ARTIFACTS,
    "configuration": "config.json",
    "history": "history.csv",
    "model_checkpoint": "checkpoints/model.pt",
    "training_summary": "training_summary.json",
}


def _json_normalize(value):
    """Normalize tuples and other JSON-compatible values for strict comparison."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def resolve_run_directory(source):
    """Resolve an explicit run directory or a unique run ID; never choose latest."""
    candidate = Path(source).expanduser()
    if candidate.exists():
        resolved = candidate.resolve()
        root = CNN_RESULTS_ROOT.resolve()
        if not resolved.is_dir() or not resolved.is_relative_to(root):
            raise ValueError("The source run directory must be inside CNN/results/<dataset>/<run_id>.")
        return resolved

    run_id = safe_component(str(source))
    matches = [
        dataset_dir / run_id
        for dataset_dir in CNN_RESULTS_ROOT.iterdir()
        if dataset_dir.is_dir() and (dataset_dir / run_id).is_dir()
    ] if CNN_RESULTS_ROOT.is_dir() else []
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Run ID {run_id!r} must identify exactly one existing CNN run; found {len(matches)}."
        )
    return matches[0].resolve()


def load_source_run(source):
    """Open and validate an explicitly named CNN training run and its artifacts."""
    directory = resolve_run_directory(source)
    run = ExperimentRun(directory)
    manifest = run.manifest
    if manifest["model_id"] != "cnn":
        raise ValueError("Source run model_id must be 'cnn'.")
    if manifest["dataset_id"] not in SUPPORTED_DATASETS:
        raise ValueError("Source run has an unsupported dataset_id.")
    if manifest["status"] != "COMPLETED":
        raise ValueError("Source CNN run must have status COMPLETED.")
    if manifest["synthetic_demo"] or manifest.get("data_origin") == "synthetic_fixture":
        raise ValueError("Synthetic runs cannot be used for final test evaluation.")

    for key, relative_path in REQUIRED_ARTIFACTS.items():
        if manifest["artifact_paths"].get(key) != relative_path:
            raise ValueError(f"Source run is missing the expected {key!r} artifact path.")
        # read_artifact verifies the registered SHA-256 and confirms the file exists.
        run.read_artifact(key)
    return run


def _expected_source_paths(dataset_id):
    dataset = get_dataset_config(dataset_id)
    if dataset.source_name == "AirQualityUCI":
        return [dataset.source_path]

    paths = sorted(DATASETS_DIR.rglob("PRSA_Data_*.csv"))
    if len(paths) != len(PRSA_STATIONS):
        raise ValueError(
            f"Expected {len(PRSA_STATIONS)} PRSA source files for reconstruction; found {len(paths)}."
        )
    return paths


def verify_source_dataset_hashes(manifest):
    """Reject missing, changed, or unrecorded source files for this task."""
    dataset_id = manifest["dataset_id"]
    recorded = manifest.get("raw_dataset_hashes", {})
    paths = _expected_source_paths(dataset_id)
    expected_keys = {path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix() for path in paths}
    if dataset_id in {"co", "nox"}:
        task_recorded = {
            key: digest for key, digest in recorded.items()
            if key == "datasets/AirQualityUCI.csv"
        }
    else:
        task_recorded = {
            key: digest for key, digest in recorded.items()
            if Path(key).name.startswith("PRSA_Data_")
        }
    if set(task_recorded) != expected_keys:
        raise ValueError("Source dataset file inventory differs from the training run manifest.")

    for path in paths:
        relative = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != task_recorded[relative]:
            raise ValueError(f"Source dataset SHA-256 differs from training run: {relative}.")
    return {path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(): task_recorded[
        path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    ] for path in paths}


def _read_json_artifact(run, key):
    return json.loads(run.read_artifact(key).read_text(encoding="utf-8"))


def _compare_scalers(saved_scaler, rebuilt_scaler):
    """Compare ordered schemas and every fitted numeric scaler parameter exactly."""
    if saved_scaler.method != rebuilt_scaler.method:
        raise ValueError("Saved and reconstructed scaler methods differ.")
    if tuple(saved_scaler.feature_names_) != tuple(rebuilt_scaler.feature_names_):
        raise ValueError("Saved and reconstructed scaler feature names/order differ.")
    saved = saved_scaler.feature_scaler_
    rebuilt = rebuilt_scaler.feature_scaler_
    if getattr(saved, "n_features_in_", None) != getattr(rebuilt, "n_features_in_", None):
        raise ValueError("Saved and reconstructed scaler feature counts differ.")
    learned_attributes = (
        "mean_", "var_", "scale_", "center_", "min_", "data_min_", "data_max_", "data_range_",
    )
    for name in learned_attributes:
        saved_has, rebuilt_has = hasattr(saved, name), hasattr(rebuilt, name)
        if saved_has != rebuilt_has:
            raise ValueError(f"Saved and reconstructed scaler parameter availability differs for {name}.")
        if saved_has and not np.array_equal(np.asarray(getattr(saved, name)), np.asarray(getattr(rebuilt, name))):
            raise ValueError(f"Saved and reconstructed scaler parameter {name} differs.")


def _compare_preparation(source_run, source_configuration, saved_metadata, saved_schema, fitted, prepared):
    """Verify saved and reconstructed preparation contracts before inference."""
    manifest = source_run.manifest
    dataset_id = manifest["dataset_id"]
    dataset = get_dataset_config(dataset_id)
    saved_config = fitted["config"]
    if not isinstance(saved_config, TimeSeriesConfig):
        raise ValueError("Saved preparation does not contain a valid TimeSeriesConfig.")
    if saved_config.scale_target:
        raise ValueError("CNN test evaluation requires the shared physical-target configuration (scale_target=False).")

    configuration_preparation = source_configuration.get("preparation")
    if _json_normalize(configuration_preparation) != _json_normalize(saved_metadata):
        raise ValueError("Saved config.json preparation metadata disagrees with preprocessing/metadata.json.")
    if (_json_normalize(source_configuration.get("model_hyperparameters"))
            != _json_normalize(manifest.get("model_hyperparameters"))
            or _json_normalize(source_configuration.get("training_configuration"))
            != _json_normalize(manifest.get("training_configuration"))):
        raise ValueError("Saved config.json model/training configuration disagrees with the source manifest.")
    if _json_normalize(fitted.get("metadata")) != _json_normalize(saved_metadata):
        raise ValueError("Loaded preparation metadata disagrees with the registered metadata artifact.")

    saved_names = list(saved_schema.get("feature_names", []))
    if (saved_schema.get("dataset_id") != dataset_id
            or saved_schema.get("target_column") != dataset.target_column
            or saved_schema.get("target_unit") != dataset.target_unit
            or saved_names != list(manifest["feature_names"])
            or saved_names != list(fitted["feature_names"])
            or saved_names != list(prepared.feature_names)):
        raise ValueError("Dataset identity, target, or ordered feature schema differs from the training run.")
    if (manifest["target_name"] != dataset.target_column or manifest["target_unit"] != dataset.target_unit
            or prepared.target_column != dataset.target_column or prepared.target_unit != dataset.target_unit):
        raise ValueError("Target name or physical unit differs from the shared task configuration.")

    expected_time_series = _json_normalize(asdict(saved_config))
    if (_json_normalize(saved_metadata.get("time_series_configuration")) != expected_time_series
            or _json_normalize(source_configuration["preparation"].get("time_series_configuration")) != expected_time_series
            or _json_normalize(prepared.metadata.get("time_series_configuration")) != expected_time_series):
        raise ValueError("Time-series configuration differs from the training run.")
    feature_config = fitted["feature_engineer"].config
    expected_feature_config = _json_normalize(asdict(feature_config))
    for actual in (
        saved_metadata.get("feature_configuration"),
        manifest.get("feature_configuration"),
        prepared.metadata.get("feature_configuration"),
    ):
        if _json_normalize(actual) != expected_feature_config:
            raise ValueError("Feature-engineering configuration differs from the training run.")
    expected_preprocessing = saved_metadata.get("preprocessing_configuration")
    if (_json_normalize(manifest.get("preprocessing_configuration")) != _json_normalize(expected_preprocessing)
            or _json_normalize(prepared.metadata.get("preprocessing_configuration")) != _json_normalize(expected_preprocessing)):
        raise ValueError("Preprocessing configuration differs from the training run.")

    saved_split = saved_metadata.get("split")
    if (_json_normalize(manifest.get("split_boundaries")) != _json_normalize(saved_split)
            or _json_normalize(prepared.metadata.get("split")) != _json_normalize(saved_split)):
        raise ValueError("Chronological partition boundaries differ from the training run.")

    saved_partitions = saved_metadata.get("partitions", {})
    rebuilt_partitions = prepared.metadata.get("partitions", {})
    for partition in ("train", "validation", "test"):
        if partition not in saved_partitions or partition not in rebuilt_partitions:
            raise ValueError(f"Missing {partition} partition metadata.")
        for key in ("observations", "sequences", "shape"):
            if _json_normalize(saved_partitions[partition].get(key)) != _json_normalize(
                rebuilt_partitions[partition].get(key)
            ):
                raise ValueError(f"Reconstructed {partition} partition {key} differs from the training run.")
    expected_scaling = {
        "method": prepared.scaler.method,
        "scale_target": saved_config.scale_target,
    }
    if _json_normalize(manifest.get("scaling_configuration")) != expected_scaling:
        raise ValueError("Scaler configuration differs from the training run.")
    _compare_scalers(fitted["scaler"], prepared.scaler)


def rebuild_and_validate_preparation(source_run):
    """Rebuild the shared dataset and reject any mismatch before model inference."""
    manifest = source_run.manifest
    hashes = verify_source_dataset_hashes(manifest)
    saved_metadata = _read_json_artifact(source_run, "preprocessing_metadata")
    saved_schema = _read_json_artifact(source_run, "preprocessing_feature_schema")
    source_configuration = _read_json_artifact(source_run, "configuration")
    summary = _read_json_artifact(source_run, "training_summary")
    if not isinstance(summary.get("best_epoch"), int) or summary["best_epoch"] < 1:
        raise ValueError("Training summary does not identify a selected validation checkpoint.")
    if not np.isfinite(summary.get("best_validation_loss", np.nan)):
        raise ValueError("Training summary has no finite best validation loss.")

    preparation_paths = [source_run.read_artifact(key) for key in PREPARATION_ARTIFACTS]
    parents = {path.parent.resolve() for path in preparation_paths}
    if len(parents) != 1:
        raise ValueError("Saved preprocessing artifacts do not share one preparation directory.")
    fitted = load_preparation_artifacts(next(iter(parents)))
    if fitted.get("dataset_id") != manifest["dataset_id"]:
        raise ValueError("Saved preparation dataset ID differs from the source run.")

    prepared = prepare_dataset(
        manifest["dataset_id"],
        config=fitted["config"],
        feature_config=fitted["feature_engineer"].config,
    )
    _compare_preparation(source_run, source_configuration, saved_metadata, saved_schema, fitted, prepared)
    return prepared, hashes, summary


def load_cnn_model(source_run, prepared):
    """Load the source state dictionary and validate its architecture and input contract."""
    manifest = source_run.manifest
    checkpoint = source_run.load_torch_checkpoint(map_location="cpu")
    if not isinstance(checkpoint, dict) or not {"state_dict", "architecture_configuration"}.issubset(checkpoint):
        raise ValueError("CNN checkpoint must contain state_dict and architecture_configuration.")
    architecture = checkpoint["architecture_configuration"]
    if not isinstance(architecture, dict):
        raise ValueError("CNN checkpoint architecture configuration must be a mapping.")
    state_dict = checkpoint["state_dict"]
    if (not isinstance(state_dict, dict) or not state_dict
            or not all(isinstance(name, str) and isinstance(value, torch.Tensor)
                       for name, value in state_dict.items())):
        raise ValueError("CNN checkpoint state_dict must contain named tensor parameters.")
    if _json_normalize(architecture) != _json_normalize(manifest.get("model_hyperparameters")):
        raise ValueError("CNN checkpoint architecture disagrees with the source manifest.")
    if set(architecture) != {"n_features", "window_size", "conv_channels"}:
        raise ValueError("CNN checkpoint architecture has missing or unexpected parameters.")
    if architecture["n_features"] != len(prepared.feature_names):
        raise ValueError("CNN checkpoint feature count disagrees with the reconstructed preparation.")
    if architecture["window_size"] != prepared.config.window_size:
        raise ValueError("CNN checkpoint window size disagrees with the reconstructed preparation.")

    model = GasCNN(**architecture).cpu()
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"CNN checkpoint state_dict is incompatible with its architecture: {exc}") from exc
    validate_inference_compatibility(
        manifest,
        dataset_id=prepared.dataset_id,
        feature_names=prepared.feature_names,
        window_size=prepared.config.window_size,
        prediction_horizon=prepared.config.prediction_horizon,
        preprocessing_configuration=prepared.metadata["preprocessing_configuration"],
        input_shape=(1, architecture["n_features"], architecture["window_size"]),
    )
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def predict_test(model, prepared, batch_size):
    """Predict test batches only and return aligned rows plus shared metrics."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    adapter = adapt_for_model(prepared.test, "cnn")
    sequences = prepared.test.sequences
    if not len(adapter):
        raise ValueError("Benchmark test partition has no accepted windows.")

    model.eval()
    predictions, actuals, timestamps, stations, prediction_ids = [], [], [], [], []
    for batch in adapter.iter_batches(batch_size):
        inputs = torch.from_numpy(np.ascontiguousarray(batch.inputs, dtype=np.float32))
        prediction = model(inputs).detach().cpu().numpy()
        targets = np.asarray(batch.original_targets, dtype=np.float64)
        target_times = np.asarray(batch.target_timestamps)
        batch_stations = np.asarray(batch.stations, dtype=object)
        ids = np.asarray(batch.sample_ids, dtype=str)
        sizes = {len(prediction), len(targets), len(target_times), len(batch_stations), len(ids)}
        if len(sizes) != 1 or prediction.shape != targets.shape:
            raise ValueError("Prediction count or shape disagrees with test targets/metadata.")
        predictions.append(prediction.astype(np.float64, copy=False))
        actuals.append(targets)
        timestamps.append(target_times)
        stations.append(batch_stations)
        prediction_ids.append(ids)

    predicted = np.concatenate(predictions)
    actual = np.concatenate(actuals)
    target_timestamps = np.concatenate(timestamps)
    station_values = np.concatenate(stations).astype(object, copy=False)
    predicted_ids = np.concatenate(prediction_ids)
    expected_ids = np.asarray(sequences.sample_ids, dtype=str)
    expected_actual = sequences.original_target_array[sequences.valid_target_indices]
    expected_timestamps = sequences.target_timestamps
    expected_stations = np.asarray(sequences.stations, dtype=object)
    if (len(predicted) != len(adapter) or not np.array_equal(predicted_ids, expected_ids)
            or len(set(predicted_ids.tolist())) != len(predicted_ids)
            or not np.array_equal(actual, expected_actual)
            or not np.array_equal(target_timestamps, expected_timestamps)
            or not np.array_equal(station_values, expected_stations)):
        raise ValueError("Test predictions, targets, timestamps, stations, or sample IDs lost alignment.")

    metric_arguments = {
        "dataset_id": prepared.dataset_id,
        "target_unit": prepared.target_unit,
        "sample_ids": expected_ids,
        "prediction_sample_ids": predicted_ids,
        "invalid_policy": "raise",
    }
    station_metrics = None
    if prepared.dataset_id in {"so2", "o3"}:
        station_metrics = evaluate_by_station(actual, predicted, station_values, **metric_arguments)
        evaluation = station_metrics["global"]
    else:
        evaluation = evaluate_regression(actual, predicted, **metric_arguments)

    predictions_frame = pd.DataFrame({
        "sample_id": predicted_ids,
        "timestamp": target_timestamps,
        "station": station_values,
        "dataset_id": prepared.dataset_id,
        "model_id": "cnn",
        "partition": "test",
        "actual": actual,
        "predicted": predicted,
        "target_unit": prepared.target_unit,
    })
    return predictions_frame, evaluation, station_metrics


def evaluate_run(source, *, batch_size=256):
    """Evaluate one explicit CNN training run and save results in a new run."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    source_run = load_source_run(source)
    prepared, source_hashes, summary = rebuild_and_validate_preparation(source_run)
    model, checkpoint = load_cnn_model(source_run, prepared)

    source_manifest = source_run.manifest
    result_run = create_experiment(
        "cnn",
        prepared.dataset_id,
        prepared=prepared,
        objective="Test-only evaluation of an explicitly selected CNN training run",
        model_hyperparameters=source_manifest["model_hyperparameters"],
        training_configuration=source_manifest["training_configuration"],
    )
    result_run.set_status("RUNNING")
    try:
        predictions, metrics, station_metrics = predict_test(model, prepared, batch_size)
        result_run.save_json("evaluation_provenance", "evaluation_provenance.json", {
            "source_run_id": source_manifest["run_id"],
            "source_run_directory": source_run.directory.relative_to(CNN_RESULTS_ROOT.resolve()).as_posix(),
            "source_checkpoint_sha256": source_manifest["artifact_sha256"]["model_checkpoint"],
            "source_dataset_sha256": source_hashes,
            "best_validation_epoch": summary["best_epoch"],
            "best_validation_mse": summary["best_validation_loss"],
            "evaluated_partition": "test",
        })
        result_run.save_json("evaluation_configuration", "evaluation_configuration.json", {
            "partition": "test",
            "batch_size": batch_size,
            "device": "cpu",
            "invalid_policy": "raise",
            "target_units": "physical",
            "checkpoint_selection": "source run's best validation checkpoint; no fitting or weight updates",
        })
        result_run.save_predictions(predictions)
        result_run.save_metrics({"test": metrics})
        if station_metrics is not None:
            result_run.save_json("test_station_metrics", "station_metrics.json", station_metrics)
        result_run.save_history(read_history(source_run))
        result_run.save_torch_checkpoint(
            checkpoint["state_dict"],
            architecture_configuration=checkpoint["architecture_configuration"],
        )
        result_run.save_preparation(prepared)

        saved_predictions = read_predictions(result_run)
        if not np.array_equal(saved_predictions["sample_id"].to_numpy(), predictions["sample_id"].to_numpy()):
            raise ValueError("Saved test prediction identifiers/order differ from evaluated samples.")
        if not np.array_equal(saved_predictions["timestamp"].to_numpy(), predictions["timestamp"].to_numpy()):
            raise ValueError("Saved test prediction timestamps differ from evaluated samples.")
        np.testing.assert_allclose(
            saved_predictions[["actual", "predicted"]].to_numpy(),
            predictions[["actual", "predicted"]].to_numpy(),
            rtol=1e-14,
            atol=1e-14,
        )
        result_run.set_status("COMPLETED")
        result_run.generate_report()
    except (Exception, KeyboardInterrupt) as error:
        result_run.set_status("FAILED", failure_reason=f"{type(error).__name__}: {error}")
        raise

    print(
        f"{prepared.dataset_id.upper()}: {result_run.directory} | "
        f"test metrics {json.dumps(metrics['metrics'], ensure_ascii=False)}",
        flush=True,
    )
    return result_run, metrics, station_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        required=True,
        help="Explicit CNN run directory or unique run ID; no automatic latest-run selection.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate_run(args.run, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
