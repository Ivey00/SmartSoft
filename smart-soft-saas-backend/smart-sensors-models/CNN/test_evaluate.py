"""Synthetic and mocked tests for the CNN test-partition evaluator."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

CNN_DIRECTORY = Path(__file__).resolve().parent
if str(CNN_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CNN_DIRECTORY))

import evaluate as cnn_evaluate  # noqa: E402
from model import GasCNN  # noqa: E402
from utils.config import TimeSeriesConfig, get_dataset_config  # noqa: E402
from utils.feature_engineering import FeatureEngineer  # noqa: E402
from utils.time_series import IndexedSequenceDataset  # noqa: E402


REQUIRED_ARTIFACTS = dict(cnn_evaluate.REQUIRED_ARTIFACTS)


class FakeSourceRun:
    def __init__(self, directory, manifest=None):
        self.directory = Path(directory).resolve()
        self.manifest = manifest or valid_manifest()
        self.read_keys = []
        self.checkpoint = None
        self.status_updates = []

    def read_artifact(self, key, **kwargs):
        self.read_keys.append(key)
        return Path(self.manifest["artifact_paths"][key])

    def load_torch_checkpoint(self, *, map_location="cpu"):
        assert map_location == "cpu"
        if isinstance(self.checkpoint, Exception):
            raise self.checkpoint
        return self.checkpoint

    def set_status(self, status, **kwargs):
        self.status_updates.append(status)
        raise AssertionError("The source training run must remain untouched.")


def valid_manifest(**updates):
    manifest = {
        "model_id": "cnn",
        "dataset_id": "co",
        "status": "COMPLETED",
        "synthetic_demo": False,
        "data_origin": "raw_csv",
        "artifact_paths": dict(REQUIRED_ARTIFACTS) if "REQUIRED_ARTIFACTS" in globals() else {
            "configuration": "config.json",
            "history": "history.csv",
            "model_checkpoint": "checkpoints/model.pt",
            "training_summary": "training_summary.json",
            "preprocessing_feature_schema": "preprocessing/feature_schema.json",
            "preprocessing_metadata": "preprocessing/metadata.json",
            "preprocessing_preparation": "preprocessing/preparation.joblib",
            "preprocessing_scaler": "preprocessing/scaler.joblib",
        },
        "artifact_sha256": {"model_checkpoint": "abc123"},
        "model_hyperparameters": {"n_features": 2, "window_size": 4, "conv_channels": [32, 64]},
        "feature_names": ["sensor_a", "sensor_b"],
        "target_name": "CO(GT)",
        "target_unit": get_dataset_config("co").target_unit,
        "sampling_frequency": "1h",
        "window_size": 4,
        "prediction_horizon": 0,
        "feature_configuration": {},
        "preprocessing_configuration": {},
        "split_boundaries": {},
        "scaling_configuration": {"method": "standard", "scale_target": False},
        "training_configuration": {"batch_size": 2},
    }
    manifest.update(updates)
    return manifest


def synthetic_prepared(dataset_id, *, row_count=9, station_count=1):
    """Create a test-only partition with real shared sequence/adaptor classes."""
    dataset = get_dataset_config(dataset_id)
    feature_names = tuple(FeatureEngineer(dataset_id).get_feature_names())
    window_size = 4
    stations = [f"station-{index}" for index in range(station_count)]
    rows = []
    for station_index, station in enumerate(stations):
        for hour in range(row_count):
            values = {name: float(hour + station_index + column / 10)
                      for column, name in enumerate(feature_names)}
            values.update({
                dataset.target_column: float(2 + station_index + hour / 10),
                dataset.timestamp_column: pd.Timestamp("2024-01-01") + pd.Timedelta(hours=hour),
            })
            if dataset.station_column:
                values[dataset.station_column] = station
            rows.append(values)
    frame = pd.DataFrame(rows)
    sequence = IndexedSequenceDataset(
        frame,
        feature_names,
        dataset.target_column,
        dataset_id=dataset_id,
        partition_name="test",
        window_size=window_size,
    )
    return SimpleNamespace(
        dataset_id=dataset_id,
        target_unit=dataset.target_unit,
        feature_names=feature_names,
        config=TimeSeriesConfig(window_size=window_size),
        metadata={"preprocessing_configuration": {}},
        test=SimpleNamespace(sequences=sequence),
    )


class ZeroRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, inputs):
        assert torch.is_inference_mode_enabled()
        self.calls.append(tuple(inputs.shape))
        return torch.zeros(inputs.shape[0], dtype=inputs.dtype, device=inputs.device)


def test_load_source_run_accepts_explicit_valid_run_and_verifies_artifacts(tmp_path, monkeypatch):
    run_directory = tmp_path / "co" / "specific-run"
    run_directory.mkdir(parents=True)
    fake_run = FakeSourceRun(run_directory)
    monkeypatch.setattr(cnn_evaluate, "CNN_RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(cnn_evaluate, "ExperimentRun", lambda directory: fake_run)

    loaded = cnn_evaluate.load_source_run(str(run_directory))

    assert loaded is fake_run
    assert set(fake_run.read_keys) == set(REQUIRED_ARTIFACTS)


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"model_id": "mlp"}, "model_id"),
        ({"dataset_id": "unknown"}, "dataset_id"),
        ({"status": "RUNNING"}, "COMPLETED"),
        ({"synthetic_demo": True}, "Synthetic"),
    ],
)
def test_load_source_run_rejects_invalid_identity_or_status(tmp_path, monkeypatch, updates, message):
    run_directory = tmp_path / "co" / "specific-run"
    run_directory.mkdir(parents=True)
    fake_run = FakeSourceRun(run_directory, valid_manifest(**updates))
    monkeypatch.setattr(cnn_evaluate, "CNN_RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(cnn_evaluate, "ExperimentRun", lambda directory: fake_run)

    with pytest.raises(ValueError, match=message):
        cnn_evaluate.load_source_run(str(run_directory))


def test_load_source_run_rejects_missing_artifact_or_bad_hash(tmp_path, monkeypatch):
    run_directory = tmp_path / "co" / "specific-run"
    run_directory.mkdir(parents=True)
    manifest = valid_manifest()
    manifest["artifact_paths"].pop("model_checkpoint")
    fake_run = FakeSourceRun(run_directory, manifest)
    monkeypatch.setattr(cnn_evaluate, "CNN_RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(cnn_evaluate, "ExperimentRun", lambda directory: fake_run)

    with pytest.raises(ValueError, match="model_checkpoint"):
        cnn_evaluate.load_source_run(str(run_directory))

    manifest = valid_manifest()
    fake_run = FakeSourceRun(run_directory, manifest)

    def corrupt_read(key, **kwargs):
        if key == "model_checkpoint":
            raise ValueError("Artifact hash mismatch")
        return Path("trusted-artifact")

    fake_run.read_artifact = corrupt_read
    with pytest.raises(ValueError, match="hash mismatch"):
        cnn_evaluate.load_source_run(str(run_directory))


def test_resolve_run_directory_requires_explicit_unique_id(tmp_path, monkeypatch):
    root = tmp_path / "results"
    root.mkdir()
    monkeypatch.setattr(cnn_evaluate, "CNN_RESULTS_ROOT", root)

    with pytest.raises(FileNotFoundError, match="exactly one"):
        cnn_evaluate.resolve_run_directory("missing-run")
    (root / "co" / "same-id").mkdir(parents=True)
    (root / "nox" / "same-id").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="exactly one"):
        cnn_evaluate.resolve_run_directory("same-id")


def test_source_dataset_hash_check_rejects_changed_file(tmp_path, monkeypatch):
    source = tmp_path / "datasets" / "AirQualityUCI.csv"
    source.parent.mkdir()
    source.write_bytes(b"original")
    monkeypatch.setattr(cnn_evaluate, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cnn_evaluate, "_expected_source_paths", lambda dataset_id: [source])
    manifest = valid_manifest(raw_dataset_hashes={
        "datasets/AirQualityUCI.csv": hashlib.sha256(b"original").hexdigest(),
    })
    assert cnn_evaluate.verify_source_dataset_hashes(manifest) == {
        "datasets/AirQualityUCI.csv": hashlib.sha256(b"original").hexdigest(),
    }
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        cnn_evaluate.verify_source_dataset_hashes(manifest)


def test_prsa_hash_check_covers_all_twelve_sources_and_detects_one_change(tmp_path, monkeypatch):
    source_root = tmp_path / "datasets"
    source_root.mkdir()
    source_files = []
    recorded_hashes = {}
    for index in range(12):
        source = source_root / f"PRSA_Data_Station{index:02d}_2017.csv"
        content = f"station={index};measurements=synthetic\n".encode("utf-8")
        source.write_bytes(content)
        source_files.append(source)
        relative = source.relative_to(tmp_path).as_posix()
        recorded_hashes[relative] = hashlib.sha256(content).hexdigest()

    manifest = valid_manifest(dataset_id="so2", raw_dataset_hashes=recorded_hashes)
    monkeypatch.setattr(cnn_evaluate, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cnn_evaluate, "_expected_source_paths", lambda dataset_id: source_files)

    assert cnn_evaluate.verify_source_dataset_hashes(manifest) == recorded_hashes

    source_files[7].write_bytes(source_files[7].read_bytes() + b"changed\n")
    with pytest.raises(ValueError, match="SHA-256"):
        cnn_evaluate.verify_source_dataset_hashes(manifest)


@pytest.mark.parametrize("dataset_id", ["co", "nox", "so2", "o3"])
def test_source_hash_inventory_is_filtered_to_task_files(dataset_id, tmp_path, monkeypatch):
    source_root = tmp_path / "datasets"
    source_root.mkdir()
    air_quality = source_root / "AirQualityUCI.csv"
    air_quality.write_bytes(b"air-quality-source")
    prsa_sources = []
    all_recorded_hashes = {
        "datasets/AirQualityUCI.csv": hashlib.sha256(air_quality.read_bytes()).hexdigest(),
    }
    for index in range(12):
        source = source_root / f"PRSA_Data_Station{index:02d}_2017.csv"
        source.write_bytes(f"prsa-station-{index}".encode("utf-8"))
        prsa_sources.append(source)
        all_recorded_hashes[source.relative_to(tmp_path).as_posix()] = hashlib.sha256(
            source.read_bytes()
        ).hexdigest()

    expected_sources = [air_quality] if dataset_id in {"co", "nox"} else prsa_sources
    expected_hashes = {
        path.relative_to(tmp_path).as_posix(): all_recorded_hashes[path.relative_to(tmp_path).as_posix()]
        for path in expected_sources
    }
    manifest = valid_manifest(dataset_id=dataset_id, raw_dataset_hashes=all_recorded_hashes)
    monkeypatch.setattr(cnn_evaluate, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        cnn_evaluate,
        "_expected_source_paths",
        lambda requested_dataset: [air_quality] if requested_dataset in {"co", "nox"} else prsa_sources,
    )

    assert cnn_evaluate.verify_source_dataset_hashes(manifest) == expected_hashes


def test_resolve_run_directory_rejects_outside_and_parent_traversal_paths(tmp_path, monkeypatch):
    results_root = tmp_path / "CNN" / "results"
    results_root.mkdir(parents=True)
    outside = tmp_path / "CNN" / "outside-run"
    outside.mkdir()
    monkeypatch.setattr(cnn_evaluate, "CNN_RESULTS_ROOT", results_root)

    with pytest.raises(ValueError, match="inside CNN/results"):
        cnn_evaluate.resolve_run_directory(outside)
    with pytest.raises(ValueError, match="inside CNN/results"):
        cnn_evaluate.resolve_run_directory(results_root / ".." / "outside-run")


def test_scaler_mismatch_is_rejected():
    saved_scaler = StandardScaler().fit(np.array([[1.0, 3.0], [2.0, 5.0]]))
    rebuilt_scaler = StandardScaler().fit(np.array([[1.0, 3.0], [2.0, 5.0]]))
    saved = SimpleNamespace(method="standard", feature_names_=("a", "b"), feature_scaler_=saved_scaler)
    rebuilt = SimpleNamespace(method="standard", feature_names_=("a", "b"), feature_scaler_=rebuilt_scaler)
    cnn_evaluate._compare_scalers(saved, rebuilt)
    rebuilt_scaler.mean_[0] += 0.01
    with pytest.raises(ValueError, match="mean_"):
        cnn_evaluate._compare_scalers(saved, rebuilt)


def test_preparation_schema_and_partition_differences_are_rejected():
    dataset = get_dataset_config("co")
    names = tuple(FeatureEngineer("co").get_feature_names())
    config = TimeSeriesConfig(window_size=4)
    feature_configuration = asdict(FeatureEngineer("co").config)
    preprocessing_configuration = {
        "forward_fill_limit": 3,
        "median_fallback": False,
        "outlier_method": "rolling_hampel",
        "threshold": 3.0,
        "window_hours": 24,
        "min_history": 6,
        "outlier_policy": "flag_only",
    }
    split = {"validation_start": "2024-01-05", "test_start": "2024-01-07"}
    partitions = {
        name: {"observations": 8, "sequences": 4, "shape": [4, 4, len(names)]}
        for name in ("train", "validation", "test")
    }
    metadata = {
        "dataset_id": "co",
        "target_column": dataset.target_column,
        "target_unit": dataset.target_unit,
        "source_kind": "raw_csv",
        "feature_names": list(names),
        "feature_count": len(names),
        "time_series_configuration": asdict(config),
        "feature_configuration": feature_configuration,
        "preprocessing_configuration": preprocessing_configuration,
        "split": split,
        "partitions": partitions,
    }
    scaler = SimpleNamespace(method="standard", feature_names_=names)
    prepared = SimpleNamespace(
        dataset_id="co",
        target_column=dataset.target_column,
        target_unit=dataset.target_unit,
        feature_names=names,
        config=config,
        metadata=metadata,
        scaler=scaler,
    )
    manifest = valid_manifest(
        feature_names=list(names),
        target_name=dataset.target_column,
        target_unit=dataset.target_unit,
        window_size=4,
        feature_configuration=feature_configuration,
        preprocessing_configuration=preprocessing_configuration,
        split_boundaries=split,
        scaling_configuration={"method": "standard", "scale_target": False},
    )
    source_run = SimpleNamespace(manifest=manifest)
    fitted = {
        "config": config,
        "dataset_id": "co",
        "feature_names": names,
        "feature_engineer": SimpleNamespace(config=FeatureEngineer("co").config),
        "metadata": metadata,
        "scaler": scaler,
    }
    source_configuration = {
        "preparation": metadata,
        "model_hyperparameters": manifest["model_hyperparameters"],
        "training_configuration": manifest["training_configuration"],
    }
    schema = {
        "dataset_id": "co",
        "feature_names": list(names),
        "target_column": dataset.target_column,
        "target_unit": dataset.target_unit,
    }

    # Use distinct fitted scaler objects with identical learned values.
    fitted["scaler"] = SimpleNamespace(
        method="standard", feature_names_=names,
        feature_scaler_=StandardScaler().fit(np.arange(140, dtype=float).reshape(10, 14)),
    )
    prepared.scaler = SimpleNamespace(
        method="standard", feature_names_=names,
        feature_scaler_=StandardScaler().fit(np.arange(140, dtype=float).reshape(10, 14)),
    )
    cnn_evaluate._compare_preparation(source_run, source_configuration, metadata, schema, fitted, prepared)

    altered = dict(metadata)
    altered["partitions"] = {**partitions, "test": {**partitions["test"], "shape": [5, 4, len(names)]}}
    prepared.metadata = altered
    with pytest.raises(ValueError, match="test partition shape"):
        cnn_evaluate._compare_preparation(source_run, source_configuration, metadata, schema, fitted, prepared)


def test_load_cnn_model_loads_strict_state_dict_and_rejects_architecture_or_weights(monkeypatch):
    architecture = {"n_features": 2, "window_size": 4, "conv_channels": (32, 64)}
    reference = GasCNN(**architecture)
    manifest = valid_manifest()
    run = FakeSourceRun(".", manifest)
    run.checkpoint = {
        "architecture_configuration": architecture,
        "state_dict": reference.state_dict(),
    }
    prepared = SimpleNamespace(
        dataset_id="co",
        feature_names=("sensor_a", "sensor_b"),
        config=TimeSeriesConfig(window_size=4),
        metadata={"preprocessing_configuration": {}},
    )
    validated = []
    monkeypatch.setattr(
        cnn_evaluate,
        "validate_inference_compatibility",
        lambda *args, **kwargs: validated.append(kwargs),
    )

    model, checkpoint = cnn_evaluate.load_cnn_model(run, prepared)
    assert not model.training
    assert checkpoint["architecture_configuration"] == architecture
    assert validated[0]["input_shape"] == (1, 2, 4)
    torch.testing.assert_close(model.output.weight, reference.output.weight)

    run.checkpoint = {
        "architecture_configuration": {**architecture, "conv_channels": [16, 32]},
        "state_dict": reference.state_dict(),
    }
    with pytest.raises(ValueError, match="disagrees with the source manifest"):
        cnn_evaluate.load_cnn_model(run, prepared)

    run.checkpoint = {
        "architecture_configuration": architecture,
        "state_dict": {"invalid": torch.tensor(1)},
    }
    with pytest.raises(ValueError, match="state_dict is incompatible"):
        cnn_evaluate.load_cnn_model(run, prepared)

    run.checkpoint = {"architecture_configuration": architecture, "state_dict": None}
    with pytest.raises(ValueError, match="named tensor parameters"):
        cnn_evaluate.load_cnn_model(run, prepared)

    run.checkpoint = ValueError("Artifact hash mismatch")
    with pytest.raises(ValueError, match="hash mismatch"):
        cnn_evaluate.load_cnn_model(run, prepared)


@pytest.mark.parametrize("dataset_id, station_count", [("co", 1), ("nox", 1), ("so2", 2), ("o3", 2)])
def test_predict_test_aligns_batches_and_uses_test_partition_only(dataset_id, station_count):
    prepared = synthetic_prepared(dataset_id, station_count=station_count)
    model = ZeroRegressor()

    prediction_frame, metrics, station_metrics = cnn_evaluate.predict_test(model, prepared, batch_size=3)

    source = prepared.test.sequences
    assert len(prediction_frame) == len(source)
    assert prediction_frame["partition"].eq("test").all()
    assert prediction_frame["sample_id"].tolist() == source.sample_ids.tolist()
    np.testing.assert_array_equal(prediction_frame["actual"], source.original_target_array[source.valid_target_indices])
    np.testing.assert_array_equal(prediction_frame["timestamp"], source.target_timestamps)
    np.testing.assert_array_equal(prediction_frame["station"].to_numpy(), source.stations)
    assert all(shape[0] <= 3 for shape in model.calls)
    assert metrics["total_samples"] == len(source)
    assert metrics["status"] == "COMPLETE"
    if dataset_id in {"so2", "o3"}:
        assert station_metrics["global"] == metrics
        assert set(station_metrics["per_station"]) == {"station-0", "station-1"}
    else:
        assert station_metrics is None


def test_predict_test_rejects_bad_batch_size_or_nonfinite_predictions():
    prepared = synthetic_prepared("co")
    with pytest.raises(ValueError, match="positive integer"):
        cnn_evaluate.predict_test(ZeroRegressor(), prepared, batch_size=0)

    class InvalidRegressor(ZeroRegressor):
        def forward(self, inputs):
            return torch.full((len(inputs),), float("nan"), device=inputs.device)

    with pytest.raises(ValueError, match="Non-finite"):
        cnn_evaluate.predict_test(InvalidRegressor(), prepared, batch_size=3)


class FakeEvaluationRun:
    def __init__(self):
        self.directory = Path("new-evaluation-run")
        self.manifest = {"run_id": "evaluation-run"}
        self.saved = {}
        self.statuses = []
        self.report_generated = False

    def set_status(self, status, **kwargs):
        self.statuses.append(status)

    def save_json(self, key, relative, data):
        self.saved[key] = (relative, data)

    def save_predictions(self, frame):
        self.saved["predictions"] = frame.copy()

    def save_metrics(self, metrics):
        self.saved["metrics"] = metrics

    def save_history(self, history):
        self.saved["history"] = history.copy()

    def save_torch_checkpoint(self, state_dict, *, architecture_configuration):
        self.saved["checkpoint"] = (state_dict, architecture_configuration)

    def save_preparation(self, prepared):
        self.saved["preparation"] = prepared

    def generate_report(self):
        self.report_generated = True


def configure_evaluate_run_mocks(monkeypatch, *, result=None, prediction_error=None):
    """Patch real-run dependencies while retaining evaluate_run's lifecycle logic."""
    prepared = synthetic_prepared("co")
    source_manifest = valid_manifest()
    source_manifest.update({
        "run_id": "source-training-run",
        "artifact_sha256": {"model_checkpoint": "source-checkpoint-hash"},
        "training_configuration": {"epochs": 2, "batch_size": 4},
    })
    source = FakeSourceRun(cnn_evaluate.CNN_RESULTS_ROOT / "co" / "source-directory", source_manifest)
    source.checkpoint = {
        "state_dict": GasCNN(n_features=2, window_size=4).state_dict(),
        "architecture_configuration": {"n_features": 2, "window_size": 4, "conv_channels": (32, 64)},
    }
    result = result or FakeEvaluationRun()
    prediction_frame, metrics, station_metrics = cnn_evaluate.predict_test(ZeroRegressor(), prepared, 2)
    created_runs = []

    def make_result_run(*args, **kwargs):
        created_runs.append(result)
        return result

    monkeypatch.setattr(cnn_evaluate, "load_source_run", lambda source_id: source)
    monkeypatch.setattr(cnn_evaluate, "rebuild_and_validate_preparation", lambda run: (
        prepared,
        {"datasets/AirQualityUCI.csv": "abc"},
        {"best_epoch": 2, "best_validation_loss": 0.3},
    ))
    monkeypatch.setattr(cnn_evaluate, "load_cnn_model", lambda run, data: (ZeroRegressor(), source.checkpoint))
    if prediction_error is None:
        monkeypatch.setattr(
            cnn_evaluate,
            "predict_test",
            lambda model, data, batch_size: (prediction_frame, metrics, station_metrics),
        )
    else:
        def raise_prediction_error(*args, **kwargs):
            raise prediction_error
        monkeypatch.setattr(cnn_evaluate, "predict_test", raise_prediction_error)
    monkeypatch.setattr(cnn_evaluate, "create_experiment", make_result_run)
    monkeypatch.setattr(
        cnn_evaluate,
        "read_history",
        lambda run: pd.DataFrame({"epoch": [1], "train_loss": [1.0]}),
    )
    monkeypatch.setattr(cnn_evaluate, "read_predictions", lambda run: prediction_frame.copy())
    return source, result, created_runs, metrics, station_metrics, prediction_frame


def test_evaluate_run_saves_to_new_run_and_leaves_source_unchanged(monkeypatch):
    source, result, created_runs, metrics, station_metrics, prediction_frame = configure_evaluate_run_mocks(monkeypatch)

    returned_run, returned_metrics, returned_station_metrics = cnn_evaluate.evaluate_run("explicit-source", batch_size=2)

    assert returned_run is result
    assert created_runs == [result]
    assert returned_metrics is metrics
    assert returned_station_metrics is station_metrics
    assert result.statuses == ["RUNNING", "COMPLETED"]
    assert result.report_generated
    assert result.saved["evaluation_provenance"][1]["source_run_id"] == "source-training-run"
    assert result.saved["evaluation_configuration"][1]["partition"] == "test"
    assert result.saved["metrics"].keys() == {"test"}
    assert result.saved["predictions"]["sample_id"].tolist() == prediction_frame["sample_id"].tolist()
    assert "checkpoint" in result.saved and "preparation" in result.saved and "history" in result.saved
    assert source.status_updates == []


def test_save_failure_marks_new_evaluation_run_failed_without_touching_source(monkeypatch):
    source, result, created_runs, _, _, _ = configure_evaluate_run_mocks(monkeypatch)

    def fail_saving_provenance(*args, **kwargs):
        raise OSError("simulated artifact save failure")

    result.save_json = fail_saving_provenance
    with pytest.raises(OSError, match="simulated artifact save failure"):
        cnn_evaluate.evaluate_run("explicit-source", batch_size=2)

    assert created_runs == [result]
    assert result.statuses == ["RUNNING", "FAILED"]
    assert source.status_updates == []


def test_prediction_failure_after_new_run_creation_marks_it_failed(monkeypatch):
    source, result, created_runs, _, _, _ = configure_evaluate_run_mocks(
        monkeypatch,
        prediction_error=RuntimeError("simulated prediction failure"),
    )

    with pytest.raises(RuntimeError, match="simulated prediction failure"):
        cnn_evaluate.evaluate_run("explicit-source", batch_size=2)

    # This required lifecycle is currently not met: evaluate_run predicts before creating the run.
    assert created_runs == [result]
    assert result.statuses == ["RUNNING", "FAILED"]
    assert source.status_updates == []
