"""Synthetic contract tests for stateful CNN inference."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest
import torch

CNN_DIRECTORY = Path(__file__).resolve().parent
if str(CNN_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CNN_DIRECTORY))

import inference as cnn_inference  # noqa: E402
from model import GasCNN  # noqa: E402
from utils.config import TimeSeriesConfig, get_dataset_config  # noqa: E402
from utils.data_pipeline import prepare_dataset  # noqa: E402
from utils.feature_engineering import FeatureEngineer  # noqa: E402
from utils.model_adapters import adapt_for_model  # noqa: E402
from utils.persistence import create_experiment  # noqa: E402


WINDOW_SIZE = 24


class FakePreprocessor:
    def __init__(self):
        self.reset_count = 0

    def transform(self, observations, *, carry_history=False):
        assert carry_history is True
        return SimpleNamespace(data=observations.copy(deep=True))

    def reset_history(self):
        self.reset_count += 1


class FakeFeatureEngineer:
    def __init__(self, dataset_id):
        self.dataset = get_dataset_config(dataset_id)
        self.config = cnn_inference.get_feature_config(dataset_id)
        self.names = tuple(FeatureEngineer(dataset_id).get_feature_names())

    def get_feature_names(self):
        return list(self.names)

    def transform(self, observations, *, history=None):
        row = observations.data.iloc[0]
        values = np.arange(len(self.names), dtype=np.float64)
        values[0] = float(row[self.dataset.feature_columns[0]])
        engineered = pd.DataFrame([values], columns=self.names)
        return SimpleNamespace(features=engineered)


class FakeScaler:
    def __init__(self, feature_names):
        self.feature_names_ = list(feature_names)
        self.target_scaler_ = None
        self.inverse_calls = []

    def transform_features(self, features):
        return features.loc[:, self.feature_names_].astype(float)

    def inverse_transform_target(self, values):
        self.inverse_calls.append(np.asarray(values).copy())
        return np.asarray(values, dtype=float) * 10.0 + 7.0


class FakeRun:
    def __init__(self, directory, manifest, checkpoint):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "preprocessing").mkdir(exist_ok=True)
        self.manifest = manifest
        self.checkpoint = checkpoint
        self.loaded_map_location = None
        self.read_keys = []

    def read_artifact(self, key):
        self.read_keys.append(key)
        return self.directory / self.manifest["artifact_paths"][key]

    def load_torch_checkpoint(self, *, map_location="cpu"):
        self.loaded_map_location = map_location
        return self.checkpoint


class RecordingModel(torch.nn.Module):
    def __init__(self, value=-2.5):
        super().__init__()
        self.value = value
        self.inputs = []

    def forward(self, inputs):
        assert torch.is_inference_mode_enabled()
        self.inputs.append(inputs.detach().clone())
        return torch.full((inputs.shape[0],), self.value, dtype=inputs.dtype, device=inputs.device)


def make_manifest(dataset_id="co", *, model_id="cnn", status="COMPLETED", synthetic=False,
                  feature_names=None, architecture=None):
    dataset = get_dataset_config(dataset_id)
    names = tuple(feature_names or FeatureEngineer(dataset_id).get_feature_names())
    architecture = architecture or {
        "n_features": len(names),
        "window_size": WINDOW_SIZE,
        "conv_channels": (4, 6),
    }
    return {
        "schema_version": "1.0",
        "run_id": "test-run",
        "model_id": model_id,
        "dataset_id": dataset_id,
        "created_at": "2026-01-01T00:00:00+00:00",
        "status": status,
        "random_seed": 42,
        "python_version": "3.11",
        "dependency_versions": {},
        "hardware": {},
        "git": {},
        "raw_dataset_hashes": {},
        "feature_names": list(names),
        "target_name": dataset.target_column,
        "target_unit": dataset.target_unit,
        "sampling_frequency": "1h",
        "window_size": WINDOW_SIZE,
        "prediction_horizon": 0,
        "split_boundaries": {},
        "preprocessing_configuration": {},
        "feature_configuration": {},
        "scaling_configuration": {"method": "standard", "scale_target": False},
        "model_hyperparameters": {
            **architecture,
            "conv_channels": list(architecture["conv_channels"]),
        },
        "training_configuration": {},
        "artifact_paths": {
            "preprocessing_feature_schema": "preprocessing/feature_schema.json",
            "preprocessing_metadata": "preprocessing/metadata.json",
            "preprocessing_preparation": "preprocessing/preparation.joblib",
            "preprocessing_scaler": "preprocessing/scaler.joblib",
            "model_checkpoint": "checkpoints/model.pt",
        },
        "synthetic_demo": synthetic,
        "objective": "synthetic inference test",
    }


@pytest.fixture
def inference_factory(tmp_path, monkeypatch):
    created = []

    def create(dataset_id="co", *, status="COMPLETED", model_id="cnn", synthetic=False,
               feature_names=None, checkpoint_architecture=None, checkpoint_model=None):
        names = tuple(feature_names or FeatureEngineer(dataset_id).get_feature_names())
        architecture = {
            "n_features": len(names),
            "window_size": WINDOW_SIZE,
            "conv_channels": (4, 6),
        }
        model_architecture = checkpoint_architecture or architecture
        base_model = checkpoint_model or GasCNN(**model_architecture)
        checkpoint = {
            "state_dict": deepcopy(base_model.state_dict()),
            "architecture_configuration": model_architecture,
        }
        manifest = make_manifest(
            dataset_id,
            model_id=model_id,
            status=status,
            synthetic=synthetic,
            feature_names=names,
            architecture=architecture,
        )
        run = FakeRun(tmp_path / f"{dataset_id}-{len(created)}", manifest, checkpoint)
        preprocessor = FakePreprocessor()
        engineer = FakeFeatureEngineer(dataset_id)
        scaler = FakeScaler(names)
        fitted = {
            "dataset_id": dataset_id,
            "preprocessor": preprocessor,
            "feature_engineer": engineer,
            "scaler": scaler,
            "feature_names": names,
            "config": TimeSeriesConfig(),
            "metadata": {"preprocessing_configuration": {}},
        }
        monkeypatch.setattr(cnn_inference, "ExperimentRun", lambda directory: run)
        monkeypatch.setattr(cnn_inference, "load_preparation_artifacts", lambda directory: fitted)
        instance = cnn_inference.CNNInference(run.directory)
        created.append((instance, run, fitted))
        return instance, run, fitted

    return create


def packet(dataset_id="co", *, first_value=1.0, extra=None):
    dataset = get_dataset_config(dataset_id)
    measurements = {name: 2.0 for name in dataset.feature_columns}
    measurements[dataset.feature_columns[0]] = first_value
    if extra:
        measurements.update(extra)
    return measurements


def add_hours(instance, dataset_id="co", *, start="2024-01-01", count=1, station=None,
              skip_hours=0, first_value=1.0, extra=None):
    result = None
    first = pd.Timestamp(start)
    for hour in range(count):
        moment = first + pd.Timedelta(hours=hour + skip_hours)
        result = instance.update(
            timestamp=moment,
            measurements=packet(dataset_id, first_value=first_value, extra=extra),
            station=station,
        )
    return result


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"status": "RUNNING"}, "completed real CNN"),
        ({"status": "CREATED"}, "completed real CNN"),
        ({"status": "FAILED"}, "completed real CNN"),
        ({"synthetic": True}, "completed real CNN"),
        ({"model_id": "mlp"}, "completed real CNN"),
    ],
)
def test_rejects_incomplete_failed_synthetic_or_other_model_run(inference_factory, kwargs, message):
    # Constructor rejects identity/status before it needs preparation artifacts.
    with pytest.raises(ValueError, match=message):
        inference_factory(**kwargs)


def test_loads_completed_cnn_checkpoint_and_preparation(inference_factory):
    instance, run, fitted = inference_factory()

    assert run.loaded_map_location == "cpu"
    assert set(run.read_keys) == {
        "preprocessing_feature_schema",
        "preprocessing_metadata",
        "preprocessing_preparation",
        "preprocessing_scaler",
    }
    assert instance.dataset_id == "co"
    assert instance.feature_names == fitted["feature_names"]
    assert instance.window_size == WINDOW_SIZE
    assert not instance.model.training
    assert len(instance.model.state_dict()) > 0


def test_rejects_checkpoint_with_incompatible_state_dict(inference_factory):
    wrong_model = GasCNN(n_features=13, window_size=WINDOW_SIZE, conv_channels=(4, 6))

    with pytest.raises(ValueError, match="state_dict is incompatible"):
        inference_factory(checkpoint_model=wrong_model)


def test_rejects_preparation_feature_schema_in_wrong_order(inference_factory):
    names = tuple(reversed(FeatureEngineer("co").get_feature_names()))

    with pytest.raises(ValueError, match="feature order"):
        inference_factory(feature_names=names)


def test_returns_warming_up_until_full_24_hour_window(inference_factory):
    instance, _, _ = inference_factory()

    result = add_hours(instance, count=WINDOW_SIZE - 1)

    assert result["status"] == "warming_up"
    assert result["prediction"] is None
    assert result["window_observations"] == WINDOW_SIZE - 1


def test_predicts_after_24_consecutive_hours_with_exact_cnn_shape(inference_factory):
    instance, _, _ = inference_factory()
    model = RecordingModel(value=3.25)
    instance.model = model.eval()

    result = add_hours(instance, count=WINDOW_SIZE)

    assert result["status"] == "prediction_available"
    assert result["prediction"] == pytest.approx(3.25)
    assert len(model.inputs) == 1
    assert tuple(model.inputs[0].shape) == (1, len(instance.feature_names), WINDOW_SIZE)
    assert model.inputs[0].dtype == torch.float32


def test_inverse_transforms_prediction_when_saved_target_scaler_is_used(inference_factory):
    instance, _, fitted = inference_factory()
    fitted["scaler"].target_scaler_ = object()
    model = RecordingModel(value=2.0)
    instance.model = model.eval()

    result = add_hours(instance, count=WINDOW_SIZE)

    assert result["prediction"] == pytest.approx(27.0)
    np.testing.assert_array_equal(fitted["scaler"].inverse_calls, [np.array([2.0])])


def test_real_target_value_is_ignored_as_a_model_input(inference_factory):
    first, _, _ = inference_factory()
    second, _, _ = inference_factory()
    first_model, second_model = RecordingModel(), RecordingModel()
    first.model = first_model.eval()
    second.model = second_model.eval()
    data = packet("co")

    add_hours(first, count=WINDOW_SIZE, extra={"CO(GT)": -1000.0})
    add_hours(second, count=WINDOW_SIZE, extra={"CO(GT)": 999999.0})

    assert len(first_model.inputs) == len(second_model.inputs) == 1
    torch.testing.assert_close(first_model.inputs[0], second_model.inputs[0])
    assert "CO(GT)" not in first.feature_names


def test_prsa_station_windows_are_independent(inference_factory):
    instance, _, _ = inference_factory("so2")

    for hour in range(23):
        timestamp = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=hour)
        instance.update(timestamp=timestamp, measurements=packet("so2"), station="station-a")
        station_b = instance.update(timestamp=timestamp, measurements=packet("so2"), station="station-b")
    assert station_b["status"] == "warming_up"
    assert station_b["window_observations"] == 23

    ready_a = instance.update(
        timestamp=pd.Timestamp("2024-01-01") + pd.Timedelta(hours=23),
        measurements=packet("so2"),
        station="station-a",
    )
    assert len(instance._streams["station-b"]["vectors"]) == 23
    ready_b = instance.update(
        timestamp=pd.Timestamp("2024-01-01") + pd.Timedelta(hours=23),
        measurements=packet("so2"),
        station="station-b",
    )
    assert ready_a["status"] == "prediction_available"
    assert ready_b["status"] == "prediction_available"
    assert ready_a["station"] == "station-a"
    assert ready_b["station"] == "station-b"


def test_missing_hour_resets_window(inference_factory):
    instance, _, _ = inference_factory()
    add_hours(instance, count=WINDOW_SIZE - 1)

    result = instance.update(
        timestamp=pd.Timestamp("2024-01-01") + pd.Timedelta(hours=WINDOW_SIZE),
        measurements=packet(),
    )

    assert result["status"] == "warming_up"
    assert result["window_observations"] == 1


def test_rejects_non_increasing_and_non_hour_aligned_timestamps(inference_factory):
    instance, _, _ = inference_factory()
    first_time = pd.Timestamp("2024-01-01")
    instance.update(timestamp=first_time, measurements=packet())

    with pytest.raises(ValueError, match="strictly increase"):
        instance.update(timestamp=first_time, measurements=packet())
    with pytest.raises(ValueError, match="hour-aligned"):
        instance.update(timestamp="2024-01-01 01:30", measurements=packet())


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_non_finite_features_make_prediction_unavailable_until_window_recovers(
    inference_factory, bad_value
):
    instance, _, _ = inference_factory()
    model = RecordingModel(value=1.0)
    instance.model = model.eval()
    add_hours(instance, count=WINDOW_SIZE - 1)

    result = instance.update(
        timestamp=pd.Timestamp("2024-01-01") + pd.Timedelta(hours=WINDOW_SIZE - 1),
        measurements=packet(first_value=bad_value),
    )
    assert result["status"] == "input_unavailable"
    assert result["prediction"] is None

    recovered = None
    for hour in range(WINDOW_SIZE, 2 * WINDOW_SIZE):
        recovered = instance.update(
            timestamp=pd.Timestamp("2024-01-01") + pd.Timedelta(hours=hour),
            measurements=packet(),
        )
    assert recovered["status"] == "prediction_available"


def test_prediction_is_not_clipped_or_replaced_by_fallback(inference_factory):
    instance, _, _ = inference_factory()
    instance.model = RecordingModel(value=-17.125).eval()

    result = add_hours(instance, count=WINDOW_SIZE)

    assert result["prediction"] == pytest.approx(-17.125)


def test_reset_clears_window_and_preprocessor_stream_history(inference_factory):
    instance, _, fitted = inference_factory()
    add_hours(instance, count=WINDOW_SIZE - 1)

    instance.reset()
    result = instance.update(timestamp="2024-01-02 00:00", measurements=packet())

    assert result["status"] == "warming_up"
    assert result["window_observations"] == 1
    assert instance.preprocessor.reset_count == 1


def integration_frame(dataset_id, *, timestamp_count=300, station_names=(), gap_index=265):
    """Create ordered, finite source observations with one gap in the test interval."""
    dataset = get_dataset_config(dataset_id)
    stations = tuple(station_names) if dataset.station_column else (None,)
    rows = []
    start = pd.Timestamp("2024-01-01")
    compass = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    for station_index, station in enumerate(stations):
        for position in range(timestamp_count):
            # Skip one elapsed hour after gap_index; the index remains stable for split setup.
            elapsed_hours = position + int(position >= gap_index)
            row = {
                name: float(10 + station_index * 4 + position * 0.03 + column * 0.7)
                for column, name in enumerate(dataset.feature_columns)
                if name not in dataset.categorical_columns
            }
            for name in dataset.categorical_columns:
                row[name] = compass[(position + station_index * 2) % len(compass)]
            row[dataset.target_column] = float(1.0 + station_index + position * 0.01)
            row[dataset.timestamp_column] = start + pd.Timedelta(hours=elapsed_hours)
            if dataset.station_column:
                row[dataset.station_column] = station
            rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ([dataset.station_column] if dataset.station_column else []) + [dataset.timestamp_column],
        kind="stable",
    ).reset_index(drop=True)


def make_real_inference(dataset_id, source_frame, tmp_path):
    """Prepare and persist a synthetic run using the real shared utilities."""
    prepared = prepare_dataset(
        dataset_id,
        config=TimeSeriesConfig(),
        dataframe=source_frame,
    )
    assert tuple(prepared.feature_names) == tuple(prepared.feature_engineer.get_feature_names())
    architecture = {
        "n_features": len(prepared.feature_names),
        "window_size": prepared.config.window_size,
        "conv_channels": (4, 6),
    }
    model = GasCNN(**architecture).cpu()
    run = create_experiment(
        "cnn",
        dataset_id,
        root=tmp_path / "real-runs",
        prepared=prepared,
        model_hyperparameters=architecture,
        training_configuration={"device": "cpu", "purpose": "synthetic integration fixture"},
    )
    run.save_torch_checkpoint(model.state_dict(), architecture_configuration=architecture)
    run.save_preparation(prepared)
    run.set_status("RUNNING")
    run.set_status("COMPLETED")
    return prepared, cnn_inference.CNNInference(run.directory)


def assert_stream_windows_match_batch(prepared, inference, raw_frame):
    """Compare every model window against the real shared CNN batch adapter."""
    assert tuple(inference.feature_names) == tuple(prepared.feature_names)
    assert tuple(prepared.test.engineered.feature_names) == tuple(inference.feature_names)

    batch_adapter = adapt_for_model(prepared.test, "cnn")
    batch = batch_adapter.materialize()
    expected = {}
    for index, inputs in enumerate(batch.inputs):
        station = batch.stations[index]
        station_key = "single_series" if pd.isna(station) else str(station)
        key = (pd.Timestamp(batch.endpoint_timestamps[index]), station_key)
        expected[key] = inputs

    observed = {}
    captured_inputs = []

    def capture_model_input(_module, arguments):
        captured_inputs.append(arguments[0].detach().cpu().numpy().copy())

    hook = inference.model.register_forward_pre_hook(capture_model_input)
    try:
        dataset = get_dataset_config(prepared.dataset_id)
        test_timestamps = set(prepared.test.preprocessing.data[dataset.timestamp_column])
        events = raw_frame.loc[raw_frame[dataset.timestamp_column].isin(test_timestamps)].sort_values(
            ([dataset.timestamp_column, dataset.station_column]
             if dataset.station_column else [dataset.timestamp_column]),
            kind="stable",
        )
        for _, row in events.iterrows():
            station = row[dataset.station_column] if dataset.station_column else None
            measurements = {name: row[name] for name in dataset.feature_columns}
            result = inference.update(
                timestamp=row[dataset.timestamp_column],
                measurements=measurements,
                station=station,
            )
            if result["prediction"] is not None:
                key = (pd.Timestamp(result["timestamp"]), station or "single_series")
                observed[key] = len(observed)
    finally:
        hook.remove()

    assert observed.keys() == expected.keys()
    assert len(captured_inputs) == len(expected)
    for position, key in enumerate(observed):
        actual_window = captured_inputs[position][0]
        assert actual_window.shape == (len(prepared.feature_names), WINDOW_SIZE)
        # The adapter exposes (N, features, time); compare exact values and order.
        np.testing.assert_allclose(actual_window, expected[key], rtol=0, atol=1e-6)

    assert len(expected) > 0
    return observed, expected


def test_real_shared_batch_and_stream_features_match_for_co_with_gap(tmp_path):
    raw = integration_frame("co")
    prepared, inference = make_real_inference("co", raw, tmp_path)
    observed, expected = assert_stream_windows_match_batch(prepared, inference, raw)

    # The gap is inside the final chronological partition. Its preceding
    # fragment is shorter than a full window; only the uninterrupted tail yields windows.
    first_test_time = prepared.test.preprocessing.data["timestamp"].min()
    gap_time = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=266)
    assert first_test_time < gap_time
    assert all(key[0] >= gap_time + pd.Timedelta(hours=WINDOW_SIZE - 1) for key in expected)
    assert observed.keys() == expected.keys()


def test_real_shared_batch_and_stream_features_match_for_alternating_prsa_stations(tmp_path):
    raw = integration_frame("so2", station_names=("station-a", "station-b"))
    prepared, inference = make_real_inference("so2", raw, tmp_path)
    observed, expected = assert_stream_windows_match_batch(prepared, inference, raw)

    stations = {station for _, station in expected}
    assert stations == {"station-a", "station-b"}
    gap_time = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=266)
    assert all(key[0] >= gap_time + pd.Timedelta(hours=WINDOW_SIZE - 1) for key in expected)
    # Identical endpoints retain separate station contexts and produce different
    # windows because the synthetic source measurements have station offsets.
    common_endpoints = {
        timestamp for timestamp, station in expected
        if (timestamp, "station-a") in expected and (timestamp, "station-b") in expected
    }
    assert common_endpoints
    for timestamp in common_endpoints:
        station_a = expected[(timestamp, "station-a")]
        station_b = expected[(timestamp, "station-b")]
        assert not np.array_equal(station_a, station_b)
    assert observed.keys() == expected.keys()
