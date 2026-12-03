"""Replay persisted benchmark observations through the public inference interface."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from inference import LinearSensor
from sensor_experiments import FAULT_TYPES, replay_fault, validation_intervals
from validate import verify_metrics
from utils.data_loader import load_dataset
from utils.feature_engineering import FeatureEngineer
from utils.persistence import ExperimentRun, read_predictions
from utils.preprocessing import DatasetPreprocessor
from utils.scaling import DatasetScaler
from utils.supervision import SensorSupervisor, SupervisionConfig


RUN_IDS = {
    "co": "20261130T220312-47153d6a26b3",
    "nox": "20261130T220326-0dcc2fa24450",
    "so2": "20261130T220419-bf2a37c1fc2b",
    "o3": "20261130T220739-bece8c8740e6",
}


@pytest.fixture(scope="module", params=RUN_IDS)
def benchmark(request):
    dataset_id = request.param
    root = Path(__file__).parent / "results" / dataset_id
    official = root / RUN_IDS[dataset_id] / "manifest.json"
    candidates = [official] if official.is_file() else sorted(root.glob("*/manifest.json"), reverse=True)
    for path in candidates:
        run = ExperimentRun(path.parent)
        if run.manifest["status"] == "COMPLETED" and not run.manifest["synthetic_demo"]:
            return run, read_predictions(run), load_dataset(dataset_id)
    pytest.skip(f"No completed {dataset_id} checkpoint is available.")


def observations_at(sensor, raw, row):
    dataset = sensor.dataset
    time = raw[dataset.timestamp_column]
    boundaries = sensor.manifest["split_boundaries"]["partitions"][row.partition]
    lower = pd.Timestamp(boundaries["interval_start_inclusive"])
    # The prior three hours allow a causal fill at the start of the 24-hour window.
    start = max(lower, row.timestamp - pd.Timedelta(hours=sensor.window_size - 1 + sensor.config.forward_fill_limit))
    include = time.between(start, row.timestamp)
    if dataset.station_column:
        include &= raw[dataset.station_column].eq(row.station)
    return raw.loc[include].copy()


def test_replay_without_fitting_or_target_leakage(benchmark, monkeypatch):
    run, rows, raw = benchmark

    def reject_fit(*args, **kwargs):
        pytest.fail("Inference tried to fit an estimator or transformer.")

    for owner, method in [(LinearRegression, "fit"), (FeatureEngineer, "fit"), (DatasetPreprocessor, "fit"),
                          (DatasetScaler, "fit"), (DatasetScaler, "fit_features"), (DatasetScaler, "fit_target")]:
        monkeypatch.setattr(owner, method, reject_fit)
    first = LinearSensor(run.directory)
    second = LinearSensor(run.directory)
    gas = first.dataset.dataset_id
    assert first.window_size == 24 and first.config.prediction_horizon == 0
    assert len(first.feature_names) == (14 if gas in {"co", "nox"} else 18)
    assert first.model.n_features_in_ == (336 if gas in {"co", "nox"} else 432)
    target = first.dataset.target_column
    assert all(name != target and not name.startswith(target + "_") for name in first.feature_names)
    for partition in ("validation", "test"):
        scope = rows.loc[rows.partition.eq(partition)]
        for position in (0, len(scope) // 2, len(scope) - 1):
            row = scope.iloc[position]
            history = observations_at(first, raw, row)
            estimate = first.predict_latest(history.drop(columns=target))
            assert estimate["prediction_available"]
            assert estimate["nonnegative"] == (estimate["predicted"] >= 0)
            assert estimate["target_unit"] == row.target_unit
            assert pd.Timestamp(estimate["timestamp"]) == row.timestamp
            assert estimate["station"] == (row.station if pd.notna(row.station) else None)
            np.testing.assert_allclose(estimate["predicted"], row.predicted, rtol=1e-10, atol=1e-8)
            records = json.loads(history.assign(**{target: -99999}).to_json(
                orient="records", date_format="iso", double_precision=15,
            ))
            replay = second.predict_latest(records)
            assert replay["prediction_available"]
            np.testing.assert_allclose(replay["predicted"], estimate["predicted"], atol=1e-10, rtol=1e-12)
            json.dumps(estimate, allow_nan=False)


def test_explicit_unavailability_and_station_isolation(benchmark):
    run, rows, raw = benchmark
    sensor = LinearSensor(run.directory)
    row = rows.iloc[-1]
    history = observations_at(sensor, raw, row)
    unavailable = sensor.predict_latest(history.tail(23))
    assert unavailable["reason"] == "insufficient_history"
    assert unavailable["predicted"] is None and unavailable["nonnegative"] is None
    times = history[sensor.dataset.timestamp_column]
    gap = history.loc[times.ne(times.iloc[-2])]
    assert sensor.predict_latest(gap)["reason"] == "nonhourly_window"
    feature = sensor.dataset.feature_columns[0]
    unresolved = history.assign(**{feature: np.nan})
    assert sensor.predict_latest(unresolved)["reason"] == "unresolved_inputs"
    if sensor.dataset.station_column:
        mixed = history.copy()
        mixed.loc[mixed.index[0], sensor.dataset.station_column] = "different-station"
        with pytest.raises(ValueError, match="exactly one station"):
            sensor.predict_latest(mixed)


def test_persistence_metrics_and_visualizations(benchmark):
    run, rows, _ = benchmark
    artifacts = run.manifest["artifact_paths"]
    for key in artifacts:
        run.read_artifact(key)
    assert len(verify_metrics(run, rows)) == 2
    assert "history" not in artifacts
    for key in ("test_regression_figure", "test_animation_measured_predicted", "test_animation_residuals"):
        assert run.read_artifact(key).stat().st_size > 0
    for key in ("test_animation_measured_predicted", "test_animation_residuals"):
        assert "Plotly.addFrames" in run.read_artifact(key).read_text(encoding="utf-8")


def test_batch_inference_preserves_request_order_and_availability(benchmark):
    run, rows, raw = benchmark
    sensor = LinearSensor(run.directory)
    complete = observations_at(sensor, raw, rows.iloc[-1])
    short = complete.iloc[-4:]
    estimates = sensor.predict_batch([short, complete, short])
    assert estimates[0] == estimates[2]
    assert estimates[0]["reason"] == "insufficient_history"
    assert estimates[1] == sensor.predict_latest(complete)
    assert sensor.predict_batch([]) == []


def test_validation_fault_replay_and_publication_policy(benchmark):
    _, rows, _ = benchmark
    calibration, source = validation_intervals(rows)
    assert calibration.timestamp.max() < source.timestamp.min()
    assert set(calibration.partition) == set(source.partition) == {"validation"}
    assert source.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
    pristine = source.copy(deep=True)
    for kind in FAULT_TYPES:
        trace, record = replay_fault(source, SupervisionConfig(), kind, 1)
        pd.testing.assert_series_equal(trace.predicted, pristine.predicted)
        assert trace.fault_mask.sum() == (1 if kind == "spike" else 10)
        assert record["event"]["partition"] == "validation"
    pd.testing.assert_frame_equal(source, pristine)
    blocked = source.assign(prediction_available=False)
    trace, _ = replay_fault(blocked, SupervisionConfig(), "disconnection", 1)
    assert not trace.loc[trace.fault_mask, "output_available"].any()
    state = SensorSupervisor().update(timestamp=source.timestamp.iloc[0], measured_value=10,
                                      predicted_value=8, inputs_available=True, confirmed_fault=True)
    assert state["output_source"] == "soft_sensor" and state["output_value"] == 8
