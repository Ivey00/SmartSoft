"""Synthetic contract tests for the STEP07 validation-calibration/test-evaluation path."""

from types import SimpleNamespace
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

CNN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CNN_DIR))
import step07_fault_experiments as step07
from step07_fault_experiments import (
    DEFAULT_RUN_IDS,
    _load_model,
    _build_supervision_config,
    _configured_threshold_detectors,
    _window_input_quality,
    build_argument_parser,
    calibrate_by_station,
    predict_validation,
    predict_test,
    run_experiment,
)
from utils.config import get_dataset_config
from utils.fault_simulation import inject_fault
from utils.supervision import SensorSupervisor, SupervisionConfig


@pytest.fixture
def hourly_frame():
    timestamps = pd.date_range("2024-01-01", periods=96, freq="h")
    return pd.DataFrame({
        "timestamp": timestamps,
        "station": ["A"] * 48 + ["B"] * 48,
        "gas": np.arange(96, dtype=float) + 1.0,
        "partition": "validation",
    })


@pytest.mark.parametrize("fault", ["spike", "offset", "drift", "frozen", "missing", "disconnection"])
def test_all_fault_types_modify_copy_and_preserve_alignment(hourly_frame, fault):
    frame = hourly_frame.loc[hourly_frame.station.eq("A")].copy().reset_index(drop=True)
    before = frame.copy(deep=True)
    result = inject_fault(
        frame, column="gas", fault_type=fault, start="2024-01-02 00:00",
        duration_hours=4, magnitude=2.0, random_seed=31, partition="validation",
    )
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(result.original, before)
    assert result.modified is not frame
    assert result.modified.timestamp.equals(frame.timestamp)
    assert result.fault_mask.index.equals(frame.index)
    assert result.fault_mask.sum() == (1 if fault == "spike" else 4)
    assert len(result.measurement_received) == len(frame)
    if fault == "missing":
        assert result.modified.loc[result.fault_mask, "gas"].isna().all()
    if fault == "disconnection":
        assert not result.measurement_received.loc[result.fault_mask].any()


def test_spike_is_reproducible(hourly_frame):
    args = dict(column="gas", fault_type="spike", start="2024-01-02", duration_hours=12,
                magnitude=5, random_seed=9, station="A")
    left, right = inject_fault(hourly_frame, **args), inject_fault(hourly_frame, **args)
    assert left.fault_mask.equals(right.fault_mask)
    pd.testing.assert_frame_equal(left.modified, right.modified)


def test_test_partition_is_rejected(hourly_frame):
    hourly_frame["partition"] = "test"
    with pytest.raises(ValueError, match="final test"):
        inject_fault(hourly_frame, column="gas", fault_type="offset", start="2024-01-02", partition="test")


def test_test_partition_requires_explicit_opt_in_and_test_labels(hourly_frame):
    frame = hourly_frame.loc[hourly_frame.station.eq("A")].copy()
    frame["partition"] = "test"
    result = inject_fault(frame, column="gas", fault_type="offset", start="2024-01-02",
                          partition="test", allow_test_partition=True)
    pd.testing.assert_frame_equal(frame, result.original)
    with pytest.raises(ValueError, match="labeled test"):
        inject_fault(frame.assign(partition="validation"), column="gas", fault_type="offset",
                     start="2024-01-02", partition="test", allow_test_partition=True)
    with pytest.raises(ValueError, match="partition column"):
        inject_fault(frame.drop(columns="partition"), column="gas", fault_type="offset",
                     start="2024-01-02", partition="test", allow_test_partition=True)


def test_non_increasing_fault_timestamps_are_rejected(hourly_frame):
    frame = hourly_frame.loc[hourly_frame.station.eq("A")].copy().reset_index(drop=True)
    frame.loc[[24, 25], "timestamp"] = frame.loc[[25, 24], "timestamp"].to_numpy()
    with pytest.raises(ValueError, match="chronological"):
        inject_fault(frame, column="gas", fault_type="offset", start="2024-01-02", duration_hours=4)


def test_missing_values_are_not_filled_by_injection(hourly_frame):
    frame = hourly_frame.loc[hourly_frame.station.eq("A")].copy().reset_index(drop=True)
    frame.loc[30, "gas"] = np.nan
    result = inject_fault(frame, column="gas", fault_type="offset", start="2024-01-02 06:00", duration_hours=4)
    assert np.isnan(result.modified.loc[30, "gas"])
    assert np.isnan(result.original.loc[30, "gas"])


def test_supervisor_state_is_isolated_by_station():
    supervisor = SensorSupervisor(SupervisionConfig(
        residual_threshold=3.0, persistence_observations=1, warmup_observations=1,
    ))
    start = pd.Timestamp("2024-01-01")
    alarm_a = supervisor.update(timestamp=start, measured_value=100.0, predicted_value=0.0,
                                inputs_available=True, station="A")["alarm"]
    clean_b = supervisor.update(timestamp=start, measured_value=0.0, predicted_value=0.0,
                                inputs_available=True, station="B")["alarm"]
    assert alarm_a is False  # warm-up applies independently to A
    assert clean_b is False
    next_a = supervisor.update(timestamp=start + pd.Timedelta(hours=1), measured_value=100.0,
                               predicted_value=0.0, inputs_available=True, station="A")
    next_b = supervisor.update(timestamp=start + pd.Timedelta(hours=1), measured_value=0.0,
                               predicted_value=0.0, inputs_available=True, station="B")
    assert next_a["alarm"] is True
    assert next_b["alarm"] is False
    assert next_a["confirmed_fault"] is False


def test_missing_measurement_resets_spike_history_without_bridging_gap():
    supervisor = SensorSupervisor(SupervisionConfig(
        spike_threshold=2.0, persistence_observations=1, warmup_observations=1,
    ))
    start = pd.Timestamp("2024-01-01")
    supervisor.update(
        timestamp=start, measured_value=10.0, predicted_value=10.0,
        inputs_available=True,
    )
    missing = supervisor.update(
        timestamp=start + pd.Timedelta(hours=1), measured_value=None,
        predicted_value=10.0, inputs_available=True,
    )
    first_after_gap = supervisor.update(
        timestamp=start + pd.Timedelta(hours=2), measured_value=20.0,
        predicted_value=10.0, inputs_available=True,
    )
    return_after_spike = supervisor.update(
        timestamp=start + pd.Timedelta(hours=3), measured_value=10.0,
        predicted_value=10.0, inputs_available=True,
    )

    assert missing["alarm"] is True
    assert "spike_or_step_candidate" not in first_after_gap["fault_type"]
    assert first_after_gap["alarm"] is False
    assert "spike_or_step_candidate" in return_after_spike["fault_type"]
    assert return_after_spike["alarm"] is True


def test_residual_threshold_alone_uses_calibrated_residual_center_without_cusum():
    config = _build_supervision_config(
        {"residual_threshold": 2.0, "warmup_observations": 1, "persistence_observations": 1},
        {
            "reference_mean": 10.0, "reference_std": 2.0,
            "residual_threshold": 2.0, "spike_threshold": 0.75,
        },
    )
    assert config.reference_mean == 10.0
    assert config.reference_std is None
    assert config.spike_threshold == 0.75
    assert config.cusum_k is None and config.cusum_h is None
    supervisor = SensorSupervisor(config)
    start = pd.Timestamp("2024-01-01")
    baseline = supervisor.update(timestamp=start, measured_value=10.0, predicted_value=0.0,
                                 inputs_available=True)["alarm"]
    baseline_after_warmup = supervisor.update(
        timestamp=start + pd.Timedelta(hours=1), measured_value=10.0, predicted_value=0.0,
        inputs_available=True,
    )["alarm"]
    shifted_alarm = supervisor.update(
        timestamp=start + pd.Timedelta(hours=2), measured_value=13.0, predicted_value=0.0,
        inputs_available=True,
    )["alarm"]
    assert baseline is False
    assert baseline_after_warmup is False
    assert shifted_alarm is True


def test_supervision_config_requires_a_calibrated_spike_threshold():
    with pytest.raises(ValueError, match="required in the station reference"):
        _build_supervision_config(
            {}, {"reference_mean": 0.0, "residual_threshold": 1.0},
        )


@pytest.mark.parametrize("spike_threshold", [None, 0.0, -1.0, np.inf, -np.inf, np.nan])
def test_supervision_config_rejects_invalid_calibrated_spike_threshold(spike_threshold):
    with pytest.raises(ValueError, match="finite, positive"):
        _build_supervision_config(
            {},
            {
                "reference_mean": 0.0,
                "residual_threshold": 1.0,
                "spike_threshold": spike_threshold,
            },
        )


def test_calibrated_residual_reference_keeps_neighboring_configurations_intact():
    reference = {
        "reference_mean": 4.0, "reference_std": 1.5,
        "residual_threshold": 2.5, "spike_threshold": 0.75,
    }
    no_detector = _build_supervision_config({}, reference)
    assert no_detector.reference_mean == 4.0
    assert no_detector.residual_threshold == 2.5
    assert no_detector.spike_threshold == 0.75
    assert no_detector.cusum_h is None

    cusum = _build_supervision_config({"cusum_k": 0.5, "cusum_h": 4.0}, reference)
    assert isinstance(cusum, SupervisionConfig)
    assert cusum.residual_threshold == 2.5
    assert cusum.spike_threshold == 0.75
    assert cusum.reference_mean == 4.0 and cusum.reference_std == 1.5
    assert cusum.cusum_k == 0.5 and cusum.cusum_h == 4.0

    combined = _build_supervision_config(
        {"residual_threshold": 3.0, "cusum_k": 0.5, "cusum_h": 4.0}, reference,
    )
    assert isinstance(combined, SupervisionConfig)
    assert combined.residual_threshold == 2.5
    assert combined.spike_threshold == 0.75
    assert combined.reference_mean == 4.0 and combined.cusum_h == 4.0


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ({}, []),
        ({"frozen_observations": 5}, ["frozen_range"]),
        ({"residual_threshold": 2.0}, ["residual"]),
        ({"cusum_k": 0.5, "cusum_h": 4.0}, ["cusum"]),
        ({"spike_threshold": 3.0}, ["spike_difference"]),
        ({"drift_threshold_per_hour": 0.25}, ["residual_slope"]),
        ({"frozen_tolerance": 0.1}, []),
    ],
)
def test_configured_threshold_detector_report(parameters, expected):
    assert _configured_threshold_detectors(parameters) == expected


def test_validation_prediction_ids_are_exactly_aligned(monkeypatch):
    class FixedModel(torch.nn.Module):
        def forward(self, inputs):
            return inputs[:, 0, 0]

    batches = [SimpleNamespace(
        inputs=np.array([[[1.0]], [[2.0]]], dtype=np.float32),
        original_targets=np.array([10.0, 20.0]),
        target_timestamps=np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[ns]"),
        stations=np.array([None, None], dtype=object),
        sample_ids=np.array(["id-a", "id-b"]),
        start_indices=np.array([0, 1]),
        end_indices=np.array([0, 1]),
    )]
    seq = SimpleNamespace(
        sample_ids=np.array(["id-a", "id-b"]),
        target_timestamps=batches[0].target_timestamps,
        stations=batches[0].stations,
        original_target_array=np.array([10.0, 20.0]),
        valid_target_indices=np.array([0, 1]),
        window_size=1,
    )
    dataset = get_dataset_config("co")
    observations = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        **{column: [1.0, 2.0] for column in dataset.feature_columns},
    })
    quality_mask = pd.DataFrame(False, index=observations.index, columns=dataset.feature_columns)
    engineered = SimpleNamespace(data=observations, missing_mask=quality_mask, repaired_mask=quality_mask.copy())
    prepared = SimpleNamespace(
        dataset_id="co", validation=SimpleNamespace(sequences=seq, engineered=engineered),
    )
    # Special methods are resolved on the class, so expose a minimal adapter type.
    class Adapter:
        def __len__(self):
            return 2
        def iter_batches(self, size):
            return iter(batches)
    monkeypatch.setattr("step07_fault_experiments.adapt_for_model", lambda *_: Adapter())
    result = predict_validation(prepared, FixedModel())
    assert result.sample_id.tolist() == ["id-a", "id-b"]
    assert result.actual.tolist() == [10.0, 20.0]
    assert result.predicted.tolist() == [1.0, 2.0]
    assert result.residual.tolist() == [9.0, 18.0]
    assert result.raw_inputs_complete.tolist() == [True, True]
    assert result.inputs_with_missing_values.tolist() == [False, False]
    assert result.inputs_repaired.tolist() == [False, False]


def test_test_prediction_preserves_exact_ids_timestamps_station_and_targets(monkeypatch):
    class FixedModel(torch.nn.Module):
        def forward(self, inputs):
            return inputs[:, 0, 0]

    timestamps = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[ns]")
    stations = np.array([None, None], dtype=object)
    batch = SimpleNamespace(
        inputs=np.array([[[1.0]], [[2.0]]], dtype=np.float32),
        original_targets=np.array([10.0, 20.0]), target_timestamps=timestamps,
        stations=stations, sample_ids=np.array(["test-a", "test-b"]),
        start_indices=np.array([0, 1]), end_indices=np.array([0, 1]),
    )
    sequence = SimpleNamespace(
        sample_ids=batch.sample_ids, target_timestamps=timestamps, stations=stations,
        original_target_array=np.array([10.0, 20.0]), valid_target_indices=np.array([0, 1]),
        window_size=1,
    )
    dataset = get_dataset_config("co")
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps),
        **{column: [1.0, 2.0] for column in dataset.feature_columns},
    })
    mask = pd.DataFrame(False, index=data.index, columns=dataset.feature_columns)
    prepared = SimpleNamespace(
        dataset_id="co",
        test=SimpleNamespace(sequences=sequence, engineered=SimpleNamespace(
            data=data, missing_mask=mask, repaired_mask=mask.copy(),
        )),
    )

    class Adapter:
        def __len__(self):
            return 2
        def iter_batches(self, size):
            return iter([batch])

    monkeypatch.setattr("step07_fault_experiments.adapt_for_model", lambda *_: Adapter())
    result = predict_test(prepared, FixedModel())
    assert result.sample_id.tolist() == ["test-a", "test-b"]
    assert result.timestamp.tolist() == list(pd.to_datetime(timestamps))
    assert result.station.tolist() == [None, None]
    assert result.actual.tolist() == [10.0, 20.0]
    assert result.partition.tolist() == ["test", "test"]


def _quality_fixture(dataset_id, rows):
    config = get_dataset_config(dataset_id)
    data = pd.DataFrame(rows)
    for column in config.feature_columns:
        if column not in data:
            data[column] = 1.0 if column != "wd" else "N"
    data = data[[config.timestamp_column] + ([config.station_column] if config.station_column else [])
                + list(config.feature_columns)]
    missing = pd.DataFrame(False, index=data.index, columns=config.feature_columns)
    repaired = pd.DataFrame(False, index=data.index, columns=config.feature_columns)
    return config, data, missing, repaired


def test_window_quality_clean_missing_and_repaired_states():
    config, data, missing, repaired = _quality_fixture("co", {
        "timestamp": pd.date_range("2024-01-01", periods=5, freq="h"),
    })
    missing.loc[2, config.feature_columns[0]] = True
    missing.loc[3, config.feature_columns[0]] = True
    repaired.loc[2, config.feature_columns[0]] = True
    engineered = SimpleNamespace(data=data, missing_mask=missing, repaired_mask=repaired)
    quality = _window_input_quality(
        engineered, config, [0, 1, 3], [1, 2, 4], [None, None, None], window_size=2,
    )
    assert quality["raw_inputs_complete"] == [True, False, False]
    assert quality["inputs_with_missing_values"] == [False, True, True]
    assert quality["inputs_repaired"] == [False, True, False]


def test_window_quality_unknown_when_masks_absent():
    config, data, _, _ = _quality_fixture("co", {
        "timestamp": pd.date_range("2024-01-01", periods=2, freq="h"),
    })
    quality = _window_input_quality(
        SimpleNamespace(data=data, missing_mask=None, repaired_mask=None),
        config, [0], [1], [None], window_size=2,
    )
    assert quality == {
        "raw_inputs_complete": [None],
        "inputs_with_missing_values": [None],
        "inputs_repaired": [None],
    }


def test_window_quality_sorts_station_and_time_without_crossing_stations():
    config, data, missing, repaired = _quality_fixture("so2", {
        "timestamp": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 00:00",
                                     "2024-01-01 01:00", "2024-01-01 00:00"]),
        "station": ["B", "A", "A", "B"],
    })
    missing.loc[0, config.feature_columns[0]] = True  # B at hour 01, in sorted position 3.
    repaired.loc[0, config.feature_columns[0]] = True
    engineered = SimpleNamespace(data=data, missing_mask=missing, repaired_mask=repaired)
    quality = _window_input_quality(
        engineered, config, [0, 2], [1, 3], ["A", "B"], window_size=2,
    )
    assert quality["raw_inputs_complete"] == [True, False]
    assert quality["inputs_repaired"] == [False, True]
    with pytest.raises(ValueError, match="station boundary"):
        _window_input_quality(engineered, config, [1], [2], ["A"], window_size=2)


def test_repaired_window_keeps_cnn_estimate_available_without_using_test(monkeypatch):
    dataset = get_dataset_config("co")
    times = pd.date_range("2024-02-01", periods=8, freq="h")
    test_times = times + pd.Timedelta(days=30)
    observations = pd.DataFrame({
        "timestamp": times,
        **{column: np.arange(8, dtype=float) + 1 for column in dataset.feature_columns},
        dataset.target_column: np.arange(8, dtype=float) + 10,
    })
    engineered = SimpleNamespace(data=observations)
    prepared = SimpleNamespace(
        dataset_id="co", target_column=dataset.target_column,
        train=SimpleNamespace(engineered=SimpleNamespace(data=pd.DataFrame({dataset.target_column: [1., 2., 3., 4.]})),
                              sequences=SimpleNamespace()),
        validation=SimpleNamespace(engineered=engineered, sequences=SimpleNamespace()),
        test=SimpleNamespace(engineered=SimpleNamespace(data=observations.assign(timestamp=test_times)),
                             sequences=SimpleNamespace()),
    )
    predictions = pd.DataFrame({
        "sample_id": [f"sample-{i}" for i in range(8)],
        "timestamp": times, "station": [None] * 8,
        "actual": observations[dataset.target_column].to_numpy(),
        "predicted": observations[dataset.target_column].to_numpy() - np.array([0., 1., 2., 0., 1., 2., 3., 4.]),
        "raw_inputs_complete": [True, True, True, True, False, True, True, True],
        "inputs_with_missing_values": [False, False, False, False, True, False, False, False],
        "inputs_repaired": [False, False, False, False, True, False, False, False],
    })
    predictions["residual"] = predictions["actual"] - predictions["predicted"]
    predictions["partition"] = "validation"
    test_predictions = predictions.copy()
    test_predictions["timestamp"] = test_times
    test_predictions["partition"] = "test"
    monkeypatch.setattr(step07, "prepare_dataset", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(step07, "_load_model", lambda *args, **kwargs: (object(), object()))
    monkeypatch.setattr(step07, "predict_validation", lambda *args, **kwargs: predictions.copy())
    monkeypatch.setattr(
        step07, "predict_test",
        lambda *args, **kwargs: pytest.fail("STEP07 must not predict or inject into test."),
    )
    calls = []

    class SupervisorSpy:
        def __init__(self, config):
            pass
        def update(self, **kwargs):
            calls.append(kwargs.copy())
            outcomes = [
                {"alarm": True, "fault_type": ["spike", "residual", "spike"],
                 "detection_method": ["past_difference", "cusum"], "sensor_status": "SUSPECT",
                 "output_available": False, "estimate_available": True,
                 "inputs_available": True, "confirmed_fault": False},
                {"alarm": False, "fault_type": ["ignored_without_alarm"],
                 "detection_method": ["ignored_without_alarm"], "sensor_status": "NORMAL",
                 "output_available": True, "estimate_available": True,
                 "inputs_available": True, "confirmed_fault": False},
                {"alarm": True, "fault_type": ["availability"],
                 "detection_method": ["availability"], "sensor_status": "UNAVAILABLE",
                 "output_available": False, "estimate_available": False,
                 "inputs_available": True, "confirmed_fault": False},
                {"alarm": False, "fault_type": [], "detection_method": [],
                 "sensor_status": "NORMAL", "output_available": True,
                 "estimate_available": True, "inputs_available": True, "confirmed_fault": False},
                {"alarm": True, "fault_type": ["spike"],
                 "detection_method": ["past_difference"], "sensor_status": "SUSPECT",
                 "output_available": True, "estimate_available": False,
                 "inputs_available": False, "confirmed_fault": True},
            ]
            return outcomes[len(calls) - 1]

    monkeypatch.setattr(step07, "SensorSupervisor", SupervisorSpy)
    evaluate_calls = []
    real_evaluate_fault_events = step07.evaluate_fault_events

    def evaluate_fault_events_spy(timestamps, fault_mask, alarm_mask, *,
                                  output_available=None, soft_sensor_available=None):
        evaluate_calls.append({
            "timestamps": list(timestamps),
            "fault_mask": np.asarray(fault_mask),
            "alarm_mask": np.asarray(alarm_mask),
            "output_available": np.asarray(output_available),
            "soft_sensor_available": np.asarray(soft_sensor_available),
        })
        return real_evaluate_fault_events(
            timestamps, fault_mask, alarm_mask,
            output_available=output_available,
            soft_sensor_available=soft_sensor_available,
        )

    monkeypatch.setattr(step07, "evaluate_fault_events", evaluate_fault_events_spy)
    result = step07.run_experiment(
        "co", "spike", run_id="synthetic-contract", duration_hours=1,
        magnitude_iqr_multiplier=2.0, event_start=str(times[5]),
        calibration_end=str(times[3]), evaluation_start=str(times[3]),
    )
    repaired_call = next(call for call in calls if call["timestamp"] == times[4])
    assert repaired_call["inputs_available"] is True
    assert repaired_call["predicted_value"] is not None
    station_result = result["station_results"][0]
    assert result["input_quality"]["validation_calibration"]["windows_with_repaired_values"] == 1
    assert station_result["supervision_input_availability"]["inputs_available_with_repair_observations"] == 1
    assert station_result["diagnostics"] == {
        "total_observations": 5,
        "observations_with_alarm": 3,
        "observations_without_alarm": 2,
        "alarms_by_sensor_status": {"SUSPECT": 2, "UNAVAILABLE": 1},
        "alarms_by_fault_type": {"availability": 1, "residual": 1, "spike": 2},
        "alarms_by_detection_method": {
            "availability": 1, "cusum": 1, "past_difference": 2,
        },
        "alarms_without_output": 2,
        "alarms_without_estimate": 2,
        "alarms_without_inputs": 1,
        "externally_confirmed_alarms": 1,
    }
    observations = station_result["observation_diagnostics"]
    assert len(observations) == 5
    assert len(calls) == len(group_observations := evaluate_calls[0]["timestamps"]) == 5
    assert len(observations) == len(group_observations)
    assert {
        len(evaluate_calls[0][name])
        for name in ("fault_mask", "alarm_mask", "output_available", "soft_sensor_available")
    } == {len(group_observations)}
    assert station_result["supervision_input_availability"]["inputs_available_observations"] == 4
    assert observations[0] == {
        "timestamp": times[3].isoformat(), "alarm": True,
        "fault_type": ["spike", "residual", "spike"],
        "detection_method": ["past_difference", "cusum"], "sensor_status": "SUSPECT",
        "output_available": False, "estimate_available": True,
        "inputs_available": True, "confirmed_fault": False,
    }
    assert observations[1]["fault_type"] == ["ignored_without_alarm"]
    assert "ignored_without_alarm" not in station_result["diagnostics"]["alarms_by_fault_type"]
    json.dumps(observations)
    assert {"metrics", "input_quality", "supervision_input_availability"} <= station_result.keys()


def test_default_run_ids_resolve_to_completed_compatible_checkpoints():
    for dataset_id, run_id in DEFAULT_RUN_IDS.items():
        model, run = _load_model(dataset_id, run_id)
        assert run.manifest["status"] == "COMPLETED"
        assert run.manifest["model_id"] == "cnn"
        assert model.n_features == run.manifest["model_hyperparameters"]["n_features"]


@pytest.mark.parametrize("dataset", ["so2", "o3"])
def test_cli_accepts_explicit_prsa_station(dataset):
    args = build_argument_parser().parse_args([
        "--dataset", dataset, "--fault", "spike", "--run-id", "run-id",
        "--duration-hours", "1", "--magnitude-iqr", "2",
        "--event-start", "2016-04-10", "--calibration-end", "2016-04-06",
        "--evaluation-start", "2016-04-06", "--station", "Aotizhongxin",
    ])
    assert args.stations == ["Aotizhongxin"]


def test_calibration_excludes_evaluation_period_samples():
    predictions = pd.DataFrame({
        "sample_id": ["a", "b", "c", "d"],
        "timestamp": pd.date_range("2024-01-01", periods=4, freq="h"),
        "station": [None] * 4,
        "actual": [10.0, 12.0, 14.0, 16.0],
        "residual": [0.0, 1.0, 100.0, 200.0],
        "partition": ["validation"] * 4,
    })
    refs = calibrate_by_station(
        predictions,
        calibration_end="2024-01-01 02:00",
        evaluation_start="2024-01-01 02:00",
    )
    assert refs["single_series"]["calibration_observations"] == 2
    assert refs["single_series"]["reference_mean"] == 0.5
    assert refs["single_series"]["residual_threshold"] == pytest.approx(0.5)
    assert refs["single_series"]["residual_threshold_method"] == step07.RESIDUAL_CALIBRATION_METHOD
    assert refs["single_series"]["residual_threshold_quantile"] == 0.99
    assert refs["single_series"]["calibration_partition"] == "validation"
    with pytest.raises(ValueError, match="no later"):
        calibrate_by_station(
            predictions, calibration_end="2024-01-04", evaluation_start="2024-01-02",
        )


def test_calibration_rejects_test_predictions_and_mixed_partitions():
    frame = pd.DataFrame({
        "sample_id": ["v", "t"], "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "station": [None, None], "residual": [1.0, 1e9], "partition": ["validation", "test"],
    })
    with pytest.raises(ValueError, match="validation predictions only"):
        calibrate_by_station(frame, calibration_end="2024-01-02", evaluation_start="2024-01-03")


def test_spike_calibration_rejects_when_no_consecutive_hourly_pair_exists():
    predictions = pd.DataFrame({
        "sample_id": ["a", "b"],
        "timestamp": pd.date_range("2024-01-01", periods=2, freq="2h"),
        "station": ["A", "A"],
        "actual": [10.0, 12.0],
        "residual": [0.0, 1.0],
        "partition": ["validation", "validation"],
    })
    with pytest.raises(ValueError, match="no valid consecutive hourly measurement pairs"):
        calibrate_by_station(
            predictions, calibration_end="2024-01-02", evaluation_start="2024-01-02",
        )


def test_station_residual_thresholds_are_station_specific_and_use_validation_only():
    timestamps = pd.date_range("2024-01-01", periods=4, freq="h")
    predictions = pd.DataFrame({
        "sample_id": [f"{station}-{i}" for station in ("A", "B") for i in range(4)],
        "timestamp": list(timestamps) * 2,
        "station": ["A"] * 4 + ["B"] * 4,
        "actual": [10.0, 11.0, 13.0, 16.0, 100.0, 110.0, 130.0, 160.0],
        "residual": [0.0, 1.0, 2.0, 3.0, 0.0, 10.0, 20.0, 30.0],
        "partition": ["validation"] * 8,
    })
    refs = calibrate_by_station(
        predictions, calibration_end="2024-01-05", evaluation_start="2024-01-05",
    )
    expected_a = np.quantile(np.abs(np.array([0., 1., 2., 3.]) - 1.5), 0.99)
    expected_b = np.quantile(np.abs(np.array([0., 10., 20., 30.]) - 15.0), 0.99)
    assert refs["A"]["residual_threshold"] == pytest.approx(expected_a)
    assert refs["B"]["residual_threshold"] == pytest.approx(expected_b)
    assert refs["A"]["residual_threshold"] != refs["B"]["residual_threshold"]
    assert refs["A"]["calibration_observations"] == refs["B"]["calibration_observations"] == 4
    expected_spike_a = np.quantile(np.array([1., 2., 3.]), 0.99)
    expected_spike_b = np.quantile(np.array([10., 20., 30.]), 0.99)
    assert refs["A"]["spike_threshold"] == pytest.approx(expected_spike_a)
    assert refs["B"]["spike_threshold"] == pytest.approx(expected_spike_b)
    assert refs["A"]["spike_threshold"] != refs["B"]["spike_threshold"]
    assert refs["A"]["spike_calibration_pairs"] == refs["B"]["spike_calibration_pairs"] == 3


@pytest.mark.parametrize(
    "residuals, match",
    [
        ([1.0], "at least two finite residuals"),
        ([0.0, np.nan, 2.0], "at least two finite residuals"),
        ([0.0] * 200 + [1.0, -1.0], "zero residual threshold"),
    ],
    ids=["insufficient", "non-finite", "zero-quantile"],
)
def test_invalid_residual_calibration_is_rejected(residuals, match):
    predictions = pd.DataFrame({
        "sample_id": [f"id-{i}" for i in range(len(residuals))],
        "timestamp": pd.date_range("2024-01-01", periods=len(residuals), freq="h"),
        "station": [None] * len(residuals),
        "residual": residuals,
        "partition": ["validation"] * len(residuals),
    })
    with pytest.raises(ValueError, match=match):
        calibrate_by_station(
            predictions, calibration_end="2024-02-01", evaluation_start="2024-02-01",
        )


@pytest.mark.parametrize("invalid_threshold", [0.0, np.inf, np.nan])
def test_supervision_config_rejects_invalid_calibrated_threshold(invalid_threshold):
    with pytest.raises(ValueError, match="finite, positive"):
        _build_supervision_config(
            {}, {"reference_mean": 0.0, "residual_threshold": invalid_threshold},
        )


def test_fault_before_evaluation_period_is_rejected():
    with pytest.raises(ValueError, match="before the evaluation period"):
        run_experiment(
            "co", "spike", run_id=DEFAULT_RUN_IDS["co"], duration_hours=1,
            magnitude_iqr_multiplier=2.0, event_start="2005-01-05 00:00",
            calibration_end="2005-01-06 21:00", evaluation_start="2005-01-06 21:00",
        )


def test_evaluation_uses_disjoint_validation_segment_and_never_touches_test(monkeypatch):
    dataset = get_dataset_config("co")
    validation_times = pd.date_range("2024-01-01", periods=8, freq="h")
    test_times = pd.date_range("2024-02-01", periods=8, freq="h")

    def observations(times, offset):
        frame = pd.DataFrame({
            "timestamp": times,
            **{col: np.arange(len(times), dtype=float) + offset for col in dataset.feature_columns},
            dataset.target_column: np.arange(len(times), dtype=float) + offset + 10,
        })
        return frame

    validation_data, test_data = observations(validation_times, 0), observations(test_times, 20)
    test_before = test_data.copy(deep=True)
    validation_before = validation_data.copy(deep=True)
    training_data = pd.DataFrame({dataset.target_column: np.arange(1., 11.)})
    prepared = SimpleNamespace(
        dataset_id="co", target_column=dataset.target_column,
        train=SimpleNamespace(engineered=SimpleNamespace(data=training_data), sequences=SimpleNamespace()),
        validation=SimpleNamespace(engineered=SimpleNamespace(data=validation_data), sequences=SimpleNamespace()),
        test=SimpleNamespace(engineered=SimpleNamespace(data=test_data), sequences=SimpleNamespace()),
    )

    def pred_frame(times, actual, partition, residuals):
        frame = pd.DataFrame({
            "sample_id": [f"{partition}-{i}" for i in range(len(times))],
            "timestamp": times, "station": [None] * len(times), "actual": actual,
            "predicted": actual - np.asarray(residuals, dtype=float),
            "raw_inputs_complete": [True] * len(times),
            "inputs_with_missing_values": [False] * len(times),
            "inputs_repaired": [False] * len(times), "partition": partition,
        })
        frame["residual"] = frame.actual - frame.predicted
        return frame

    validation_predictions = pred_frame(
        validation_times, validation_data[dataset.target_column], "validation", np.arange(8, dtype=float),
    )
    order = []
    monkeypatch.setattr(step07, "prepare_dataset", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(step07, "_load_model", lambda *args, **kwargs: (object(), object()))

    def validation_predict(*args, **kwargs):
        order.append("validation_prediction")
        return validation_predictions.copy()

    monkeypatch.setattr(step07, "predict_validation", validation_predict)
    monkeypatch.setattr(
        step07, "predict_test",
        lambda *args, **kwargs: pytest.fail("STEP07 must not predict or inject into test."),
    )
    real_build_config = step07._build_supervision_config
    configured_parameters = []
    configured_residual_thresholds = []
    configured_spike_thresholds = []
    supervisor_configs = []

    def build_config_spy(parameters, reference):
        configured_parameters.append(parameters.copy())
        config = real_build_config(parameters, reference)
        configured_residual_thresholds.append(config.residual_threshold)
        configured_spike_thresholds.append(config.spike_threshold)
        return config

    monkeypatch.setattr(step07, "_build_supervision_config", build_config_spy)
    real_supervisor = step07.SensorSupervisor

    def supervisor_spy(config):
        supervisor_configs.append(config)
        return real_supervisor(config)

    monkeypatch.setattr(step07, "SensorSupervisor", supervisor_spy)
    real_calibrate = step07.calibrate_by_station
    calibration_partitions = []
    calibration_sample_ids = []
    calibration_timestamps = []

    def calibrate_spy(frame, **kwargs):
        order.append("calibration")
        calibration_partitions.extend(frame.partition.unique())
        calibration_sample_ids.extend(frame.sample_id.astype(str).tolist())
        calibration_timestamps.extend(pd.to_datetime(frame.timestamp).tolist())
        return real_calibrate(frame, **kwargs)

    monkeypatch.setattr(step07, "calibrate_by_station", calibrate_spy)
    params = {"residual_threshold": None, "cusum_k": None, "cusum_h": None,
              "spike_threshold": None, "drift_threshold_per_hour": None,
              "persistence_observations": 100}
    result = run_experiment(
        "co", "spike", run_id="synthetic-contract", duration_hours=1,
        magnitude_iqr_multiplier=2.0, event_start=str(validation_times[6]),
        calibration_end=str(validation_times[5]), evaluation_start=str(validation_times[5]),
        supervision_parameters=params,
    )
    assert result["scenario_status"] == "executed"
    assert result["evaluation_partition"] == "validation"
    assert result["calibration_partition"] == "validation"
    assert order == ["validation_prediction", "calibration"]
    assert calibration_partitions == ["validation"]
    assert result["calibration_reference_by_station"]["single_series"]["calibration_partition"] == "validation"
    assert result["calibration_reference_by_station"]["single_series"]["calibration_sample_ids"] == [
        "validation-0", "validation-1", "validation-2", "validation-3", "validation-4",
    ]
    assert calibration_sample_ids == [f"validation-{i}" for i in range(8)]
    assert set(calibration_timestamps) == set(validation_times)
    assert set(result["calibration_reference_by_station"]["single_series"]["calibration_sample_ids"]) == {
        f"validation-{i}" for i in range(5)
    }
    expected_threshold = np.quantile(np.abs(np.arange(5, dtype=float) - 2.0), 0.99)
    assert result["calibration_reference_by_station"]["single_series"]["residual_threshold"] == pytest.approx(
        expected_threshold,
    )
    expected_spike_threshold = np.quantile(
        np.abs(np.diff(validation_data[dataset.target_column].to_numpy(dtype=float)[:5])),
        0.99,
    )
    calibrated_reference = result["calibration_reference_by_station"]["single_series"]
    assert calibrated_reference["spike_threshold"] == pytest.approx(expected_spike_threshold)
    assert calibrated_reference["spike_calibration_pairs"] == 4
    assert configured_spike_thresholds == [pytest.approx(expected_spike_threshold)]
    assert len(supervisor_configs) == 1
    assert supervisor_configs[0].spike_threshold == pytest.approx(
        calibrated_reference["spike_threshold"],
    )
    assert result["residual_calibration"] == {
        "method": step07.RESIDUAL_CALIBRATION_METHOD,
        "quantile": 0.99,
        "partition": "validation",
        "by_station": {"single_series": {
            "residual_threshold": pytest.approx(expected_threshold),
            "calibration_observations": 5,
        }},
    }
    assert result["spike_calibration"] == {
        "method": step07.SPIKE_CALIBRATION_METHOD,
        "quantile": 0.99,
        "partition": "validation",
        "pair_interval": "1h",
        "by_station": {"single_series": {
            "spike_threshold": calibrated_reference["spike_threshold"],
            "calibration_pairs": calibrated_reference["spike_calibration_pairs"],
        }},
    }
    assert result["alignment"]["validation_calibration_prediction_rows"] > 0
    assert result["alignment"]["evaluation_prediction_rows"] == len(validation_times)
    assert result["alignment"]["evaluation_rows_with_cnn_prediction"] > 0
    assert result["alignment"]["sample_id_unique"]
    assert result["alignment"]["timestamps_chronological_per_station"]
    assert result["injection_integrity"]["source_evaluation_unchanged"]
    assert result["injection_integrity"]["timestamps_preserved"]
    assert result["injection_integrity"]["fault_mask_index_aligned"]
    assert result["injection_integrity"]["fault_mask_timestamp_aligned"]
    assert result["injection_integrity"]["fault_mask_aligned_rows"] == 1
    assert result["confirmed_fault_count"] == 0
    assert result["supervision_parameters"] == params
    assert result["supervision_parameters_frozen"] is True
    assert configured_parameters == [params]
    assert configured_residual_thresholds == [pytest.approx(expected_threshold)]
    assert result["configured_threshold_detectors"] == ["residual", "spike_difference"]
    assert result["thresholds_configured"] is True
    metrics = result["station_results"][0]["metrics"]
    assert {"diagnostics", "observation_diagnostics", "metrics", "input_quality",
            "supervision_input_availability"} <= result["station_results"][0].keys()
    assert metrics["ground_truth_required"] is True
    assert "precision" in metrics and "recall" in metrics and "f1" in metrics
    assert metrics["f1"] == 0.0
    pd.testing.assert_frame_equal(test_data, test_before)
    pd.testing.assert_frame_equal(validation_data, validation_before)
