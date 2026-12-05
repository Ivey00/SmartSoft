"""CNN integration for shared synthetic sensor-fault supervision experiments.

This module never trains a model. It calibrates and evaluates disjoint time
segments of validation; the final test partition is never fault-injected.
Artifacts are written only when ``run_experiment`` is explicitly asked to do so.
All fault labels are synthetic and are not evidence of real sensor failures.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

CNN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CNN_DIR.parents[2]
BACKEND_DIR = PROJECT_ROOT / "smart-soft-saas-backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from model import GasCNN
from utils.config import TimeSeriesConfig, get_dataset_config
from utils.data_pipeline import prepare_dataset
from utils.data_loader import PRSA_STATIONS
from utils.fault_simulation import inject_fault
from utils.model_adapters import adapt_for_model
from utils.persistence import ExperimentRun
from utils.supervision import (
    SensorSupervisor,
    SupervisionConfig,
    calibrate_residual_reference,
    evaluate_fault_events,
)


FAULT_TYPES = ("spike", "offset", "drift", "frozen", "missing", "disconnection")
DATASET_IDS = ("co", "nox", "so2", "o3")
RESIDUAL_THRESHOLD_QUANTILE = 0.99
RESIDUAL_CALIBRATION_METHOD = "validation_abs_centered_residual_quantile"
SPIKE_THRESHOLD_QUANTILE = 0.99
SPIKE_CALIBRATION_METHOD = "validation_hourly_abs_measurement_difference_quantile"
DEFAULT_RUN_IDS = {
    "co": "20261201T175923-ad8334b212cf",
    "nox": "20261201T202157-0a91e017ad0a",
    "so2": "20261201T233726-636889c227fc",
    "o3": "20261202T060541-2d9efe16daaa",
}
DEFAULT_CALIBRATION_END = {
    "co": "2005-01-06 21:00:00",
    "nox": "2005-01-06 21:00:00",
    "so2": "2016-02-01 00:00:00",
    "o3": "2016-02-01 00:00:00",
}
DEFAULT_EVALUATION_START = {
    "co": "2005-01-20 00:00:00", "nox": "2005-01-20 00:00:00",
    "so2": "2016-03-01 00:00:00", "o3": "2016-03-01 00:00:00",
}


@dataclass(frozen=True)
class FaultExperimentConfig:
    """Explicit, mutable-at-construction experiment choices.

    Amplitudes are IQR multipliers, estimated from finite TRAIN labels only.
    The defaults are a prototype plan, not validated physical fault magnitudes.
    Thresholds default to disabled; choose them scientifically before interpreting
    alarms. Setting CUSUM h requires explicit k and uses calibrated mean/std.
    """

    datasets: tuple[str, ...] = DATASET_IDS
    fault_types: tuple[str, ...] = FAULT_TYPES
    durations_hours: dict[str, tuple[int, ...]] = field(default_factory=lambda: {
        "spike": (1,), "offset": (6, 24, 72), "drift": (24, 72, 168),
        "frozen": (6, 24, 72), "missing": (1, 6, 24), "disconnection": (1, 6, 24),
    })
    magnitude_iqr_multipliers: dict[str, tuple[float, ...]] = field(default_factory=lambda: {
        "spike": (2.0, 4.0), "offset": (0.5, 1.0, 2.0), "drift": (0.5, 1.0, 2.0),
        "frozen": (0.0,), "missing": (0.0,), "disconnection": (0.0,),
    })
    calibration_end: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CALIBRATION_END))
    evaluation_start: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_EVALUATION_START))
    run_ids: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_RUN_IDS))
    stations: tuple[str, ...] | None = None  # None means all PRSA stations, each isolated.
    random_seeds: tuple[int, ...] = (42,)
    event_start: dict[str, str] = field(default_factory=lambda: {
        "co": "2005-01-25 00:00:00", "nox": "2005-01-25 00:00:00",
        "so2": "2016-03-15 00:00:00", "o3": "2016-03-15 00:00:00",
    })
    supervisor: dict[str, Any] = field(default_factory=lambda: {
        "residual_threshold": None, "cusum_k": None, "cusum_h": None,
        "spike_threshold": None, "drift_threshold_per_hour": None,
        "frozen_observations": None, "frozen_tolerance": 0.0,
        "persistence_observations": 2, "warmup_observations": 3,
        "recovery_observations": 3, "drift_window": 6,
        "timeout_hours": 2.0, "alarm_reset_policy": "on_alarm",
    })

    def validate(self) -> None:
        if not self.datasets or set(self.datasets) - set(DATASET_IDS):
            raise ValueError("datasets must be a nonempty subset of co, nox, so2, o3.")
        if not self.fault_types or set(self.fault_types) - set(FAULT_TYPES):
            raise ValueError("fault_types must be a nonempty subset of the six supported faults.")
        if not self.random_seeds or any(not isinstance(seed, int) or seed < 0 for seed in self.random_seeds):
            raise ValueError("At least one nonnegative integer random seed is required.")
        for fault in self.fault_types:
            if not self.durations_hours.get(fault) or any(hours < 1 for hours in self.durations_hours[fault]):
                raise ValueError(f"Positive duration_hours are required for {fault}.")
            if fault == "drift" and any(hours < 2 for hours in self.durations_hours[fault]):
                raise ValueError("Drift durations must be at least two hours.")
            if not self.magnitude_iqr_multipliers.get(fault):
                raise ValueError(f"Explicit IQR multipliers are required for {fault}.")
        if self.supervisor.get("cusum_h") is not None and self.supervisor.get("cusum_k") is None:
            raise ValueError("CUSUM h requires an explicitly configured CUSUM k.")


class _ResidualReferenceConfig:
    """Expose a calibrated residual center without enabling the CUSUM detector.

    ``SensorSupervisor.update`` only reads configuration attributes. The shared
    ``SupervisionConfig`` validation couples reference_mean/reference_std to a
    complete CUSUM setup, so this local read-only view supplies just the
    calibrated mean while delegating every other setting unchanged.
    """

    def __init__(self, base: SupervisionConfig, reference_mean: float) -> None:
        self._base = base
        self.reference_mean = float(reference_mean)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _build_supervision_config(
    parameters: dict[str, Any], reference: dict[str, Any],
) -> SupervisionConfig | _ResidualReferenceConfig:
    """Build the supervisor config with validation-calibrated thresholds."""
    configured_k, configured_h = parameters.get("cusum_k"), parameters.get("cusum_h")
    if (configured_k is None) != (configured_h is None):
        raise ValueError("Configure both CUSUM k and h, or leave both disabled.")

    config_values = dict(parameters)
    config_values.pop("reference_mean", None)
    config_values.pop("reference_std", None)
    config_values.pop("reference_scope", None)

    residual_threshold = reference.get("residual_threshold")
    if (
        residual_threshold is None
        or not np.isfinite(residual_threshold)
        or residual_threshold <= 0
    ):
        raise ValueError(
            "A finite, positive validation-calibrated residual threshold is required."
        )
    config_values["residual_threshold"] = float(residual_threshold)

    if "spike_threshold" not in reference:
        raise ValueError(
            "A validation-calibrated spike threshold is required in the station reference."
        )
    spike_threshold = reference["spike_threshold"]
    if (
        spike_threshold is None
        or not np.isfinite(spike_threshold)
        or spike_threshold <= 0
    ):
        raise ValueError(
            "A finite, positive validation-calibrated spike threshold is required."
        )
    config_values["spike_threshold"] = float(spike_threshold)

    if configured_k is not None:
        config_values.update({
            "reference_mean": reference["reference_mean"],
            "reference_std": reference["reference_std"],
            "reference_scope": "calibration",
        })
        return SupervisionConfig(**config_values)

    base = SupervisionConfig(**config_values)
    if base.residual_threshold is not None:
        return _ResidualReferenceConfig(base, reference["reference_mean"])
    return base

def _configured_threshold_detectors(parameters: dict[str, Any]) -> list[str]:
    """List explicitly enabled statistical detector thresholds."""
    detectors = (
        ("residual_threshold", "residual"),
        ("cusum_h", "cusum"),
        ("spike_threshold", "spike_difference"),
        ("drift_threshold_per_hour", "residual_slope"),
        ("frozen_observations", "frozen_range"),
    )
    return [label for key, label in detectors if parameters.get(key) is not None]


def load_benchmark_config() -> tuple[dict[str, Any], TimeSeriesConfig]:
    """Load the shared benchmark JSON and return its validated time config."""
    path = PROJECT_ROOT / "configs" / "shared_benchmark.json"
    benchmark = json.loads(path.read_text(encoding="utf-8"))
    return benchmark, TimeSeriesConfig(**benchmark["time_series"])


def _load_model(dataset_id: str, run_id: str) -> tuple[GasCNN, ExperimentRun]:
    run_path = CNN_DIR / "results" / dataset_id / run_id
    run = ExperimentRun(run_path)
    manifest = run.manifest
    if (manifest["model_id"] != "cnn" or manifest["dataset_id"] != dataset_id
            or manifest["status"] != "COMPLETED" or manifest["synthetic_demo"]):
        raise ValueError(f"{run_path} is not a completed real CNN run for {dataset_id}.")
    checkpoint = run.load_torch_checkpoint(map_location="cpu")
    architecture = dict(checkpoint["architecture_configuration"])
    # JSON manifests encode tuples as arrays; torch checkpoints preserve tuples.
    # JSON normalization removes this representation-only difference while
    # retaining a strict comparison of every key and value.
    checkpoint_architecture_json = json.loads(json.dumps(architecture, allow_nan=False))
    manifest_architecture_json = json.loads(json.dumps(manifest["model_hyperparameters"], allow_nan=False))
    if checkpoint_architecture_json != manifest_architecture_json:
        raise ValueError("Checkpoint architecture disagrees with its manifest.")
    architecture["conv_channels"] = tuple(architecture["conv_channels"])
    model = GasCNN(**architecture).cpu()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, run


def _window_input_quality(
    engineered: Any,
    dataset_config: Any,
    start_indices: Any,
    end_indices: Any,
    stations: Any,
    *,
    window_size: int,
) -> dict[str, list[bool | None]]:
    """Summarize original missingness/repairs for windows in sequence-array order.

    Sequence indices address the sorted dataframe positions used by
    ``IndexedSequenceDataset`` (station, then timestamp). Masks keep the
    engineered dataframe's original index, so they are reordered by those
    dataframe index labels before positional window slices are taken.
    """
    frame = engineered.data
    raw_columns = list(dataset_config.feature_columns)
    station_column = dataset_config.station_column
    sort_columns = ([station_column] if station_column else []) + [dataset_config.timestamp_column]
    if frame.index.has_duplicates or frame.duplicated(sort_columns).any():
        raise ValueError("Input-quality metadata requires unique observation indices and timestamps per station.")
    ordered = frame.sort_values(sort_columns, kind="stable")
    row_index = ordered.index
    count = len(ordered)
    starts = np.asarray(start_indices)
    ends = np.asarray(end_indices)
    batch_stations = np.asarray(stations, dtype=object)
    if starts.ndim != 1 or ends.ndim != 1 or len(starts) != len(ends) or len(starts) != len(batch_stations):
        raise ValueError("Window indices and station metadata must be aligned one-dimensional arrays.")
    if (not np.issubdtype(starts.dtype, np.integer) or not np.issubdtype(ends.dtype, np.integer)
            or np.any(starts < 0) or np.any(ends >= count)
            or np.any(ends - starts + 1 != window_size)):
        raise ValueError("Window indices do not match sorted observations and configured window size.")

    def ordered_mask(name: str) -> np.ndarray | None:
        mask = getattr(engineered, name, None)
        if mask is None:
            return None
        if (not isinstance(mask, pd.DataFrame) or not mask.index.equals(frame.index)
                or list(mask.columns) != raw_columns):
            raise ValueError(f"{name} must align exactly with engineered observations and configured raw inputs.")
        if mask.isna().any().any() or not all(pd.api.types.is_bool_dtype(dtype) for dtype in mask.dtypes):
            raise TypeError(f"{name} must contain boolean values without missing entries.")
        return mask.loc[row_index, raw_columns].to_numpy(dtype=bool)

    missing = ordered_mask("missing_mask")
    repaired = ordered_mask("repaired_mask")
    ordered_stations = (ordered[station_column].to_numpy(dtype=object)
                        if station_column else np.full(count, None, dtype=object))
    raw_complete_values: list[bool | None] = []
    missing_values: list[bool | None] = []
    repaired_values: list[bool | None] = []
    for start, end, batch_station in zip(starts.astype(int), ends.astype(int), batch_stations):
        positions = np.arange(start, end + 1)
        window_stations = ordered_stations[positions]
        if station_column and np.any(window_stations != batch_station):
            raise ValueError("A CNN window crosses a station boundary or disagrees with sequence station metadata.")
        timestamps = pd.DatetimeIndex(ordered.iloc[start:end + 1][dataset_config.timestamp_column])
        if timestamps.to_series().diff().iloc[1:].ne(pd.Timedelta(dataset_config.sampling_frequency)).any():
            raise ValueError("A CNN window crosses a temporal gap in sorted observations.")
        if missing is None:
            raw_complete_values.append(None)
            missing_values.append(None)
        else:
            contains_missing = bool(missing[positions].any())
            missing_values.append(contains_missing)
            raw_complete_values.append(not contains_missing)
        repaired_values.append(None if repaired is None else bool(repaired[positions].any()))
    return {
        "raw_inputs_complete": raw_complete_values,
        "inputs_with_missing_values": missing_values,
        "inputs_repaired": repaired_values,
    }


def _input_quality_summary(rows: pd.DataFrame) -> dict[str, Any]:
    """Count window-level quality states without treating unknown as complete."""
    windows = rows.loc[rows.sample_id.notna()].copy() if "sample_id" in rows else rows.copy()
    complete = windows.get("raw_inputs_complete", pd.Series(index=windows.index, dtype=object))
    missing = windows.get("inputs_with_missing_values", pd.Series(index=windows.index, dtype=object))
    repaired = windows.get("inputs_repaired", pd.Series(index=windows.index, dtype=object))
    known_quality = complete.notna() & repaired.notna()
    summary = {
        "window_count": int(len(windows)),
        "raw_inputs_complete_windows": int(complete.eq(True).sum()),
        "windows_with_missing_values": int(missing.eq(True).sum()),
        "windows_with_repaired_values": int(repaired.eq(True).sum()),
        "quality_unknown_windows": int((~known_quality).sum()),
        "raw_completeness_unknown_windows": int(complete.isna().sum()),
        "repair_status_unknown_windows": int(repaired.isna().sum()),
    }
    if "station" in windows:
        summary["per_station"] = {
            _station_key(station): _input_quality_summary(group.drop(columns="station"))
            for station, group in windows.groupby("station", dropna=False, sort=False)
        }
    return summary


@torch.inference_mode()
def _predict_partition(
    prepared: Any, model: GasCNN, partition_name: str, *, batch_size: int = 256,
) -> pd.DataFrame:
    """Predict one named partition while preserving canonical sequence identity."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if partition_name not in {"validation", "test"}:
        raise ValueError("CNN prediction is restricted to validation or test partitions.")
    partition = getattr(prepared, partition_name)
    adapter = adapt_for_model(partition, "cnn")
    if not len(adapter):
        raise ValueError(f"{partition_name.title()} contains no accepted CNN windows.")
    frames = []
    dataset_config = get_dataset_config(prepared.dataset_id)
    window_size = partition.sequences.window_size
    model.eval()
    for batch in adapter.iter_batches(batch_size):
        inputs = torch.from_numpy(np.ascontiguousarray(batch.inputs, dtype=np.float32))
        prediction = model(inputs).detach().cpu().numpy().astype(np.float64, copy=False)
        actual = np.asarray(batch.original_targets, dtype=np.float64)
        timestamps = np.asarray(batch.target_timestamps)
        stations = np.asarray(batch.stations, dtype=object)
        sample_ids = np.asarray(batch.sample_ids, dtype=str)
        quality = _window_input_quality(
            partition.engineered, dataset_config,
            batch.start_indices, batch.end_indices, stations,
            window_size=window_size,
        )
        if not (len(prediction) == len(actual) == len(timestamps) == len(stations) == len(sample_ids)):
            raise ValueError(f"CNN outputs and {partition_name} metadata are not aligned.")
        frames.append(pd.DataFrame({
            "sample_id": sample_ids, "timestamp": pd.to_datetime(timestamps),
            "station": stations, "actual": actual, "predicted": prediction,
            "partition": partition_name,
            **quality,
        }))
    result = pd.concat(frames, ignore_index=True)
    source = partition.sequences
    if (result.sample_id.duplicated().any()
            or not np.array_equal(result.sample_id.to_numpy(), np.asarray(source.sample_ids, dtype=str))
            or not np.array_equal(result.timestamp.to_numpy(dtype="datetime64[ns]"), source.target_timestamps.astype("datetime64[ns]"))
            or not np.array_equal(result.station.to_numpy(dtype=object), np.asarray(source.stations, dtype=object))
            or not np.array_equal(result.actual.to_numpy(), source.original_target_array[source.valid_target_indices])):
        raise ValueError(f"{partition_name.title()} predictions lost exact sample/timestamp/station/target alignment.")
    result["residual"] = result["actual"] - result["predicted"]
    if not np.isfinite(result[["actual", "predicted", "residual"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{partition_name.title()} prediction alignment contains non-finite target values.")
    result.attrs["input_quality_summary"] = _input_quality_summary(result)
    return result


def predict_validation(prepared: Any, model: GasCNN, *, batch_size: int = 256) -> pd.DataFrame:
    """Predict clean validation windows for calibration."""
    return _predict_partition(prepared, model, "validation", batch_size=batch_size)


def predict_test(prepared: Any, model: GasCNN, *, batch_size: int = 256) -> pd.DataFrame:
    """Predict untouched test windows for final fault evaluation."""
    return _predict_partition(prepared, model, "test", batch_size=batch_size)


def _station_key(value: Any) -> str:
    return "single_series" if value is None or pd.isna(value) else str(value)


def train_iqr(prepared: Any, station: str | None = None) -> float:
    """Return target IQR from finite training labels, optionally one station."""
    seq = prepared.train.sequences
    training = prepared.train.engineered.data
    target_column = prepared.target_column
    values = training[target_column].to_numpy(dtype=float, na_value=np.nan)
    stations = (training["station"].to_numpy(dtype=object)
                if "station" in training else np.full(len(training), "single_series", dtype=object))
    if station is not None:
        values = values[stations == station]
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError(f"Insufficient finite training targets for IQR, station={station!r}.")
    q25, q75 = np.quantile(values, [0.25, 0.75])
    if not np.isfinite(q75 - q25) or q75 <= q25:
        raise ValueError(f"Training target IQR is not positive, station={station!r}.")
    return float(q75 - q25)


def calibrate_by_station(
    predictions: pd.DataFrame, *, calibration_end: str, evaluation_start: str,
) -> dict[str, dict[str, Any]]:
    """Calibrate residual and hourly spike thresholds on validation only."""
    if (
        "partition" not in predictions
        or predictions.empty
        or not predictions.partition.eq("validation").all()
    ):
        raise ValueError("Residual calibration accepts validation predictions only.")

    cutoff = pd.Timestamp(calibration_end)
    eval_start = pd.Timestamp(evaluation_start)
    if cutoff > eval_start:
        raise ValueError("Calibration must end no later than the evaluation start.")

    calibration = predictions.loc[
        (predictions.timestamp < cutoff)
        & (predictions.timestamp < eval_start)
    ].copy()
    if calibration.empty:
        raise ValueError("Calibration period contains no aligned validation predictions.")

    references = {}
    for station, group in calibration.groupby("station", dropna=False, sort=False):
        key = _station_key(station)

        # Residual threshold: same validation-only calibration as before.
        residuals = group.residual.to_numpy(dtype=float)
        reference = calibrate_residual_reference(
            residuals, partition="calibration",
        )
        centered_absolute_residuals = np.abs(
            residuals - reference["reference_mean"]
        )
        if not np.isfinite(centered_absolute_residuals).all():
            raise ValueError(
                f"Station {key} has non-finite calibration residual deviations."
            )

        residual_threshold = float(np.quantile(
            centered_absolute_residuals, RESIDUAL_THRESHOLD_QUANTILE,
        ))
        if not np.isfinite(residual_threshold) or residual_threshold <= 0:
            raise ValueError(
                f"Station {key} has an insufficient or zero residual threshold at "
                f"quantile {RESIDUAL_THRESHOLD_QUANTILE}; no threshold was invented."
            )

        # Spike threshold: differences between finite measurements exactly one hour apart.
        if "actual" not in group.columns:
            raise ValueError(
                f"Station {key} has no actual measurements for spike calibration."
            )

        measurements = group[["timestamp", "actual"]].copy()
        measurements["timestamp"] = pd.to_datetime(
            measurements["timestamp"], errors="coerce",
        )
        measurements["actual"] = pd.to_numeric(
            measurements["actual"], errors="coerce",
        )
        measurements = measurements.loc[
            measurements["timestamp"].notna()
            & np.isfinite(measurements["actual"].to_numpy(dtype=float))
        ].sort_values("timestamp", kind="stable")

        time_deltas = measurements["timestamp"].diff()
        measurement_differences = measurements["actual"].diff().abs()
        valid_hourly_pairs = (
            time_deltas.eq(pd.Timedelta(hours=1))
            & np.isfinite(measurement_differences.to_numpy(dtype=float))
        )
        hourly_differences = measurement_differences.loc[
            valid_hourly_pairs
        ].to_numpy(dtype=float)

        if hourly_differences.size == 0:
            raise ValueError(
                f"Station {key} has no valid consecutive hourly measurement pairs "
                "for spike calibration."
            )

        spike_threshold = float(np.quantile(
            hourly_differences, SPIKE_THRESHOLD_QUANTILE,
        ))
        if not np.isfinite(spike_threshold) or spike_threshold <= 0:
            raise ValueError(
                f"Station {key} has an insufficient or zero spike threshold at "
                f"quantile {SPIKE_THRESHOLD_QUANTILE}; no threshold was invented."
            )

        references[key] = {
            **reference,
            "residual_threshold": residual_threshold,
            "residual_threshold_method": RESIDUAL_CALIBRATION_METHOD,
            "residual_threshold_quantile": RESIDUAL_THRESHOLD_QUANTILE,
            "spike_threshold": spike_threshold,
            "spike_threshold_method": SPIKE_CALIBRATION_METHOD,
            "spike_threshold_quantile": SPIKE_THRESHOLD_QUANTILE,
            "spike_calibration_pairs": int(hourly_differences.size),
            "calibration_partition": "validation",
            "calibration_sample_ids": group.sample_id.astype(str).tolist(),
        }

    return references

def run_experiment(
    dataset_id: str,
    fault_type: str,
    *,
    run_id: str,
    duration_hours: int,
    magnitude_iqr_multiplier: float,
    event_start: str,
    calibration_end: str,
    evaluation_start: str,
    random_seed: int = 42,
    stations: tuple[str, ...] | None = None,
    supervision_parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calibrate early validation data and evaluate a later validation scenario.

    Synthetic fault injection is restricted to the validation partition. The
    final test partition is neither predicted nor modified by this experiment.
    """
    if dataset_id not in DATASET_IDS or fault_type not in FAULT_TYPES:
        raise ValueError("Unsupported dataset or fault type.")
    if duration_hours < 1 or (fault_type == "drift" and duration_hours < 2):
        raise ValueError("Invalid duration for this fault type.")
    if magnitude_iqr_multiplier < 0 or not np.isfinite(magnitude_iqr_multiplier):
        raise ValueError("IQR multiplier must be finite and nonnegative.")
    if pd.Timestamp(event_start) < pd.Timestamp(evaluation_start):
        raise ValueError("Fault injection cannot start before the evaluation period.")
    if pd.Timestamp(calibration_end) > pd.Timestamp(evaluation_start):
        raise ValueError("Calibration cannot include any sample from the evaluation period.")
    benchmark, ts_config = load_benchmark_config()
    if dataset_id not in benchmark["datasets"]:
        raise ValueError("Dataset is not listed in shared benchmark configuration.")
    data_config = get_dataset_config(dataset_id)
    if data_config.station_column and (stations is None or len(stations) != 1):
        raise ValueError("Run PRSA experiments one station at a time; each needs its own IQR and supervisor.")
    prepared = prepare_dataset(dataset_id, config=ts_config)
    model, _ = _load_model(dataset_id, run_id)
    calibration_predictions = predict_validation(prepared, model)
    references = calibrate_by_station(
        calibration_predictions, calibration_end=calibration_end, evaluation_start=evaluation_start,
    )
    # The evaluation segment is later in validation and starts after calibration.
    # Do not access the final test partition in STEP07.
    predictions = calibration_predictions.copy(deep=True)
    test_data = prepared.validation.engineered.data.copy(deep=True)
    if "partition" in test_data and not test_data["partition"].eq("validation").all():
        raise ValueError("Prepared validation observations contain conflicting partition labels.")
    test_data["partition"] = "validation"
    if data_config.station_column:
        selected_stations = set(stations) if stations is not None else set(test_data.station.unique())
        if not selected_stations.issubset(set(test_data.station.unique())):
            raise ValueError("Requested PRSA station is absent from validation.")
        test_data = test_data.loc[test_data.station.isin(selected_stations)].copy(deep=True)
        pred = predictions.loc[predictions.station.isin(selected_stations)].copy()
    else:
        if stations not in (None, ("single_series",)):
            raise ValueError("AirQualityUCI has one single_series stream and no station selector.")
        pred = predictions.copy()
    iqr = train_iqr(prepared, stations[0] if data_config.station_column else None)
    amplitude = iqr * magnitude_iqr_multiplier
    injection = inject_fault(
        test_data, column=data_config.target_column, fault_type=fault_type,
        start=event_start, duration_hours=duration_hours, magnitude=amplitude,
        station=(stations[0] if stations and data_config.station_column and len(stations) == 1 else None),
        random_seed=random_seed, partition="validation", allow_test_partition=False,
    )
    if not injection.original.index.equals(test_data.index):
        raise ValueError("Fault injector did not preserve test row identity.")
    if not test_data.equals(injection.original):
        raise AssertionError("Fault injection modified its source test dataframe.")
    injected_frame = injection.modified.copy(deep=True)
    injected_frame["fault_mask"] = injection.fault_mask.reindex(injected_frame.index).to_numpy(dtype=bool)
    injected_frame["measurement_received"] = injection.measurement_received.reindex(injected_frame.index).to_numpy(dtype=bool)
    keys = ["timestamp"] + (["station"] if data_config.station_column else [])
    if injected_frame.duplicated(keys).any() or pred.duplicated(keys).any():
        raise ValueError("Timestamp/station keys must uniquely identify observations and predictions.")
    joined = injected_frame.merge(
        pred[keys + ["sample_id", "actual", "predicted", "raw_inputs_complete",
                     "inputs_with_missing_values", "inputs_repaired"]].rename(columns={"actual": "cnn_actual"}),
        on=keys, how="left", validate="one_to_one", sort=False,
    )
    original_aligned = injection.original.merge(
        pred[keys + ["sample_id", "actual"]].rename(columns={"actual": "cnn_actual"}),
        on=keys, how="inner", validate="one_to_one", sort=False,
    )
    if not np.array_equal(
        original_aligned[data_config.target_column].to_numpy(dtype=float),
        original_aligned["cnn_actual"].to_numpy(dtype=float),
    ):
        raise ValueError("CNN sample IDs do not align with original target measurements by timestamp/station.")
    joined["timestamp"] = pd.to_datetime(joined.timestamp)
    joined = joined.loc[joined.timestamp >= pd.Timestamp(evaluation_start)].sort_values(keys, kind="stable")
    params = dict(supervision_parameters or {})
    if params.get("residual_threshold") is not None:
        raise ValueError("residual_threshold is calibrated per station from validation; do not supply it manually.")
    if params.get("spike_threshold") is not None:
        raise ValueError(
            "spike_threshold is calibrated per station from validation; "
            "do not supply it manually."
        )
    unsupported_detectors = [
        key for key in ("cusum_k", "cusum_h",
                        "drift_threshold_per_hour", "frozen_observations")
        if params.get(key) is not None
    ]
    if unsupported_detectors:
        raise ValueError(
            "STEP07 currently enables only validation-calibrated residual and spike-difference detectors; "
            f"disable uncalibrated detectors: {', '.join(unsupported_detectors)}."
        )
    results = []
    confirmed_fault_count = 0
    for station_value, group in joined.groupby("station", dropna=False, sort=False) if data_config.station_column else [("single_series", joined)]:
        station_key = _station_key(station_value)
        reference = references.get(station_key)
        if reference is None:
            raise ValueError(f"No clean calibration reference for station {station_key}.")
        config = _build_supervision_config(params, reference)
        supervisor = SensorSupervisor(config)
        alarms, outputs, soft_available, inputs_available_rows = [], [], [], []
        observation_diagnostics = []
        for _, row in group.iterrows():
            predicted = row["predicted"] if pd.notna(row["predicted"]) else None
            measured = row[data_config.target_column]
            measured = measured if pd.notna(measured) and np.isfinite(measured) else None
            outcome = supervisor.update(
                timestamp=row["timestamp"], measured_value=measured, predicted_value=predicted,
                inputs_available=predicted is not None,
                measurement_received=bool(row["measurement_received"]),
                station=station_key,
            )
            if outcome["confirmed_fault"]:
                confirmed_fault_count += 1
            alarm = bool(outcome["alarm"])
            output_available = bool(outcome["output_available"])
            estimate_available = bool(outcome["estimate_available"])
            inputs_available = bool(outcome["inputs_available"])
            alarms.append(alarm)
            outputs.append(output_available)
            soft_available.append(estimate_available)
            inputs_available_rows.append(inputs_available)
            observation_diagnostics.append({
                "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
                "alarm": alarm,
                "fault_type": [str(value) for value in (outcome["fault_type"] or [])],
                "detection_method": [str(value) for value in (outcome["detection_method"] or [])],
                "sensor_status": str(outcome["sensor_status"]),
                "output_available": output_available,
                "estimate_available": estimate_available,
                "inputs_available": inputs_available,
                "confirmed_fault": bool(outcome["confirmed_fault"]),
            })
        event_result = evaluate_fault_events(
            group["timestamp"], group["fault_mask"].to_numpy(dtype=bool), np.asarray(alarms, dtype=bool),
            output_available=np.asarray(outputs, dtype=bool),
            soft_sensor_available=np.asarray(soft_available, dtype=bool),
        )
        prediction_windows = group.loc[group.sample_id.notna()]
        alarm_observations = [item for item in observation_diagnostics if item["alarm"]]

        def alarm_counts_by(field: str, *, values_are_lists: bool = False) -> dict[str, int]:
            counts: dict[str, int] = {}
            for item in alarm_observations:
                values = item[field] if values_are_lists else [item[field]]
                for value in set(values):
                    counts[value] = counts.get(value, 0) + 1
            return dict(sorted(counts.items()))

        diagnostics = {
            "total_observations": len(observation_diagnostics),
            "observations_with_alarm": len(alarm_observations),
            "observations_without_alarm": len(observation_diagnostics) - len(alarm_observations),
            "alarms_by_sensor_status": alarm_counts_by("sensor_status"),
            "alarms_by_fault_type": alarm_counts_by("fault_type", values_are_lists=True),
            "alarms_by_detection_method": alarm_counts_by("detection_method", values_are_lists=True),
            "alarms_without_output": sum(not item["output_available"] for item in alarm_observations),
            "alarms_without_estimate": sum(not item["estimate_available"] for item in alarm_observations),
            "alarms_without_inputs": sum(not item["inputs_available"] for item in alarm_observations),
            "externally_confirmed_alarms": sum(item["confirmed_fault"] for item in alarm_observations),
        }
        results.append({
            "station": station_key,
            "metrics": event_result,
            "diagnostics": diagnostics,
            "observation_diagnostics": observation_diagnostics,
            "input_quality": _input_quality_summary(prediction_windows),
            "supervision_input_availability": {
                "prediction_available_observations": int(group.predicted.notna().sum()),
                "inputs_available_observations": int(np.asarray(inputs_available_rows, dtype=bool).sum()),
                "inputs_available_with_repair_observations": int(sum(
                    bool(available) and bool(repaired)
                    for available, repaired in zip(inputs_available_rows, group.inputs_repaired)
                    if pd.notna(repaired)
                )),
            },
        })
    fault_times = pd.DatetimeIndex(injection.modified.loc[injection.fault_mask, "timestamp"])
    fault_mask_timestamp_aligned = bool(
        len(fault_times) == int(injection.fault_mask.sum())
        and len(fault_times) > 0
        and fault_times.min() == pd.Timestamp(injection.event["start"])
        and fault_times.max() + pd.Timedelta(hours=1) == pd.Timestamp(injection.event["end_exclusive"])
    )
    configured_detectors = _configured_threshold_detectors(params)
    if references and "residual" not in configured_detectors:
        configured_detectors = ["residual", *configured_detectors]
    if references and "spike_difference" not in configured_detectors:
        configured_detectors.append("spike_difference")

    residual_calibration = {
        "method": RESIDUAL_CALIBRATION_METHOD,
        "quantile": RESIDUAL_THRESHOLD_QUANTILE,
        "partition": "validation",
        "by_station": {
            station: {
                "residual_threshold": reference["residual_threshold"],
                "calibration_observations": reference["calibration_observations"],
            }
            for station, reference in references.items()
        },
    }
    spike_calibration = {
        "method": SPIKE_CALIBRATION_METHOD,
        "quantile": SPIKE_THRESHOLD_QUANTILE,
        "partition": "validation",
        "pair_interval": "1h",
        "by_station": {
            station: {
                "spike_threshold": reference["spike_threshold"],
                "calibration_pairs": reference["spike_calibration_pairs"],
            }
            for station, reference in references.items()
        },
    }
    return {
        "dataset_id": dataset_id, "target": data_config.target_column,
        "target_unit": data_config.target_unit, "fault_type": fault_type,
        "partition": "validation", "evaluation_partition": "validation",
        "calibration_partition": "validation", "run_id": run_id,
        "duration_hours": duration_hours, "magnitude_iqr_multiplier": magnitude_iqr_multiplier,
        "magnitude_absolute": amplitude, "train_target_iqr": iqr,
        "random_seed": random_seed, "event_start": event_start,
        "calibration_end_exclusive": calibration_end,
        "evaluation_start_inclusive": evaluation_start,
        "supervision_parameters": params,
        "supervision_parameters_frozen": True,
        "calibration_reference_by_station": references,
        "residual_calibration": residual_calibration,
        "spike_calibration": spike_calibration,
        "configured_threshold_detectors": configured_detectors,
        "thresholds_configured": bool(configured_detectors),
        "scenario_status": "executed", "synthetic_ground_truth": True,
        "input_quality": {
            "validation_calibration": _input_quality_summary(calibration_predictions),
            "evaluation": _input_quality_summary(joined),
        },
        "alignment": {
            "validation_calibration_prediction_rows": int(len(calibration_predictions)),
            "evaluation_prediction_rows": int(len(predictions)),
            "evaluation_rows": int(len(joined)),
            "evaluation_rows_with_cnn_prediction": int(joined.predicted.notna().sum()),
            "sample_id_unique": bool(predictions.sample_id.is_unique),
            "timestamps_chronological_per_station": bool(all(
                group.timestamp.is_monotonic_increasing
                for _, group in joined.groupby("station", dropna=False) if data_config.station_column
            )) if data_config.station_column else bool(joined.timestamp.is_monotonic_increasing),
        },
        "injection_integrity": {
            "source_evaluation_unchanged": True,
            "timestamps_preserved": bool(np.array_equal(
                pd.to_datetime(test_data.timestamp).to_numpy(), pd.to_datetime(injection.modified.timestamp).to_numpy()
            )),
            "fault_mask_index_aligned": bool(injection.fault_mask.index.equals(injection.modified.index)),
            "fault_mask_timestamp_aligned": fault_mask_timestamp_aligned,
            "fault_mask_aligned_rows": int(injection.fault_mask.sum()),
        },
        "confirmed_fault_count": confirmed_fault_count,
        "station_results": results,
    }


def run_configured_experiments(config: FaultExperimentConfig) -> list[dict[str, Any]]:
    """Expand the explicit experiment matrix; this function is never auto-run."""
    config.validate()
    results = []
    for dataset_id in config.datasets:
        dataset = get_dataset_config(dataset_id)
        selected_stations = ((None,) if not dataset.station_column else
                             (config.stations or tuple(sorted(PRSA_STATIONS))))
        for station in selected_stations:
            for fault in config.fault_types:
                for duration in config.durations_hours[fault]:
                    for multiplier in config.magnitude_iqr_multipliers[fault]:
                        for seed in config.random_seeds:
                            results.append(run_experiment(
                                dataset_id, fault, run_id=config.run_ids[dataset_id],
                                duration_hours=duration, magnitude_iqr_multiplier=multiplier,
                                event_start=config.event_start[dataset_id],
                                calibration_end=config.calibration_end[dataset_id],
                                evaluation_start=config.evaluation_start[dataset_id],
                                random_seed=seed, stations=None if station is None else (station,),
                                supervision_parameters=config.supervisor,
                            ))
    return results


def write_result(result: dict[str, Any], *, output_root: Path | None = None) -> Path:
    """Write one explicitly executed scenario under CNN/experiments/step07."""
    root = output_root or CNN_DIR / "experiments" / "step07"
    root.mkdir(parents=True, exist_ok=True)
    name = f"{result['dataset_id']}-{result['fault_type']}-{result['random_seed']}.json"
    path = root / name
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Step07 output: {path}")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return path


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_IDS, required=True)
    parser.add_argument("--fault", choices=FAULT_TYPES, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--duration-hours", type=int, required=True)
    parser.add_argument("--magnitude-iqr", type=float, required=True)
    parser.add_argument("--event-start", required=True)
    parser.add_argument("--calibration-end", required=True)
    parser.add_argument("--evaluation-start", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--station", action="append", dest="stations",
        help="PRSA station (required for SO2/O3); supply exactly one station per scenario.",
    )
    parser.add_argument("--write-result", action="store_true")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    result = run_experiment(
        args.dataset, args.fault, run_id=args.run_id, duration_hours=args.duration_hours,
        magnitude_iqr_multiplier=args.magnitude_iqr, event_start=args.event_start,
        calibration_end=args.calibration_end, evaluation_start=args.evaluation_start,
        random_seed=args.seed, stations=tuple(args.stations) if args.stations else None,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if args.write_result:
        print(f"Wrote {write_result(result)}")


if __name__ == "__main__":
    main()
