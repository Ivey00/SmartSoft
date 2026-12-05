"""Stateful, hourly MLP inference for a future web or MQTT transport adapter."""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
import torch

from model import GasMLP
from utils.config import PROJECT_ROOT, TimeSeriesConfig, get_dataset_config, get_feature_config, get_benchmark_config
from utils.data_pipeline import load_preparation_artifacts
from utils.persistence import ExperimentRun
from utils.result_schema import validate_inference_compatibility
from utils.supervision import SensorSupervisor, SupervisionConfig, check_input_health


@dataclass(frozen=True)
class _Hour:
    inputs: np.ndarray
    missing: bool
    anomalous: bool
    trusted: bool


class MLPInference:
    """One gas per instance. Keep one instance per stream and serialize its calls."""

    def __init__(self, run_directory, *, supervision_config: SupervisionConfig | None = None,
                 allow_fallback: bool = False):
        self.run = ExperimentRun(run_directory)
        manifest = self.run.manifest
        if manifest["model_id"] != "mlp" or manifest["status"] != "COMPLETED" or manifest["synthetic_demo"]:
            raise ValueError("Inference requires a completed real MLP run.")
        self.dataset = get_dataset_config(manifest["dataset_id"])
        self.target_unit = manifest["target_unit"]
        if allow_fallback and self.dataset.dataset_id == "so2":
            raise ValueError("SO2 is diagnostic only because of its final evaluation performance.")
        self.allow_fallback = allow_fallback
        self.supervisor = SensorSupervisor(supervision_config)
        self.run_configuration = json.loads(self.run.read_artifact("configuration").read_text(encoding="utf-8"))
        for name in ("feature_schema", "metadata", "preparation", "scaler"):
            preparation_path = self.run.read_artifact(f"preprocessing_{name}")
            if preparation_path.parent != self.run.directory / "preprocessing":
                raise ValueError("Unexpected checkpoint preparation directory.")
        fitted = load_preparation_artifacts(self.run.directory / "preprocessing")
        self.preprocessor = fitted["preprocessor"]
        self.feature_engineer = fitted["feature_engineer"]
        self.scaler = fitted["scaler"]
        self.feature_names = tuple(fitted["feature_names"])
        self.config = fitted["config"]
        self.window_size = self.config.window_size
        benchmark = json.loads((PROJECT_ROOT / "configs" / "shared_benchmark.json").read_text(encoding="utf-8"))
        expected_config = get_benchmark_config(self.dataset.dataset_id) if self.dataset.dataset_id in {'co2','co2_esp32'} else TimeSeriesConfig(**benchmark['time_series'])
        if self.config != expected_config or self.feature_engineer.config != get_feature_config(self.dataset.dataset_id):
            raise ValueError("Checkpoint does not use the common hourly benchmark and features.")
        checkpoint = self.run.load_torch_checkpoint()
        architecture = checkpoint["architecture_configuration"]
        if json.loads(json.dumps(architecture)) != manifest["model_hyperparameters"]:
            raise ValueError("Checkpoint architecture disagrees with the manifest.")
        self.model = GasMLP(**architecture).eval()
        self.model.load_state_dict(checkpoint["state_dict"])
        validate_inference_compatibility(
            manifest, dataset_id=fitted["dataset_id"], feature_names=self.feature_names,
            window_size=self.window_size, prediction_horizon=self.config.prediction_horizon,
            preprocessing_configuration=fitted["metadata"]["preprocessing_configuration"],
            input_shape=(1, self.model.input_dim),
        )
        self._windows: dict[str, tuple[pd.Timestamp, list[_Hour]]] = {}
        self._feature_histories: dict[str, pd.DataFrame] = {}

    def reset(self) -> None:
        """Clear stream history while retaining the loaded weights and fitted transforms."""
        self.preprocessor.reset_history()
        self.supervisor.reset()
        self._windows.clear()
        self._feature_histories.clear()

    def update_many(self, packets) -> list[dict]:
        """Replay ordered packets; each successful packet advances its station's state."""
        return [self.update(**packet) for packet in packets]

    @torch.inference_mode()
    def update(self, *, timestamp, measurements: Mapping, station: str | None = None,
               measured_value: float | None = None, measurement_received: bool = True,
               measurement_trusted: bool = True, confirmed_fault: bool = False,
               inputs_trusted: bool = True) -> dict:
        """Accept an hourly packet in the benchmark's local clock and return JSON-ready status.

        Measurements use the raw predictor names from the task schema. Absent keys
        are missing predictors. The optional physical target is supervision only.
        """
        moment = pd.Timestamp(timestamp) if timestamp is not None else pd.NaT
        if pd.isna(moment) or moment.tzinfo is not None or moment != moment.floor("h"):
            raise ValueError("Provide a timezone-naive, hour-aligned timestamp in the benchmark clock.")
        if self.dataset.station_column:
            if not isinstance(station, str) or not station.strip():
                raise ValueError("PRSA packets require a station ID.")
        elif station not in (None, "single_series"):
            raise ValueError("AirQualityUCI uses one stream per inference instance.")
        station = station or "single_series"
        previous, window = self._windows.get(station, (None, []))
        if previous is not None and moment <= previous:
            raise ValueError("Timestamps must strictly increase within each station.")
        if previous is not None and moment - previous != pd.Timedelta(hours=1):
            window = []

        row = {name: measurements.get(name, np.nan) for name in self.dataset.feature_columns}
        for name, value in row.items():
            if pd.isna(value):
                row[name] = np.nan
        row[self.dataset.timestamp_column] = moment
        row[self.dataset.target_column] = measured_value if measurement_received and measured_value is not None else np.nan
        if self.dataset.station_column:
            row[self.dataset.station_column] = station

        # Only commit the preprocessing state after the packet has passed all transforms.
        processor = copy(self.preprocessor)
        processed = processor.transform(pd.DataFrame([row]), carry_history=True)
        context = self._feature_histories.get(station) if previous is not None and moment-previous==pd.Timedelta(hours=1) else None
        features = self.feature_engineer.transform(processed,history=context).features
        scaled = self.scaler.transform_features(features).to_numpy(dtype=np.float32)[0]
        missing = tuple(processed.missing_mask.columns[processed.missing_mask.iloc[0]])
        anomalous = tuple(processed.anomaly_mask.columns[processed.anomaly_mask.iloc[0]])
        window = [*window[-(self.window_size - 1):], _Hour(scaled, bool(missing), bool(anomalous), inputs_trusted)]
        complete = len(window) == self.window_size
        inputs = np.stack([item.inputs for item in window])
        mask = [item.missing for item in window]
        health = check_input_health(inputs, original_missing_mask=mask)
        independent_inputs = complete and health["inputs_available"] and all(item.trusted and not item.anomalous for item in window)

        estimate = None
        if complete and health["nonfinite_values"] == 0:
            # The shared adapter flattens supervised windows in chronological C order.
            # Online windows have no label, so apply the same layout directly.
            value = self.model(torch.from_numpy(inputs.reshape(1, -1))).item()
            if self.config.scale_target:
                value = float(self.scaler.inverse_transform_target([value])[0])
            if np.isfinite(value):
                estimate = float(value)
        physical = processed.data[self.dataset.target_column].iloc[0]
        estimate_trusted = self.allow_fallback and estimate is not None and estimate >= 0
        status = self.supervisor.update(
            timestamp=moment, station=station, measured_value=None if pd.isna(physical) else float(physical),
            predicted_value=estimate, inputs_available=independent_inputs, input_missing_mask=mask,
            measurement_received=measurement_received, measurement_trusted=measurement_trusted,
            confirmed_fault=confirmed_fault, estimate_trusted=estimate_trusted,
        )
        self.preprocessor = processor
        self._windows[station] = (moment, window)
        feature_config=self.feature_engineer.config
        context_rows=1
        if feature_config.lag_features: context_rows=max(context_rows,*feature_config.lags)
        if feature_config.rolling_statistics: context_rows=max(context_rows,*feature_config.rolling_windows)
        combined=processed.data.copy() if context is None else pd.concat([context,processed.data],ignore_index=True)
        self._feature_histories[station]=combined.tail(context_rows).reset_index(drop=True)
        return {**status, "model_id": "mlp", "dataset_id": self.dataset.dataset_id, "target_unit": self.target_unit,
                "prediction_available": estimate is not None,
                "window_observations": len(window), "required_window_observations": self.window_size,
                "missing_features": list(missing), "anomalous_features": list(anomalous),
                "estimate_nonnegative": None if estimate is None else estimate >= 0,
                "fallback_enabled": self.allow_fallback}
