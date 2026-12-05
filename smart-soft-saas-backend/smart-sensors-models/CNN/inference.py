"""Stateful hourly inference for a completed SmartSoft 1D CNN run."""

from collections import deque
from collections.abc import Mapping
from copy import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import GasCNN
from utils.config import PROJECT_ROOT, TimeSeriesConfig, get_dataset_config, get_feature_config, get_benchmark_config
from utils.data_pipeline import load_preparation_artifacts
from utils.persistence import ExperimentRun
from utils.result_schema import validate_inference_compatibility


class CNNInference:
    """Load one gas model and produce predictions from consecutive hourly packets.

    Keep one instance per model/run and serialize calls to :meth:`update`.
    PRSA observations are buffered independently for each station.
    """

    def __init__(self, run_directory: str | Path) -> None:
        self.run = ExperimentRun(run_directory)
        manifest = self.run.manifest
        if (manifest["model_id"] != "cnn" or manifest["status"] != "COMPLETED"
                or manifest["synthetic_demo"]):
            raise ValueError("Inference requires a completed real CNN run.")

        self.dataset_id = manifest["dataset_id"]
        self.target_unit = manifest["target_unit"]
        self._dataset = get_dataset_config(self.dataset_id)

        # Resolve each preparation artifact through ExperimentRun so its hash is checked.
        preparation_keys = (
            "preprocessing_feature_schema",
            "preprocessing_metadata",
            "preprocessing_preparation",
            "preprocessing_scaler",
        )
        preparation_paths = [self.run.read_artifact(key) for key in preparation_keys]
        preparation_directories = {path.parent.resolve() for path in preparation_paths}
        expected_directory = (self.run.directory / "preprocessing").resolve()
        if preparation_directories != {expected_directory}:
            raise ValueError("CNN preparation artifacts are outside the expected preprocessing directory.")

        fitted = load_preparation_artifacts(expected_directory)
        if fitted["dataset_id"] != self.dataset_id:
            raise ValueError("Saved preparation dataset ID differs from the run manifest.")
        self.preprocessor = fitted["preprocessor"]
        self.feature_engineer = fitted["feature_engineer"]
        self.scaler = fitted["scaler"]
        self.feature_names = tuple(fitted["feature_names"])
        self.config = fitted["config"]
        self.window_size = self.config.window_size
        if tuple(self.feature_engineer.get_feature_names()) != self.feature_names:
            raise ValueError("Saved feature engineer does not reproduce the preparation feature order.")
        if (manifest["target_name"] != self._dataset.target_column
                or manifest["target_unit"] != self._dataset.target_unit):
            raise ValueError("CNN run target name or unit disagrees with the configured dataset.")

        benchmark = json.loads(
            (PROJECT_ROOT / "configs" / "shared_benchmark.json").read_text(encoding="utf-8")
        )
        expected_config = get_benchmark_config(self.dataset_id) if self.dataset_id in {'co2','co2_esp32'} else TimeSeriesConfig(**benchmark['time_series'])
        if (self.config != expected_config
                or self.feature_engineer.config != get_feature_config(self.dataset_id)):
            raise ValueError("CNN run does not use the shared benchmark time-series/features configuration.")

        checkpoint = self.run.load_torch_checkpoint(map_location="cpu")
        if (not isinstance(checkpoint, dict)
                or not {"state_dict", "architecture_configuration"}.issubset(checkpoint)):
            raise ValueError("CNN checkpoint must contain state_dict and architecture_configuration.")
        architecture = checkpoint["architecture_configuration"]
        if not isinstance(architecture, dict):
            raise ValueError("CNN checkpoint architecture configuration must be a mapping.")
        normalized_architecture = json.loads(json.dumps(architecture))
        if normalized_architecture != manifest["model_hyperparameters"]:
            raise ValueError("CNN checkpoint architecture disagrees with the run manifest.")
        expected_architecture_keys = {"n_features", "window_size", "conv_channels"}
        if set(architecture) != expected_architecture_keys:
            raise ValueError("CNN checkpoint architecture has missing or unexpected parameters.")
        if architecture["n_features"] != len(self.feature_names):
            raise ValueError("CNN checkpoint feature count disagrees with the preparation schema.")
        if architecture["window_size"] != self.window_size:
            raise ValueError("CNN checkpoint window size disagrees with the saved time-series configuration.")
        if tuple(self.feature_names) != tuple(manifest["feature_names"]):
            raise ValueError("CNN run feature order disagrees with the saved preparation.")

        model_architecture = dict(architecture)
        model_architecture["conv_channels"] = tuple(model_architecture["conv_channels"])
        self.model = GasCNN(**model_architecture).cpu()
        try:
            self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"CNN checkpoint state_dict is incompatible: {exc}") from exc
        self.model.eval()
        validate_inference_compatibility(
            manifest,
            dataset_id=self.dataset_id,
            feature_names=self.feature_names,
            window_size=self.window_size,
            prediction_horizon=self.config.prediction_horizon,
            preprocessing_configuration=fitted["metadata"]["preprocessing_configuration"],
            input_shape=(1, architecture["n_features"], architecture["window_size"]),
        )

        # Keep only enough context for enabled temporal features, plus the CNN window.
        feature_config = self.feature_engineer.config
        context_hours = [0]
        if feature_config.lag_features:
            context_hours.extend(feature_config.lags)
        if feature_config.rolling_statistics:
            context_hours.extend(feature_config.rolling_windows)
        if feature_config.rate_of_change:
            context_hours.append(1)
        self._feature_context_size = max(context_hours)
        self._streams: dict[str, dict] = {}

    def reset(self) -> None:
        """Clear all stream histories while retaining fitted transforms and weights."""
        self._streams.clear()
        self.preprocessor.reset_history()

    @torch.inference_mode()
    def update(self, *, timestamp, measurements: Mapping, station: str | None = None) -> dict:
        """Add one raw hourly packet and return its prediction when a full window exists.

        ``measurements`` contains raw predictor columns only. The gas target is
        neither required nor used as a CNN input. Raw predictions are returned
        without clipping or fallback.
        """
        if not isinstance(measurements, Mapping):
            raise TypeError("measurements must be a mapping of raw predictor names to values.")
        moment = pd.Timestamp(timestamp) if timestamp is not None else pd.NaT
        if pd.isna(moment) or moment.tzinfo is not None or moment != moment.floor("h"):
            raise ValueError("Provide a timezone-naive, hour-aligned timestamp in the benchmark clock.")

        if self._dataset.station_column:
            if not isinstance(station, str) or not station.strip():
                raise ValueError("PRSA packets require a station ID.")
            station_key = station.strip()
        else:
            if station not in (None, "single_series"):
                raise ValueError("AirQualityUCI uses one stream per inference instance.")
            station_key = "single_series"

        state = self._streams.get(station_key)
        previous = None if state is None else state["timestamp"]
        if previous is not None and moment <= previous:
            raise ValueError("Timestamps must strictly increase within each inference stream.")
        if previous is not None and moment - previous != pd.Timedelta(hours=1):
            # A missing hour breaks both the CNN window and temporal-feature context.
            state = None

        row = {name: measurements.get(name, np.nan) for name in self._dataset.feature_columns}
        row[self._dataset.timestamp_column] = moment
        if self._dataset.station_column:
            row[self._dataset.station_column] = station_key
        raw = pd.DataFrame([row])

        # DatasetPreprocessor.transform(carry_history=True) supports single-row
        # input: it retains raw history per station and segments gaps internally.
        # Work on a shallow copy so failed transforms do not partially advance it.
        processor = copy(self.preprocessor)
        processed = processor.transform(raw, carry_history=True)

        feature_history = None if state is None else state["feature_history"]
        engineered = self.feature_engineer.transform(processed, history=feature_history)
        scaled = self.scaler.transform_features(engineered.features)
        if tuple(scaled.columns) != self.feature_names:
            raise ValueError("Prepared feature order changed during streaming inference.")
        vector = scaled.to_numpy(dtype=np.float32, copy=True)[0]

        prior_vectors = [] if state is None else state["vectors"]
        vectors = deque(prior_vectors, maxlen=self.window_size)
        vectors.append(vector)
        history = processed.data.copy(deep=True) if feature_history is None else pd.concat(
            [feature_history, processed.data], ignore_index=True
        )
        history = history.tail(max(self._feature_context_size, 1)).reset_index(drop=True)

        prediction = None
        status = "warming_up"
        if len(vectors) == self.window_size:
            window = np.stack(tuple(vectors), axis=0)
            if np.isfinite(window).all():
                # Canonical rows are (time, features); Conv1d expects (batch, features, time).
                model_input = np.ascontiguousarray(window.T[None, :, :], dtype=np.float32)
                expected = (1, len(self.feature_names), self.window_size)
                if model_input.shape != expected:
                    raise ValueError(f"CNN input shape mismatch: expected {expected}, got {model_input.shape}.")
                prediction_value = self.model(torch.from_numpy(model_input))
                if prediction_value.shape != (1,):
                    raise ValueError(f"CNN must return shape (1,), got {tuple(prediction_value.shape)}.")
                prediction = float(prediction_value[0].cpu().item())
                if self.scaler.target_scaler_ is not None:
                    prediction = float(self.scaler.inverse_transform_target([prediction])[0])
                status = "prediction_available"
            else:
                status = "input_unavailable"

        self.preprocessor = processor
        self._streams[station_key] = {
            "timestamp": moment,
            "vectors": vectors,
            "feature_history": history,
        }
        result = {
            "dataset_id": self.dataset_id,
            "target_column": self._dataset.target_column,
            "target_unit": self.target_unit,
            "timestamp": moment.isoformat(),
            "prediction": prediction,
            "status": status,
            "window_observations": len(vectors),
            "required_window_observations": self.window_size,
        }
        if self._dataset.station_column:
            result["station"] = station_key
        return result
