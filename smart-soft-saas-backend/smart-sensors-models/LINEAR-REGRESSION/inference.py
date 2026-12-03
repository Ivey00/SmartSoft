"""Load a trusted SmartSoft run and estimate the latest concentration."""

import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from utils.config import get_dataset_config
from utils.data_pipeline import load_preparation_artifacts
from utils.persistence import ExperimentRun
from utils.result_schema import validate_inference_compatibility


class LinearSensor:
    """Stateless, single-station inference from canonical raw observation records."""

    def __init__(self, run_directory: Path | str):
        run = ExperimentRun(run_directory)
        manifest = run.manifest
        if manifest["model_id"] != "linear" or manifest["status"] != "COMPLETED" or manifest["synthetic_demo"]:
            raise ValueError("A completed, real Linear Regression run is required.")
        self.manifest = manifest
        self.dataset = get_dataset_config(manifest["dataset_id"])
        folder = run.directory / "preprocessing"
        for stem, extension in (("preparation", "joblib"), ("scaler", "joblib"),
                                ("feature_schema", "json"), ("metadata", "json")):
            if run.read_artifact(f"preprocessing_{stem}") != folder / f"{stem}.{extension}":
                raise ValueError("Unexpected fitted preparation artifact location.")
        self.preparation = load_preparation_artifacts(folder)
        self.config = self.preparation["config"]
        self.feature_names = tuple(self.preparation["feature_names"])
        self.window_size = self.config.window_size
        self.model = run.load_joblib("model_checkpoint")
        if not isinstance(self.model, LinearRegression):
            raise ValueError("Checkpoint must contain a fitted LinearRegression estimator.")
        if self.config.prediction_horizon != 0 or self.config.sampling_frequency != "1h":
            raise ValueError("Inference requires an hourly same-hour benchmark run.")
        if manifest["target_name"] != self.dataset.target_column or manifest["target_unit"] != self.dataset.target_unit:
            raise ValueError("Checkpoint target does not match the shared gas definition.")
        if tuple(self.preparation["feature_engineer"].get_feature_names()) != self.feature_names:
            raise ValueError("Fitted feature engineer and ordered input schema disagree.")
        validate_inference_compatibility(
            manifest, dataset_id=self.preparation["dataset_id"], feature_names=self.feature_names,
            window_size=self.window_size, prediction_horizon=0,
            preprocessing_configuration=self.preparation["metadata"]["preprocessing_configuration"],
            input_shape=(1, getattr(self.model, "n_features_in_", None)),
        )

    def predict_batch(self, histories: list[list[dict] | pd.DataFrame]) -> list[dict]:
        """Estimate each independent history in request order, preserving availability."""
        return [self.predict_latest(history) for history in histories]

    def predict_latest(self, observations: list[dict] | pd.DataFrame) -> dict:
        """Return a JSON-compatible estimate or an explicit availability reason."""
        frame = pd.DataFrame(observations)
        dataset = self.dataset
        timestamp = dataset.timestamp_column
        station_column = dataset.station_column
        required = [timestamp, *dataset.feature_columns]
        if station_column:
            required.append(station_column)
        if not frame.columns.is_unique or set(required) - set(frame):
            raise ValueError(f"Supply canonical raw columns: {', '.join(required)}.")
        # Select canonical independent inputs. An optional analyzer label is ignored.
        frame = frame.loc[:, required].copy()
        frame[timestamp] = pd.to_datetime(frame[timestamp], errors="raise")
        if frame.empty or frame[timestamp].isna().any() or frame[timestamp].duplicated().any():
            raise ValueError("Supply nonempty observations with unique valid timestamps.")
        if frame[timestamp].dt.tz is not None:
            raise ValueError("Use local, timezone-naive timestamps as in the source dataset.")
        station = None
        if station_column:
            if not frame[station_column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
                raise ValueError("Station identifiers must be nonempty strings.")
            if frame[station_column].nunique() != 1:
                raise ValueError("Supply observations for exactly one station per request.")
            station = frame[station_column].iloc[0]
        for column in dataset.feature_columns:
            if column not in dataset.categorical_columns:
                frame[column] = pd.to_numeric(frame[column], errors="raise")
        frame = frame.sort_values(timestamp, kind="stable")
        result = {
            "model_id": "linear", "dataset_id": dataset.dataset_id,
            "run_id": self.manifest["run_id"], "timestamp": frame[timestamp].iloc[-1].isoformat(),
            "station": station, "target_unit": dataset.target_unit,
            "prediction_available": False, "predicted": None, "nonnegative": None, "reason": None,
        }
        window_time = frame[timestamp].tail(self.window_size)
        if len(window_time) < self.window_size:
            return {**result, "reason": "insufficient_history"}
        if not window_time.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
            return {**result, "reason": "nonhourly_window"}

        preprocessor = copy(self.preparation["preprocessor"])
        processed = preprocessor.transform(frame, carry_history=False)
        engineered = self.preparation["feature_engineer"].transform(processed)
        scaler = self.preparation["scaler"]
        scaled = scaler.transform_features(engineered.data)
        window = scaled.loc[:, list(self.feature_names)].tail(self.window_size)
        with np.errstate(over="ignore"):
            values = window.to_numpy(dtype=np.float32, na_value=np.nan)
        if not np.isfinite(values).all():
            return {**result, "reason": "unresolved_inputs"}
        # The shared adapter requires labels. Its C-order layout and float32
        # window storage are reproduced here for this single unlabeled window.
        inputs = values.reshape(1, -1, order="C").astype(np.float64)
        predicted = self.model.predict(inputs)
        if self.config.scale_target:
            predicted = scaler.inverse_transform_target(predicted)
        if not np.isfinite(predicted[0]):
            return {**result, "reason": "nonfinite_estimate"}
        concentration = float(predicted[0])
        return {**result, "prediction_available": True, "predicted": concentration,
                "nonnegative": concentration >= 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("observations", type=Path, help="JSON file containing canonical raw observation records.")
    parser.add_argument("--batch", action="store_true", help="Accept an array of independent observation histories.")
    args = parser.parse_args()
    sensor = LinearSensor(args.run_directory)
    records = json.loads(args.observations.read_text(encoding="utf-8"))
    result = sensor.predict_batch(records) if args.batch else sensor.predict_latest(records)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
