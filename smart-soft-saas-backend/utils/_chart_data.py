"""Shared aligned physical-unit prediction data for charts and result schemas."""

from typing import Any
import numpy as np
import pandas as pd
from .data_inspection import _json_safe

PREDICTION_COLUMNS = ("timestamp", "dataset_id", "model_id", "partition", "actual", "predicted", "target_unit")


def validate_prediction_frame(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or set(PREDICTION_COLUMNS) - set(data):
        raise ValueError("Prediction data require unique columns and the shared timestamp/dataset/model/partition/actual/predicted/unit schema.")
    frame = data.copy(deep=True)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="raise")
    if frame.timestamp.isna().any():
        raise ValueError("Prediction timestamps cannot be missing.")
    for column in ("dataset_id", "model_id", "partition", "target_unit"):
        if frame[column].isna().any() or not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{column} must contain explicit nonempty strings.")
    if not set(frame.partition).issubset({"train", "validation", "test"}):
        raise ValueError("Prediction partition must be train, validation, or test.")
    if not all(pd.api.types.is_numeric_dtype(frame[column]) for column in ("actual", "predicted")):
        raise TypeError("Actual and predicted values must be numeric and in physical units.")
    if "station" not in frame:
        frame["station"] = None
    grouping = ["dataset_id", "model_id", "partition", "station"]
    if frame.duplicated([*grouping, "timestamp"]).any():
        raise ValueError("Duplicate prediction sample keys.")
    for _, group in frame.groupby(grouping, dropna=False, sort=False):
        if not group.timestamp.is_monotonic_increasing:
            raise ValueError("Prediction observations must be chronological within each station/model/partition.")
    residual = frame.actual - frame.predicted
    if "residual" in frame and not pd.api.types.is_numeric_dtype(frame.residual):
        raise TypeError('Residual values must be numeric.')
    if "residual" in frame and not np.allclose(frame.residual, residual, equal_nan=True):
        raise ValueError("Residual must equal actual - predicted at each aligned sample.")
    frame["residual"] = residual
    frame["absolute_error"] = residual.abs()
    availability = np.isfinite(frame.predicted)
    if "prediction_available" in frame and not np.array_equal(frame.prediction_available.to_numpy(), availability):
        raise ValueError("prediction_available disagrees with finite predictions.")
    frame["prediction_available"] = availability
    if "sample_id" in frame:
        if frame.sample_id.isna().any() or not frame.sample_id.map(lambda value: isinstance(value,str) and bool(value)).all() or frame.duplicated(["model_id", "sample_id"]).any():
            raise ValueError("Sample IDs must be present and unique within each model.")
    return frame


def aligned_models(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    if not frames:
        raise ValueError("At least one model is required.")
    validated = {name: validate_prediction_frame(frame) for name, frame in frames.items()}
    first = next(iter(validated.values()))
    if "sample_id" not in first:
        raise ValueError("Model comparisons require explicit sample identifiers.")
    keys = ["sample_id", "timestamp", "station", "dataset_id", "partition", "actual", "target_unit"]
    for frame in validated.values():
        if "sample_id" not in frame or not first[keys].reset_index(drop=True).equals(frame[keys].reset_index(drop=True)):
            raise ValueError("Compared models must use identical samples, order, physical targets and units.")
    return validated


def chart_ready_data(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return _json_safe(validate_prediction_frame(frame).to_dict("records"))


def segmented_groups(frame: pd.DataFrame, value_columns: list[str]) -> list[pd.DataFrame]:
    """Separate station/model/partition groups and all non-hourly gaps."""
    groups = []
    for _, group in frame.groupby(["dataset_id", "model_id", "partition", "station"], dropna=False, sort=False):
        segments = group.timestamp.diff().ne(pd.Timedelta(hours=1)).cumsum()
        groups.extend(segment for _, segment in group.groupby(segments, sort=False))
    return groups


def validate_history_frame(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or not {"epoch", "train_loss"}.issubset(data):
        raise ValueError("History requires unique epoch and train_loss columns.")
    frame = data.copy(deep=True)
    if not pd.api.types.is_numeric_dtype(frame.epoch) or frame.epoch.isna().any() or frame.epoch.mod(1).ne(0).any() or frame.epoch.lt(0).any():
        raise ValueError("Epochs must be recorded nonnegative integers.")
    if frame.epoch.duplicated().any() or not frame.epoch.is_monotonic_increasing:
        raise ValueError("History epochs must be unique and increasing.")
    if "validation_loss" not in frame:
        frame["validation_loss"] = np.nan
    for column in ("train_loss", "validation_loss", "learning_rate", "epoch_duration_seconds"):
        if column in frame:
            if not pd.api.types.is_numeric_dtype(frame[column]) or np.isinf(frame[column]).any():
                raise ValueError(f"History {column} must be numeric without infinity; unavailable values may be NaN.")
            if column in {"learning_rate", "epoch_duration_seconds"} and frame[column].dropna().lt(0).any():
                raise ValueError(f"History {column} must be nonnegative.")
    if "is_best_epoch" in frame and (frame.is_best_epoch.isna().any() or not pd.api.types.is_bool_dtype(frame.is_best_epoch)):
        raise ValueError("is_best_epoch must be boolean.")
    return frame
