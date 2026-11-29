"""Internal schema and temporal checks shared by preprocessing utilities."""

from collections.abc import Iterator

import numpy as np
import pandas as pd

from .config import DatasetConfig


def numeric_features(config: DatasetConfig) -> list[str]:
    """Derive numeric predictors exclusively from the shared configuration."""
    return [col for col in config.feature_columns if col not in config.categorical_columns]


def temporal_keys(config: DatasetConfig) -> list[str]:
    return ([config.station_column] if config.station_column else []) + [config.timestamp_column]


def station_frames(
    frame: pd.DataFrame, config: DatasetConfig,
) -> Iterator[tuple[str, pd.DataFrame]]:
    if config.station_column:
        for station, group in frame.groupby(config.station_column, sort=False, observed=True):
            yield str(station), group
    else:
        yield "single_series", frame


def validate_frame(
    frame: pd.DataFrame, config: DatasetConfig, *, require_target: bool = True,
    ordered: bool = False,
) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame with named columns.")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names are not supported.")
    required = set(config.feature_columns) | set(temporal_keys(config))
    if require_target:
        required.add(config.target_column)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    time = frame[config.timestamp_column]
    if not pd.api.types.is_datetime64_any_dtype(time) or time.isna().any():
        raise ValueError("Malformed observations: timestamp must be datetime and contain no NaT.")
    if config.station_column:
        identifiers = frame[config.station_column]
        if identifiers.isna().any() or not identifiers.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError("Malformed observations: station identifiers must be non-empty strings.")
    columns = numeric_features(config)
    if require_target:
        columns.append(config.target_column)
    invalid_types = [col for col in columns if not pd.api.types.is_numeric_dtype(frame[col]) or pd.api.types.is_bool_dtype(frame[col])]
    if invalid_types:
        raise TypeError(f"Non-numeric measurement columns: {invalid_types}")
    if ordered:
        if not frame.index.is_unique:
            raise ValueError("Observation indices must be unique.")
        if frame.duplicated(temporal_keys(config)).any():
            raise ValueError("Duplicate temporal identifiers: call clean_dataset first.")
        if any(not group[config.timestamp_column].is_monotonic_increasing for _, group in station_frames(frame, config)):
            raise ValueError("Observations must be chronological within each station.")


def require_finite_or_missing(frame: pd.DataFrame, columns: list[str]) -> None:
    values = frame[columns].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("Infinite measurements must be cleaned before this operation.")


def mask_counts(mask: pd.DataFrame) -> dict[str, int]:
    return {col: int(value) for col, value in mask.sum().items()}
