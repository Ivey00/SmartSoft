"""Deterministic feature schemas and causal, explicitly supplied temporal context.

Only the optional station vocabulary is fitted, on training observations only.
No target-derived features, statistical preprocessing, automatic imputation,
anomaly corrections, splits, or supervised sequence generation occur here.
"""

from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd

from ._preprocessing_common import numeric_features, require_finite_or_missing, station_frames, validate_frame
from .config import FeatureEngineeringConfig, get_dataset_config, get_feature_config
from .preprocessing import PreprocessingResult

COMPASS_DIRECTIONS = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
)
WIND_ANGLES_DEGREES = {direction: position * 22.5 for position, direction in enumerate(COMPASS_DIRECTIONS)}


@dataclass
class FeatureEngineeringResult:
    """Aligned observations, an explicit numerical schema, and preserved masks."""

    data: pd.DataFrame
    feature_names: tuple[str, ...]
    target_column: str
    metadata_columns: tuple[str, ...]
    descriptions: dict[str, str]
    config: FeatureEngineeringConfig
    target_available: pd.Series
    missing_mask: pd.DataFrame | None
    repaired_mask: pd.DataFrame | None
    anomaly_mask: pd.DataFrame | None
    statistics: dict[str, Any]

    @property
    def features(self) -> pd.DataFrame:
        """Select numerical model inputs explicitly, excluding labels and metadata."""
        return self.data.loc[:, list(self.feature_names)].copy()


class FeatureEngineer:
    """Build deterministic calendar/wind features and opt-in input histories.

    Calls are independent. Supply already preprocessed earlier observations via
    ``history=...`` for validation/testing/online context. No history is learned
    by fit or silently retained between transform calls.
    """

    def __init__(self, dataset_id: str, config: FeatureEngineeringConfig | None = None) -> None:
        self.dataset = get_dataset_config(dataset_id)
        selected = get_feature_config(dataset_id) if config is None else config
        if not isinstance(selected, FeatureEngineeringConfig):
            raise TypeError("config must be a FeatureEngineeringConfig.")
        wind = "wd" in self.dataset.categorical_columns if selected.wind_direction is None else selected.wind_direction
        if wind and "wd" not in self.dataset.categorical_columns:
            raise ValueError("Wind direction encoding requires the configured categorical wd input.")
        if selected.station_encoding and self.dataset.station_column is None:
            raise ValueError("Station encoding requires station metadata.")
        self.config = replace(selected, wind_direction=wind)
        self.numeric_columns = tuple(numeric_features(self.dataset))
        for selector in (selected.lag_columns, selected.rolling_columns, selected.difference_columns):
            if selector is not None and set(selector) - set(self.numeric_columns):
                raise ValueError("Temporal column selectors must contain only configured numerical inputs, never targets or categories.")
        self.station_categories_: tuple[str, ...] | None = None

    def _selected(self, selector: tuple[str, ...] | None) -> list[str]:
        return [column for column in self.numeric_columns if selector is None or column in selector]

    def _validate(self, frame: pd.DataFrame) -> None:
        validate_frame(frame, self.dataset, require_target=False, ordered=True)
        require_finite_or_missing(frame, list(self.numeric_columns))
        for column in self.numeric_columns:
            if frame[column].isin(self.dataset.missing_value_markers).any():
                raise ValueError("Normalize source missing markers with clean_dataset before feature engineering.")

    def fit(self, training_data: pd.DataFrame | PreprocessingResult) -> "FeatureEngineer":
        """Learn only a sorted station vocabulary, exclusively from training data."""
        frame = training_data.data if isinstance(training_data, PreprocessingResult) else training_data
        self._validate(frame)
        if self.config.station_encoding:
            categories = tuple(sorted(frame[self.dataset.station_column].unique()))
            if not categories:
                raise ValueError("Station encoding needs nonempty training observations.")
            self.station_categories_ = categories
        return self

    def _schema(self) -> dict[str, str]:
        descriptions = {col: f"Configured original numerical input: {col}; source units preserved." for col in self.numeric_columns}
        for enabled, prefix, interpretation in (
            (self.config.hour, "hour", "hour of day 0..23, 24-hour cycle"),
            (self.config.day_of_week, "day_of_week", "weekday 0=Monday..6=Sunday, seven-day cycle"),
            (self.config.month, "month", "month position 0=January..11=December, 12-month cycle"),
        ):
            if enabled:
                for component in ("sin", "cos"):
                    descriptions[f"{prefix}_{component}"] = f"{component}(2*pi*position/period) for {interpretation}; source clock, no timezone conversion."
        if self.config.wind_direction:
            descriptions["wind_dir_sin"] = "sin(theta): clockwise meteorological bearing of wind origin; north=0 degrees, east=90 degrees."
            descriptions["wind_dir_cos"] = "cos(theta): clockwise meteorological bearing of wind origin; north=0 degrees. Not a Cartesian velocity component."
        if self.config.lag_features:
            for col in self._selected(self.config.lag_columns):
                for lag in self.config.lags:
                    descriptions[f"{col}_lag_{lag}"] = f"{col} at exactly t-{lag}h in the same uninterrupted hourly station segment."
        if self.config.rolling_statistics:
            for col in self._selected(self.config.rolling_columns):
                for window in self.config.rolling_windows:
                    for statistic in self.config.rolling_stats:
                        descriptions[f"{col}_rolling_{statistic}_{window}"] = (
                            f"Past-only {statistic} of {col} over [t-{window}h,t), within one contiguous hourly station segment; "
                            f"minimum {self.config.rolling_min_periods} valid values; std ddof={self.config.rolling_std_ddof}; NaN skipped, never filled."
                        )
        if self.config.rate_of_change:
            for col in self._selected(self.config.difference_columns):
                descriptions[f"{col}_delta_1"] = f"{col}(t)-{col}(t-1h); both values present in the same contiguous station segment."
        if self.config.missing_indicators:
            for col in self.dataset.feature_columns:
                descriptions[f"{col}_was_missing"] = f"Binary original preprocessing missing mask for {col}, including repaired measurements; no target availability feature."
        if self.config.station_encoding:
            if self.station_categories_ is None:
                raise RuntimeError("Fit station encoding on training data before requesting its schema or transforming.")
            for station in self.station_categories_:
                descriptions[f"station__{quote(station, safe='')}"] = f"One-hot station indicator for training-observed station {station!r}."
        if self.dataset.target_column in descriptions:
            raise ValueError("A generated feature name conflicts with the target.")
        return descriptions

    def get_feature_names(self) -> list[str]:
        """Return canonical original-input/group/column/window/statistic ordering."""
        return list(self._schema())

    def _validate_mask(self, mask: pd.DataFrame, frame: pd.DataFrame) -> None:
        if not isinstance(mask, pd.DataFrame) or not mask.index.equals(frame.index) or list(mask.columns) != list(self.dataset.feature_columns):
            raise ValueError("Missing mask must align with observation indices and configured input order.")
        if mask.isna().any().any() or not all(pd.api.types.is_bool_dtype(dtype) for dtype in mask.dtypes):
            raise TypeError("Missing masks must be boolean without unavailable entries.")

    def transform(
        self, observations: pd.DataFrame | PreprocessingResult, *,
        missing_mask: pd.DataFrame | None = None, target_available: pd.Series | None = None,
        history: pd.DataFrame | PreprocessingResult | None = None,
    ) -> FeatureEngineeringResult:
        """Preserve original observations and masks; append configured features only."""
        descriptions = self._schema()
        repaired_mask = anomaly_mask = None
        if isinstance(observations, PreprocessingResult):
            if missing_mask is not None or target_available is not None:
                raise ValueError("A PreprocessingResult already supplies its masks; do not override them.")
            frame = observations.data.copy(deep=True)
            missing_mask = observations.missing_mask.copy(deep=True)
            target_available = observations.target_available.copy(deep=True)
            repaired_mask = observations.repaired_mask.copy(deep=True)
            anomaly_mask = observations.anomaly_mask.copy(deep=True)
        else:
            if not isinstance(observations, pd.DataFrame):
                raise TypeError("Observations must be a DataFrame or PreprocessingResult.")
            frame = observations.copy(deep=True)
        self._validate(frame)
        if self.dataset.target_column not in frame:
            frame[self.dataset.target_column] = np.nan
        else:
            validate_frame(frame, self.dataset, ordered=True)
            require_finite_or_missing(frame, [self.dataset.target_column])
            if frame[self.dataset.target_column].isin(self.dataset.missing_value_markers).any():
                raise ValueError("Normalize target missing markers with clean_dataset before feature engineering.")
        if missing_mask is not None:
            self._validate_mask(missing_mask, frame)
        elif self.config.missing_indicators:
            raise ValueError("Original preprocessing missing_mask is required for missing indicators; current NaN cannot reveal repaired values.")
        actual_availability = frame[self.dataset.target_column].notna().rename("target_available")
        if target_available is not None:
            if not target_available.index.equals(frame.index) or target_available.isna().any() or not pd.api.types.is_bool_dtype(target_available.dtype):
                raise ValueError("Target availability must be a boolean Series aligned to observations.")
            if not np.array_equal(target_available.to_numpy(), actual_availability.to_numpy()):
                raise ValueError("Target availability disagrees with preserved target values.")
        else:
            target_available = actual_availability
        generated_names = [name for name in descriptions if name not in self.numeric_columns]
        if set(generated_names) & set(frame.columns):
            raise ValueError("Generated feature names already exist in input; transform original preprocessed observations only.")
        generated: dict[str, Any] = {}
        for enabled, prefix, positions, period in (
            (self.config.hour, "hour", frame[self.dataset.timestamp_column].dt.hour, 24),
            (self.config.day_of_week, "day_of_week", frame[self.dataset.timestamp_column].dt.day_of_week, 7),
            (self.config.month, "month", frame[self.dataset.timestamp_column].dt.month - 1, 12),
        ):
            if enabled:
                angle = 2 * np.pi * positions / period
                generated[f"{prefix}_sin"] = np.sin(angle)
                generated[f"{prefix}_cos"] = np.cos(angle)
        unknown_wind_counts: dict[str, int] = {}
        if self.config.wind_direction:
            direction = frame.wd.astype("string").str.strip().str.upper()
            unknown = direction.notna() & ~direction.isin(COMPASS_DIRECTIONS)
            unknown_wind_counts = direction.loc[unknown].value_counts().astype(int).to_dict()
            if unknown.any() and self.config.unknown_wind == "raise":
                raise ValueError(f"Unknown wind directions: {unknown_wind_counts}; use unknown_wind='nan' explicitly to retain as unavailable.")
            angle = np.deg2rad(direction.map(WIND_ANGLES_DEGREES).to_numpy(dtype=float, na_value=np.nan))
            generated["wind_dir_sin"] = np.sin(angle)
            generated["wind_dir_cos"] = np.cos(angle)
        temporal_names = [name for name in generated_names if "_lag_" in name or "_rolling_" in name or name.endswith("_delta_1")]
        if temporal_names:
            temporal = self._temporal_features(frame, temporal_names, history)
            generated.update({col: temporal[col] for col in temporal})
        elif history is not None:
            # Validate explicit context even when no temporal expansion is enabled.
            self._context(frame, history)
        if self.config.missing_indicators:
            for col in self.dataset.feature_columns:
                generated[f"{col}_was_missing"] = missing_mask[col].astype("uint8")
        unknown_stations: dict[str, int] = {}
        if self.config.station_encoding:
            station_values = frame[self.dataset.station_column]
            unknown = ~station_values.isin(self.station_categories_)
            unknown_stations = station_values.loc[unknown].value_counts().astype(int).to_dict()
            if unknown.any() and self.config.unknown_station == "raise":
                raise ValueError(f"Stations absent from the training vocabulary: {unknown_stations}")
            for station in self.station_categories_:
                generated[f"station__{quote(station, safe='')}"] = station_values.eq(station).astype("uint8")
        additions = pd.DataFrame(generated, index=frame.index).reindex(columns=generated_names)
        output = pd.concat([frame, additions], axis=1)
        metadata = tuple(col for col in frame if col not in descriptions and col != self.dataset.target_column)
        statistics = {
            "rows": len(frame), "numerical_feature_count": len(descriptions),
            "generated_missing_counts": additions.isna().sum().astype(int).to_dict(),
            "numerical_missing_counts": output[list(descriptions)].isna().sum().astype(int).to_dict(),
            "original_missing_mask_provided": missing_mask is not None,
            "unknown_wind_counts": unknown_wind_counts, "unknown_station_counts": unknown_stations,
            "historical_context_supplied": history is not None,
            "outlier_policy": "Preserved flag-only; no feature uses anomaly flags or target availability.",
        }
        return FeatureEngineeringResult(
            output, tuple(descriptions), self.dataset.target_column, metadata, descriptions, self.config,
            target_available.copy(deep=True), None if missing_mask is None else missing_mask.copy(deep=True),
            repaired_mask, anomaly_mask, statistics,
        )

    def _context(
        self, frame: pd.DataFrame, history: pd.DataFrame | PreprocessingResult | None,
    ) -> tuple[pd.DataFrame, pd.RangeIndex]:
        if history is None:
            return frame.reset_index(drop=True), pd.RangeIndex(len(frame))
        past = history.data if isinstance(history, PreprocessingResult) else history
        self._validate(past)
        previous = dict(station_frames(past, self.dataset))
        for station, group in station_frames(frame, self.dataset):
            if station in previous and not group.empty and not previous[station].empty:
                if previous[station][self.dataset.timestamp_column].max() >= group[self.dataset.timestamp_column].min():
                    raise ValueError("History must be strictly earlier than current observations in each station; overlap and future context are forbidden.")
        combined = pd.concat([past, frame], ignore_index=True)
        return combined, pd.RangeIndex(len(past), len(past) + len(frame))

    def _temporal_features(
        self, frame: pd.DataFrame, names: list[str], history: pd.DataFrame | PreprocessingResult | None,
    ) -> pd.DataFrame:
        combined, current_ids = self._context(frame, history)
        result = pd.DataFrame(np.nan, index=combined.index, columns=names)
        expected = pd.Timedelta(self.dataset.sampling_frequency)
        for _, group in station_frames(combined, self.dataset):
            group = group.sort_values(self.dataset.timestamp_column, kind="stable")
            differences = group[self.dataset.timestamp_column].diff()
            breaks = ((differences-expected).abs() > pd.Timedelta(seconds=1)) | differences.isna() if self.dataset.dataset_id == 'thermal' else differences.ne(expected)
            segments = breaks.cumsum()
            for _, segment in group.groupby(segments, sort=False):
                for col in self._selected(self.config.lag_columns) if self.config.lag_features else []:
                    for lag in self.config.lags:
                        result.loc[segment.index, f"{col}_lag_{lag}"] = segment[col].shift(lag)
                for col in self._selected(self.config.rolling_columns) if self.config.rolling_statistics else []:
                    for window in self.config.rolling_windows:
                        past = segment[col].shift(1).rolling(window, min_periods=self.config.rolling_min_periods)
                        for statistic in self.config.rolling_stats:
                            values = past.std(ddof=self.config.rolling_std_ddof) if statistic == "std" else getattr(past, statistic)()
                            result.loc[segment.index, f"{col}_rolling_{statistic}_{window}"] = values
                for col in self._selected(self.config.difference_columns) if self.config.rate_of_change else []:
                    result.loc[segment.index, f"{col}_delta_1"] = segment[col].diff()
        selected = result.loc[current_ids].copy()
        selected.index = frame.index
        return selected
