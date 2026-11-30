"""Causal input repair and explicit training-only preprocessing state.

Cleaning is stateless. ``fit`` learns optional training medians and global
detector parameters, never stream history. ``transform`` is independent by
default. Opt into ordered streaming with ``carry_history=True``; use
``reset_history`` between unrelated streams or experimental partitions.
"""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ._preprocessing_common import (
    mask_counts, numeric_features, require_finite_or_missing, station_frames, temporal_keys, validate_frame,
)
from .config import get_dataset_config


class ConflictingTimestampError(ValueError):
    """A cleaning conflict with a machine-readable partial quality report."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        super().__init__(
            f"{report['conflicting_timestamps']} conflicting temporal identifiers; "
            "choose duplicate_policy='keep_first' or 'keep_last' explicitly."
        )


def temporal_gap_report(frame: pd.DataFrame, dataset_id: str) -> dict[str, Any]:
    """Identify unsupported hourly intervals separately for each station."""
    config = get_dataset_config(dataset_id)
    expected = pd.Timedelta(config.sampling_frequency)
    gaps = []
    irregular = 0
    for station, group in station_frames(frame, config):
        times = group[config.timestamp_column].drop_duplicates().sort_values().reset_index(drop=True)
        delta = times.diff()
        irregular += int(delta.dropna().ne(expected).sum())
        for position in delta[delta > expected].index:
            gaps.append({
                "station": station if config.station_column else None,
                "previous_timestamp": times.iloc[position - 1].isoformat(),
                "next_timestamp": times.iloc[position].isoformat(),
                "duration_hours": float(delta.iloc[position] / pd.Timedelta(hours=1)),
                "missing_hourly_observations": max(int(delta.iloc[position] / expected) - 1, 0),
            })
    return {"count": len(gaps), "irregular_intervals": irregular, "intervals": gaps}


def clean_dataset(
    dataframe: pd.DataFrame, dataset_id: str,
    *, duplicate_policy: Literal["raise", "keep_first", "keep_last"] = "raise",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize configured missing markers/infinities, deduplicate, and sort.

    Numeric strings and malformed timestamps are rejected explicitly rather
    than guessed. All raw columns are retained. Exact duplicates are removed
    before resolving conflicts. Keep policies use original input row order.
    """
    config = get_dataset_config(dataset_id)
    if duplicate_policy not in {"raise", "keep_first", "keep_last"}:
        raise ValueError("Unknown duplicate resolution policy.")
    if not isinstance(dataframe, pd.DataFrame) or not dataframe.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique column names.")
    columns = [*config.feature_columns, config.target_column]
    missing = set(columns + temporal_keys(config)) - set(dataframe.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = dataframe.copy(deep=True)
    original_missing = mask_counts(frame[columns].isna())
    marker_counts = {}
    # Recognize explicit source markers before checking numeric dtypes.
    for column in columns:
        marked = frame[column].isin(config.missing_value_markers)
        marker_counts[column] = int(marked.sum())
        frame[column] = frame[column].mask(marked).infer_objects()
    validate_frame(frame, config)
    numeric_columns = [*numeric_features(config), config.target_column]
    infinite_counts = {}
    for column in numeric_columns:
        infinite = pd.Series(np.isinf(frame[column].to_numpy(dtype=float, na_value=np.nan)), index=frame.index)
        infinite_counts[column] = int(infinite.sum())
        frame[column] = frame[column].mask(infinite)
    # Duplicates refer to the original observations, before normalization.
    exact = dataframe.duplicated(keep="first").to_numpy()
    frame = frame.iloc[np.flatnonzero(~exact)].copy()
    keys = temporal_keys(config)
    conflicting = frame.duplicated(keys, keep=False)
    conflict_ids = frame.loc[conflicting, keys].drop_duplicates()
    report: dict[str, Any] = {
        "dataset_id": config.dataset_id,
        "original_rows": len(dataframe),
        "exact_duplicates_removed": int(exact.sum()),
        "conflicting_timestamps": len(conflict_ids),
        "conflicting_observations": int(conflicting.sum()),
        "conflict_examples": [
            {key: value.isoformat() if isinstance(value, pd.Timestamp) else str(value) for key, value in row.items()}
            for row in conflict_ids.head(5).to_dict("records")
        ],
        "duplicate_policy": duplicate_policy,
        "original_missing_counts": original_missing,
        "invalid_marker_counts": marker_counts,
        "infinite_value_counts": infinite_counts,
        "malformed_observations": 0,
    }
    if len(conflict_ids) and duplicate_policy == "raise":
        raise ConflictingTimestampError(report)
    if len(conflict_ids):
        frame = frame.drop_duplicates(keys, keep="first" if duplicate_policy == "keep_first" else "last")
    frame = frame.sort_values(keys, kind="stable").reset_index(drop=True)
    report.update({
        "cleaned_rows": len(frame),
        "conflict_rows_removed": len(dataframe) - int(exact.sum()) - len(frame),
        "missing_feature_counts": mask_counts(frame[list(config.feature_columns)].isna()),
        "missing_target_count": int(frame[config.target_column].isna().sum()),
        "number_of_stations": int(frame[config.station_column].nunique()) if config.station_column else None,
        "temporal_gaps": temporal_gap_report(frame, dataset_id),
        "decisions": [
            "Only configured missing markers and numerical infinities are replaced with NaN; valid negative temperatures are retained.",
            "Exact raw duplicates are removed. Conflicting temporal identifiers use the explicit duplicate policy; no averaging.",
            "Missing targets and temporal metadata are retained. No imputation, outlier correction, or scaling in stateless cleaning.",
            "Malformed numeric types, missing station IDs, and malformed timestamps cause explicit errors.",
        ],
    })
    return frame, report


def forward_fill_features(
    frame: pd.DataFrame, dataset_id: str, *, limit: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill at most ``limit`` consecutive missing hours within a station/segment.

    Any interval other than the configured one-hour sampling resets the fill.
    Targets are never included. The returned mask marks repaired input cells.
    """
    config = get_dataset_config(dataset_id)
    validate_frame(frame, config, ordered=True)
    require_finite_or_missing(frame, [*numeric_features(config), config.target_column])
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("Forward-fill limit must be a non-negative integer.")
    result = frame.copy(deep=True)
    columns = list(config.feature_columns)
    if limit:
        expected = pd.Timedelta(config.sampling_frequency)
        for _, group in station_frames(frame, config):
            segments = group[config.timestamp_column].diff().ne(expected).cumsum()
            filled = group[columns].groupby(segments, sort=False).ffill(limit=limit)
            result.loc[group.index, columns] = filled
    repaired = frame[columns].isna() & result[columns].notna()
    return result, repaired


def repair_confirmed_inputs(
    frame: pd.DataFrame, dataset_id: str, confirmed_invalid: pd.DataFrame,
    *, limit: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Opt-in causal correction of explicitly confirmed invalid numeric inputs.

    Detection alone never invokes this function. Masks must align exactly with
    the already cleaned frame and contain only configured numeric predictors.
    """
    config = get_dataset_config(dataset_id)
    validate_frame(frame, config, ordered=True)
    columns = numeric_features(config)
    if not confirmed_invalid.index.equals(frame.index) or list(confirmed_invalid.columns) != columns:
        raise ValueError("Confirmed-invalid mask must match the frame index and numeric feature order.")
    if confirmed_invalid.isna().any().any() or not all(pd.api.types.is_bool_dtype(dtype) for dtype in confirmed_invalid.dtypes):
        raise TypeError("Confirmed-invalid masks must contain boolean values without missing entries.")
    result = frame.copy(deep=True)
    result[columns] = result[columns].mask(confirmed_invalid)
    repaired, repaired_mask = forward_fill_features(result, dataset_id, limit=limit)
    return repaired, {
        "confirmed_invalid_counts": mask_counts(confirmed_invalid),
        "repaired_input_counts": mask_counts(repaired_mask),
        "unresolved_feature_counts": mask_counts(repaired[list(config.feature_columns)].isna()),
    }


@dataclass
class PreprocessingResult:
    """Aligned data, original availability, input repair, and anomaly diagnostics."""

    data: pd.DataFrame
    missing_mask: pd.DataFrame
    repaired_mask: pd.DataFrame
    target_available: pd.Series
    anomaly_mask: pd.DataFrame
    statistics: dict[str, Any]


class DatasetPreprocessor:
    """Separate training fit from causal transformation and optional stream state."""

    def __init__(
        self, dataset_id: str, *, forward_fill_limit: int = 3,
        median_fallback: bool = False, outlier_method: str = "rolling_hampel",
        threshold: float = 3.0, window_hours: int = 24, min_history: int = 6,
    ) -> None:
        self.config = get_dataset_config(dataset_id)
        if not isinstance(forward_fill_limit, int) or isinstance(forward_fill_limit, bool) or forward_fill_limit < 0:
            raise ValueError("Forward-fill limit must be a non-negative integer.")
        if outlier_method not in {"none", "sigma", "hampel", "rolling_hampel"}:
            raise ValueError("Unknown outlier detection method.")
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Anomaly threshold must be finite and positive.")
        if not isinstance(window_hours, int) or isinstance(window_hours, bool) or window_hours <= 0:
            raise ValueError("window_hours must be a positive integer.")
        if not isinstance(min_history, int) or isinstance(min_history, bool) or min_history <= 0:
            raise ValueError("min_history must be a positive integer.")
        self.forward_fill_limit = forward_fill_limit
        self.median_fallback = median_fallback
        self.outlier_method = outlier_method
        self.threshold = threshold
        self.window_hours = window_hours
        self.min_history = min_history
        self._fitted = False
        self.medians_: dict[str, pd.Series] = {}
        self.detector_: Any = None
        self._history: pd.DataFrame | None = None
        self._last_result: PreprocessingResult | None = None

    def fit(self, training_data: pd.DataFrame) -> "DatasetPreprocessor":
        """Learn numeric medians and optional global detector statistics on training only."""
        from .outlier_detection import StatisticalOutlierDetector

        clean, _ = clean_dataset(training_data, self.config.dataset_id)
        if clean.empty:
            raise ValueError("Training data cannot be empty.")
        self.medians_ = {}
        if self.median_fallback:
            self.medians_ = {
                station: group[numeric_features(self.config)].median()
                for station, group in station_frames(clean, self.config)
            }
        self.detector_ = None
        if self.outlier_method in {"sigma", "hampel"}:
            self.detector_ = StatisticalOutlierDetector(
                self.config.dataset_id, method=self.outlier_method, k=self.threshold,
            ).fit(clean)
        self._fitted = True
        self._last_result = None
        self.reset_history()
        return self

    def reset_history(self) -> None:
        """Discard causal history without changing learned training statistics."""
        self._history = None

    def transform(self, observations: pd.DataFrame, *, carry_history: bool = False) -> PreprocessingResult:
        """Transform without refitting; streaming chunks must be strictly consecutive in time.

        Missing input masks refer to cleaned, deduplicated observations before
        repairs. Past raw measurements, not filled or median-repaired outputs,
        are used as history. ``fit`` never implicitly seeds that history.
        """
        from .outlier_detection import causal_rolling_hampel

        if not self._fitted:
            raise RuntimeError("Call fit(training_data) before transform.")
        # Online sensor packets may not include a ground-truth label at all.
        if self.config.target_column not in observations:
            observations = observations.assign(**{self.config.target_column: np.nan})
        clean, cleaning_report = clean_dataset(observations, self.config.dataset_id)
        history = self._history if carry_history else None
        if history is not None:
            previous = dict(station_frames(history, self.config))
            for station, group in station_frames(clean, self.config):
                if station in previous and not group.empty:
                    if group[self.config.timestamp_column].min() <= previous[station][self.config.timestamp_column].max():
                        raise ValueError("Streaming chunks must not overlap or move backwards within a station.")
        offset = 0 if history is None else len(history)
        combined = clean.copy() if history is None else pd.concat([history, clean], ignore_index=True)
        current_ids = pd.RangeIndex(offset, offset + len(clean))
        combined = combined.sort_values(temporal_keys(self.config), kind="stable")
        filled, _ = forward_fill_features(combined, self.config.dataset_id, limit=self.forward_fill_limit)
        columns = list(self.config.feature_columns)
        numeric = numeric_features(self.config)
        if self.median_fallback:
            for station, group in station_frames(filled, self.config):
                medians = self.medians_.get(station)
                if medians is not None:
                    filled.loc[group.index, numeric] = group[numeric].fillna(medians)
        if self.outlier_method == "rolling_hampel":
            detection = causal_rolling_hampel(
                combined, self.config.dataset_id, window_hours=self.window_hours,
                k=self.threshold, min_history=self.min_history,
            )
        elif self.detector_ is not None:
            detection = self.detector_.detect(combined)
        else:
            detection = None
        output = filled.loc[current_ids].reset_index(drop=True)
        original_missing = clean[columns].isna()
        repaired = original_missing & output[columns].notna()
        anomalies = pd.DataFrame(False, index=clean.index, columns=numeric) if detection is None else detection.mask.loc[current_ids].reset_index(drop=True)
        statistics = {
            "cleaning": cleaning_report,
            "repaired_input_counts": mask_counts(repaired),
            "repaired_observations": int(repaired.any(axis=1).sum()),
            "unresolved_feature_counts": mask_counts(output[columns].isna()),
            "unresolved_observations": int(output[columns].isna().any(axis=1).sum()),
            "missing_target_count": int(clean[self.config.target_column].isna().sum()),
            "anomaly_counts": mask_counts(anomalies),
            "anomalous_observations": int(anomalies.any(axis=1).sum()),
            "history_carried": carry_history,
            "median_fallback": self.median_fallback,
            "outlier_policy": "flag_only",
        }
        result = PreprocessingResult(
            output, original_missing, repaired, clean[self.config.target_column].notna().rename("target_available"),
            anomalies, statistics,
        )
        if carry_history:
            horizon = pd.Timedelta(hours=max(self.window_hours, self.forward_fill_limit + 1))
            tails = []
            for _, group in station_frames(combined, self.config):
                time = group[self.config.timestamp_column]
                tails.append(group.loc[time >= time.max() - horizon])
            self._history = pd.concat(tails, ignore_index=True) if tails else None
        self._last_result = result
        return result

    def get_anomaly_masks(self) -> pd.DataFrame:
        if self._last_result is None:
            raise RuntimeError("Transform observations before retrieving masks.")
        return self._last_result.anomaly_mask.copy(deep=True)

    def get_statistics(self) -> dict[str, Any]:
        from copy import deepcopy

        if self._last_result is None:
            raise RuntimeError("Transform observations before retrieving statistics.")
        return deepcopy(self._last_result.statistics)
