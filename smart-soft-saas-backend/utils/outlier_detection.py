"""Training-fitted and strictly historical univariate input anomaly detection.

All methods flag values without correcting them. Targets are never accessed.
Zero dispersion uses an absolute numerical tolerance rather than division by
zero: constant histories do not flag their constant value but flag departures.
"""

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pandas as pd

from ._preprocessing_common import (
    mask_counts, numeric_features, require_finite_or_missing, station_frames, validate_frame,
)
from .config import get_dataset_config

MAD_NORMAL_FACTOR = 1.4826
ZERO_SCALE_TOLERANCE = 1e-12


@dataclass
class DetectionResult:
    """Aligned flags, reference location/dispersion, and reference eligibility."""

    mask: pd.DataFrame
    statistics: dict[str, Any]
    center: pd.DataFrame
    scale: pd.DataFrame
    eligible: pd.DataFrame


def _validate_threshold(k: float) -> None:
    if not np.isfinite(k) or k <= 0:
        raise ValueError("Anomaly threshold k must be finite and positive.")


def _result(
    values: pd.DataFrame, center: pd.DataFrame, scale: pd.DataFrame,
    eligible: pd.DataFrame, *, method: str, k: float,
) -> DetectionResult:
    mask = (values.sub(center).abs() > k * scale.clip(lower=ZERO_SCALE_TOLERANCE)) & eligible
    mask = mask.fillna(False).astype(bool)
    return DetectionResult(mask, {
        "method": method, "threshold": k,
        "anomaly_counts": mask_counts(mask),
        "anomalous_observations": int(mask.any(axis=1).sum()),
        "eligible_counts": mask_counts(eligible),
        "insufficient_reference_counts": mask_counts(values.notna() & ~eligible),
        "policy": "Flag only; high concentrations may be genuine environmental events.",
        "zero_scale_tolerance": ZERO_SCALE_TOLERANCE,
    }, center, scale, eligible)


class StatisticalOutlierDetector:
    """Fit station-specific 3-Sigma or global Hampel parameters on training only."""

    def __init__(self, dataset_id: str, *, method: str = "sigma", k: float = 3.0) -> None:
        self.config = get_dataset_config(dataset_id)
        if method not in {"sigma", "hampel"}:
            raise ValueError("Statistical detector method must be 'sigma' or 'hampel'.")
        _validate_threshold(k)
        self.method = method
        self.k = k
        self.parameters_: dict[str, dict[str, pd.Series]] = {}
        self._fitted = False

    def fit(self, training_data: pd.DataFrame) -> "StatisticalOutlierDetector":
        validate_frame(training_data, self.config, require_target=False)
        columns = numeric_features(self.config)
        require_finite_or_missing(training_data, columns)
        if training_data.empty:
            raise ValueError("Training data cannot be empty.")
        parameters = {}
        for station, group in station_frames(training_data, self.config):
            values = group[columns]
            if self.method == "sigma":
                center = values.mean()
                scale = values.std(ddof=0)
            else:
                center = values.median()
                scale = values.sub(center).abs().median() * MAD_NORMAL_FACTOR
            parameters[station] = {"center": center, "scale": scale, "count": values.count()}
        self.parameters_ = parameters
        self._fitted = True
        return self

    def detect(self, observations: pd.DataFrame) -> DetectionResult:
        """Use fixed training references; unseen stations remain ineligible."""
        if not self._fitted:
            raise RuntimeError("Fit on training data before detecting anomalies.")
        validate_frame(observations, self.config, require_target=False)
        columns = numeric_features(self.config)
        require_finite_or_missing(observations, columns)
        center = pd.DataFrame(np.nan, index=observations.index, columns=columns)
        scale = center.copy()
        for station, group in station_frames(observations, self.config):
            parameters = self.parameters_.get(station)
            if parameters is not None:
                center.loc[group.index] = np.tile(parameters["center"].to_numpy(), (len(group), 1))
                scale.loc[group.index] = np.tile(parameters["scale"].to_numpy(), (len(group), 1))
        values = observations[columns]
        eligible = values.notna() & center.notna() & scale.notna()
        result = _result(values, center, scale, eligible, method=self.method, k=self.k)
        result.statistics["reference_scope"] = "Training data only, independently per station. No refitting during detect."
        return result


def causal_rolling_hampel(
    observations: pd.DataFrame, dataset_id: str, *, window_hours: int = 24,
    k: float = 3.0, min_history: int = 6,
) -> DetectionResult:
    """Use exact MAD of finite past values in [t-window_hours, t), per station.

    The current observation and all future observations are excluded from its
    reference. Missing histories are skipped, and insufficient history yields
    no flag plus an ineligible mask. The window is elapsed time, not row count.
    Chunked matrices keep exact MAD computation bounded in memory.
    """
    config = get_dataset_config(dataset_id)
    _validate_threshold(k)
    if not isinstance(window_hours, int) or isinstance(window_hours, bool) or window_hours <= 0:
        raise ValueError("window_hours must be a positive integer.")
    if not isinstance(min_history, int) or isinstance(min_history, bool) or min_history <= 0:
        raise ValueError("min_history must be a positive integer.")
    validate_frame(observations, config, require_target=False, ordered=True)
    columns = numeric_features(config)
    require_finite_or_missing(observations, columns)
    center = pd.DataFrame(np.nan, index=observations.index, columns=columns)
    scale = center.copy()
    eligible = pd.DataFrame(False, index=observations.index, columns=columns)
    duration = pd.Timedelta(hours=window_hours).value
    for _, group in station_frames(observations, config):
        n = len(group)
        if not n:
            continue
        times = pd.DatetimeIndex(group[config.timestamp_column]).as_unit("ns").asi8
        left = np.searchsorted(times, times - duration, side="left")
        counts = np.arange(n) - left
        maximum_history = int(counts.max())
        if maximum_history == 0:
            continue
        lags = np.arange(1, maximum_history + 1)
        values = group[columns].to_numpy(dtype=float, na_value=np.nan)
        group_center = np.full_like(values, np.nan)
        group_scale = np.full_like(values, np.nan)
        group_eligible = np.zeros(values.shape, dtype=bool)
        # Bound each temporary cube to about one million numeric entries.
        batch_size = max(1, min(4096, 1_000_000 // (maximum_history * len(columns))))
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rows = np.arange(start, stop)
            indices = rows[:, None] - lags[None, :]
            valid = indices >= left[rows, None]
            history = values[np.maximum(indices, 0)].copy()
            history[~valid] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                medians = np.nanmedian(history, axis=1)
                mad = np.nanmedian(np.abs(history - medians[:, None, :]), axis=1)
            enough = np.isfinite(history).sum(axis=1) >= min_history
            group_center[start:stop] = np.where(enough, medians, np.nan)
            group_scale[start:stop] = np.where(enough, MAD_NORMAL_FACTOR * mad, np.nan)
            group_eligible[start:stop] = enough & np.isfinite(values[start:stop])
        center.loc[group.index] = group_center
        scale.loc[group.index] = group_scale
        eligible.loc[group.index] = group_eligible
    result = _result(observations[columns], center, scale, eligible, method="causal_rolling_hampel", k=k)
    result.statistics.update({
        "window_hours": window_hours, "min_history": min_history,
        "reference_scope": "Past raw inputs in [t-window, t), separately per station; current observation excluded.",
    })
    return result
