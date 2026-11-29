"""Named, training-fitted feature and independent target scaling utilities."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ._preprocessing_common import numeric_features, require_finite_or_missing
from .config import get_dataset_config

_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


class DatasetScaler:
    """Scale configured numeric features only; preserve metadata and wind direction.

    Input numeric predictor columns must appear in configuration order. Missing
    values remain missing. Fit must receive only training data; no API can infer
    whether a caller has supplied a valid chronological training partition.
    """

    def __init__(self, dataset_id: str, *, method: str = "standard", feature_names: list[str] | tuple[str, ...] | None = None) -> None:
        if method not in _SCALERS:
            raise ValueError("Scaler method must be standard, minmax, or robust.")
        self.config = get_dataset_config(dataset_id)
        self.method = method
        self.explicit_feature_schema_ = feature_names is not None
        self.feature_names_ = numeric_features(self.config) if feature_names is None else list(feature_names)
        self._validate_schema()
        self.feature_scaler_: Any = None
        self.target_scaler_: Any = None

    def _validate_schema(self) -> None:
        names = self.feature_names_
        forbidden = {self.config.target_column, self.config.timestamp_column, self.config.station_column, *self.config.categorical_columns, "target_available", "partition"}
        if not names or not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names):
            raise ValueError("Feature schema must contain unique nonempty names.")
        if set(names) & forbidden or any(name.startswith(self.config.target_column + "_") for name in names):
            raise ValueError("Feature schema cannot contain targets, target-derived inputs, timestamps, stations, or raw categories.")

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
            raise TypeError("Expected a DataFrame with unique named columns.")
        present = [col for col in frame.columns if col in self.feature_names_]
        if present != self.feature_names_:
            raise ValueError(f"Feature dimensions/order mismatch; expected {self.feature_names_}, got {present}.")
        values = frame[self.feature_names_]
        if not all(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype) for dtype in values.dtypes):
            raise TypeError("Scaling requires numeric feature types.")
        require_finite_or_missing(values, self.feature_names_)
        return values

    def _target(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame) or self.config.target_column not in frame:
            raise ValueError(f"Expected target column {self.config.target_column!r}.")
        target = frame[[self.config.target_column]]
        if not pd.api.types.is_numeric_dtype(target.iloc[:, 0]) or pd.api.types.is_bool_dtype(target.iloc[:, 0]):
            raise TypeError("Target scaling requires a numeric target.")
        require_finite_or_missing(target, [self.config.target_column])
        return target

    def fit_features(self, training_data: pd.DataFrame) -> "DatasetScaler":
        """Fit a new feature scaler using training predictors, never the target."""
        values = self._features(training_data)
        if values.empty or values.notna().sum().eq(0).any():
            raise ValueError("Every scaled feature must have at least one finite training observation.")
        self.feature_scaler_ = _SCALERS[self.method]().fit(values)
        return self

    def fit_target(self, training_data: pd.DataFrame) -> "DatasetScaler":
        """Fit an independent scaler on available training targets only."""
        target = self._target(training_data).dropna()
        if target.empty:
            raise ValueError("No available training targets for target scaling.")
        self.target_scaler_ = _SCALERS[self.method]().fit(target)
        return self

    def fit(self, training_data: pd.DataFrame, *, scale_target: bool = False) -> "DatasetScaler":
        self.fit_features(training_data)
        self.target_scaler_ = None
        if scale_target:
            self.fit_target(training_data)
        return self

    def transform_features(self, observations: pd.DataFrame) -> pd.DataFrame:
        if self.feature_scaler_ is None:
            raise RuntimeError("Fit feature scaling on training data first.")
        values = self._features(observations)
        if values.empty:
            return values.astype(float).copy()
        return pd.DataFrame(
            self.feature_scaler_.transform(values), index=observations.index, columns=self.feature_names_,
        )

    def transform_target(self, observations: pd.DataFrame) -> pd.Series:
        if self.target_scaler_ is None:
            raise RuntimeError("Fit target scaling on training data first.")
        target = self._target(observations)
        if target.empty:
            return target.iloc[:, 0].astype(float).copy()
        return pd.Series(
            self.target_scaler_.transform(target).ravel(), index=target.index, name=self.config.target_column,
        )

    def transform(self, observations: pd.DataFrame) -> pd.DataFrame:
        """Return all input columns, replacing only explicitly scaled measurements."""
        scaled = self.transform_features(observations)
        result = observations.copy(deep=True)
        # Assignment per column promotes integer inputs to floating point safely.
        for col in self.feature_names_:
            result[col] = scaled[col]
        if self.target_scaler_ is not None and self.config.target_column in result:
            result[self.config.target_column] = self.transform_target(result)
        return result

    def inverse_transform_target(self, predictions: Any) -> np.ndarray:
        if self.target_scaler_ is None:
            raise RuntimeError("Fit target scaling on training data first.")
        values = np.asarray(predictions, dtype=float)
        if values.ndim not in (1, 2) or (values.ndim == 2 and values.shape[1] != 1):
            raise ValueError("Predicted targets must have shape (n,) or (n, 1).")
        if np.isinf(values).any():
            raise ValueError("Predicted targets cannot contain infinities.")
        if not values.size:
            return values.copy()
        return self.target_scaler_.inverse_transform(values.reshape(-1, 1)).reshape(values.shape)

    def save(self, path: Path | str) -> None:
        if self.feature_scaler_ is None and self.target_scaler_ is None:
            raise RuntimeError("Fit a scaler before saving.")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)

    @classmethod
    def load(cls, path: Path | str) -> "DatasetScaler":
        """Load a trusted local joblib artifact; never load untrusted pickle files."""
        scaler = joblib.load(path)
        if not isinstance(scaler, cls):
            raise TypeError("Saved artifact is not a DatasetScaler.")
        current = get_dataset_config(scaler.config.dataset_id)
        if (
            (not getattr(scaler, "explicit_feature_schema_", False) and scaler.feature_names_ != numeric_features(current))
            or scaler.config.feature_columns != current.feature_columns
            or scaler.config.categorical_columns != current.categorical_columns
            or scaler.config.target_column != current.target_column
            or scaler.config.target_unit != current.target_unit
        ):
            raise ValueError("Saved scaler configuration does not match the current dataset schema.")
        # Resolve metadata paths again so trusted artifacts survive repository moves.
        scaler.config = current
        scaler._validate_schema()
        if scaler.feature_scaler_ is not None and scaler.feature_scaler_.n_features_in_ != len(scaler.feature_names_):
            raise ValueError("Saved scaler feature dimensions disagree with its schema.")
        return scaler
