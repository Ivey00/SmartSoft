"""Indexed hourly windows: one base array and valid indices, not duplicated windows."""

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .config import TimeSeriesConfig, get_dataset_config

DEFAULT_MATERIALIZATION_LIMIT = 256 * 1024**2
REJECTION_PRIORITY = (
    "incomplete_window", "target_outside_partition", "temporal_gap",
    "nonfinite_input_history", "missing_or_nonfinite_target",
)


@dataclass
class SequenceSample:
    inputs: np.ndarray
    target: float
    original_target: float
    endpoint_timestamp: np.datetime64
    target_timestamp: np.datetime64
    station: str | None
    start_index: int
    end_index: int
    target_index: int
    sample_id: str = ""


@dataclass
class SequenceBatch:
    inputs: np.ndarray
    targets: np.ndarray
    original_targets: np.ndarray
    endpoint_timestamps: np.ndarray
    target_timestamps: np.ndarray
    stations: np.ndarray
    start_indices: np.ndarray
    end_indices: np.ndarray
    target_indices: np.ndarray
    sample_ids: np.ndarray | None = None


class IndexedSequenceDataset:
    """Map-style lazy sequences from exactly one chronological partition.

    Start candidates are 0,stride,2*stride,... separately within each station.
    Incomplete tail windows are explicitly rejected, never shortened. All
    accepted samples are ordered globally by input endpoint time then station.
    Horizon zero uses y(t) for input history [t-W+1,t]. Positive horizons use
    y(t+h) and additionally require uninterrupted timestamps through t+h.
    """

    def __init__(
        self, dataframe: pd.DataFrame, feature_names: list[str] | tuple[str, ...],
        target_column: str, *, dataset_id: str, partition_name: str = "unspecified",
        window_size: int = 24, stride: int = 1, prediction_horizon: int = 0,
        sampling_frequency: str = "1h", original_targets: pd.Series | None = None,
        require_target: bool = True,
    ) -> None:
        TimeSeriesConfig(window_size=window_size, stride=stride, prediction_horizon=prediction_horizon, sampling_frequency=sampling_frequency)
        config = get_dataset_config(dataset_id)
        names = list(feature_names)
        forbidden = {target_column, config.timestamp_column, config.station_column, "partition", "target_available", *config.categorical_columns}
        if not names or len(set(names)) != len(names) or not all(isinstance(name, str) for name in names):
            raise ValueError("An ordered, unique, nonempty numerical feature schema is required.")
        if set(names) & forbidden or any(name.startswith(target_column + "_") for name in names):
            raise ValueError("Targets, target histories/indicators, categories and temporal metadata cannot be inputs.")
        if target_column != config.target_column:
            raise ValueError("Target column must match the centralized task configuration.")
        required = [*names, target_column, config.timestamp_column] + ([config.station_column] if config.station_column else [])
        if not dataframe.columns.is_unique or set(required) - set(dataframe):
            raise ValueError("Missing required sequence columns or duplicate column names.")
        if "partition" in dataframe:
            labels = dataframe["partition"]
            if labels.isna().any() or labels.nunique() != 1 or (partition_name != "unspecified" and str(labels.iloc[0]) != partition_name):
                raise ValueError("A sequence dataset must contain exactly one matching partition.")
        time = dataframe[config.timestamp_column]
        if not pd.api.types.is_datetime64_any_dtype(time) or time.isna().any():
            raise ValueError("Valid datetime timestamps are required.")
        keys = ([config.station_column] if config.station_column else []) + [config.timestamp_column]
        if dataframe.duplicated(keys).any() or not dataframe.index.is_unique:
            raise ValueError("Sequence observations must have unique temporal identifiers and row indices.")
        if config.station_column and (dataframe[config.station_column].isna().any() or not dataframe[config.station_column].map(lambda value: isinstance(value, str) and bool(value.strip())).all()):
            raise ValueError("Station identifiers must be nonempty strings.")
        if not all(pd.api.types.is_numeric_dtype(dataframe[col]) for col in [*names, target_column]):
            raise TypeError("Sequence inputs and targets must be numeric.")
        if original_targets is not None and not original_targets.index.equals(dataframe.index):
            raise ValueError("Original targets must align exactly with source observation indices.")
        order = dataframe.sort_values(keys, kind="stable").index
        frame = dataframe.loc[order]
        values = frame[names].to_numpy(dtype=np.float64, na_value=np.nan)
        with np.errstate(over="ignore"):
            features = np.ascontiguousarray(values, dtype=np.float32)
        if (np.isfinite(values) & np.isinf(features)).any():
            raise ValueError("Finite inputs exceed float32 range; do not silently overflow model features.")
        self.feature_array = features
        self.target_array = np.ascontiguousarray(frame[target_column].to_numpy(dtype=np.float64, na_value=np.nan))
        self.original_target_array = self.target_array.copy() if original_targets is None else np.ascontiguousarray(original_targets.loc[order].to_numpy(dtype=np.float64, na_value=np.nan))
        if not np.array_equal(np.isfinite(self.target_array), np.isfinite(self.original_target_array)):
            raise ValueError("Scaled and original target availability must agree.")
        self.timestamp_timezone = str(time.dt.tz) if time.dt.tz is not None else None
        self.timestamp_array = pd.DatetimeIndex(frame[config.timestamp_column]).as_unit("ns").asi8.copy().view("datetime64[ns]")
        if config.station_column:
            codes, station_names = pd.factorize(frame[config.station_column], sort=True)
            self.station_names = tuple(str(station) for station in station_names)
            self.station_codes = codes.astype(np.int32)
        else:
            self.station_names = (None,)
            self.station_codes = np.zeros(len(frame), dtype=np.int32)
        self.feature_names = tuple(names)
        self.dataset_id = dataset_id
        self.feature_schema_digest = hashlib.sha256(json.dumps(names).encode("utf-8")).hexdigest()
        self.target_column = target_column
        self.partition_name = partition_name
        self.window_size, self.stride, self.prediction_horizon = window_size, stride, prediction_horizon
        self.sampling_frequency = sampling_frequency
        valid_starts, valid_ends, valid_targets = [], [], []
        per_station = {}
        self.candidate_count = 0
        self.rejection_counts = {name: 0 for name in REJECTION_PRIORITY}
        self.overlapping_diagnostic_counts = {name: 0 for name in REJECTION_PRIORITY}
        for code, station in enumerate(self.station_names):
            row_positions = np.flatnonzero(self.station_codes == code)
            if not len(row_positions):
                continue
            first, n = int(row_positions[0]), len(row_positions)
            starts = np.arange(0, n, stride, dtype=np.int64)
            ends = starts + window_size - 1
            targets = ends + prediction_horizon
            complete = ends < n
            target_inside = targets < n
            bounded_ends = np.minimum(ends, n - 1)
            bounded_targets = np.minimum(targets, n - 1)
            local_time = self.timestamp_array[first:first + n]
            differences = np.diff(local_time)
            expected = pd.Timedelta(sampling_frequency).to_timedelta64()
            bad_link = np.r_[False, np.abs(differences-expected) > np.timedelta64(1,'s') if dataset_id == 'thermal' else differences != expected]
            bad_link_prefix = np.cumsum(bad_link)
            bad_input = ~np.isfinite(self.feature_array[first:first + n]).all(axis=1)
            bad_input_prefix = np.r_[0, np.cumsum(bad_input)]
            flags = {
                "incomplete_window": ~complete,
                "target_outside_partition": complete & ~target_inside,
                "temporal_gap": complete & target_inside & (bad_link_prefix[bounded_targets] - bad_link_prefix[starts] > 0),
                "nonfinite_input_history": complete & (bad_input_prefix[bounded_ends + 1] - bad_input_prefix[starts] > 0),
                "missing_or_nonfinite_target": target_inside & ~np.isfinite(self.target_array[first + bounded_targets]) if require_target else np.zeros(len(starts),dtype=bool),
            }
            accepted = np.ones(len(starts), dtype=bool)
            exclusive = {}
            for reason in REJECTION_PRIORITY:
                exclusive[reason] = int((accepted & flags[reason]).sum())
                self.rejection_counts[reason] += exclusive[reason]
                self.overlapping_diagnostic_counts[reason] += int(flags[reason].sum())
                accepted &= ~flags[reason]
            valid_starts.append(starts[accepted] + first)
            valid_ends.append(ends[accepted] + first)
            valid_targets.append(targets[accepted] + first)
            self.candidate_count += len(starts)
            per_station[station or "single_series"] = {
                "observations": n, "candidate_sequences": len(starts), "valid_sequences": int(accepted.sum()),
                "rejected_sequences": int((~accepted).sum()), "exclusive_rejections": exclusive,
                "available_targets": int(np.isfinite(self.original_target_array[first:first + n]).sum()),
            }
        self.valid_start_indices = np.concatenate(valid_starts) if valid_starts else np.array([], dtype=np.int64)
        self.valid_end_indices = np.concatenate(valid_ends) if valid_ends else np.array([], dtype=np.int64)
        self.valid_target_indices = np.concatenate(valid_targets) if valid_targets else np.array([], dtype=np.int64)
        ordering = np.lexsort((self.station_codes[self.valid_end_indices], self.timestamp_array[self.valid_end_indices]))
        for name in ("valid_start_indices", "valid_end_indices", "valid_target_indices"):
            setattr(self, name, getattr(self, name)[ordering])
        self.per_station = per_station
        for value in (self.feature_array, self.target_array, self.original_target_array, self.timestamp_array, self.station_codes, self.valid_start_indices, self.valid_end_indices, self.valid_target_indices):
            value.setflags(write=False)

    def __len__(self) -> int:
        return len(self.valid_start_indices)

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self), self.window_size, len(self.feature_names)

    @property
    def endpoint_timestamps(self) -> np.ndarray:
        return self.timestamp_array[self.valid_end_indices]

    @property
    def target_timestamps(self) -> np.ndarray:
        return self.timestamp_array[self.valid_target_indices]

    @property
    def stations(self) -> np.ndarray:
        return np.asarray(self.station_names, dtype=object)[self.station_codes[self.valid_end_indices]]

    def sample_id(self, index: int) -> str:
        end, target = int(self.valid_end_indices[index]), int(self.valid_target_indices[index])
        identity = [self.dataset_id, self.partition_name, self.station_names[self.station_codes[end]],
                    int(self.timestamp_array[end].astype("int64")), int(self.timestamp_array[target].astype("int64")),
                    self.window_size, self.prediction_horizon, self.feature_schema_digest]
        return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode("utf-8")).hexdigest()

    @property
    def sample_ids(self) -> np.ndarray:
        """Stable identity hashes; allocated only when explicitly requested."""
        return np.asarray([self.sample_id(index) for index in range(len(self))], dtype=object)

    def __getitem__(self, index: int) -> SequenceSample:
        if not isinstance(index, (int, np.integer)):
            raise TypeError("Use integer indexing or get_batch for explicit sample indices.")
        start, end, target = (int(indices[index]) for indices in (self.valid_start_indices, self.valid_end_indices, self.valid_target_indices))
        return SequenceSample(
            self.feature_array[start:end + 1], float(self.target_array[target]), float(self.original_target_array[target]),
            self.timestamp_array[end], self.timestamp_array[target], self.station_names[self.station_codes[end]], start, end, target, self.sample_id(index),
        )

    def memory_estimate(self, n_samples: int | None = None) -> dict[str, int]:
        n = len(self) if n_samples is None else n_samples
        resident = sum(value.nbytes for value in (
            self.feature_array, self.target_array, self.original_target_array, self.timestamp_array,
            self.station_codes, self.valid_start_indices, self.valid_end_indices, self.valid_target_indices,
        ))
        x = n * self.window_size * len(self.feature_names) * np.dtype("float32").itemsize
        metadata = n * (8 * 7 + np.dtype(object).itemsize + 128)
        return {"resident_array_bytes": resident, "materialized_input_bytes": x,
                "materialized_payload_estimate_bytes": x + metadata,
                "batch_gather_index_bytes": n * self.window_size * 8}

    def get_batch(self, indices: Any, *, max_bytes: int | None = DEFAULT_MATERIALIZATION_LIMIT) -> SequenceBatch:
        selected = np.asarray(indices)
        if selected.ndim == 1 and selected.size == 0:
            selected = selected.astype(np.int64)
        if selected.ndim != 1 or not np.issubdtype(selected.dtype, np.integer):
            raise TypeError("Batch indices must be a one-dimensional integer array.")
        estimate = self.memory_estimate(len(selected))
        required = estimate["materialized_payload_estimate_bytes"] + estimate["batch_gather_index_bytes"]
        if max_bytes is not None and required > max_bytes:
            raise MemoryError(f"Batch requires approximately {required:,} bytes; inspect memory_estimate or explicitly raise max_bytes.")
        starts, ends, targets = (values[selected] for values in (self.valid_start_indices, self.valid_end_indices, self.valid_target_indices))
        positions = starts[:, None] + np.arange(self.window_size)[None, :]
        return SequenceBatch(
            self.feature_array[positions], self.target_array[targets], self.original_target_array[targets],
            self.timestamp_array[ends], self.timestamp_array[targets],
            np.asarray(self.station_names, dtype=object)[self.station_codes[ends]], starts, ends, targets,
            np.asarray([self.sample_id(int(index)) for index in selected], dtype=object),
        )

    def iter_batches(self, batch_size: int = 1024) -> Iterator[SequenceBatch]:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        for start in range(0, len(self), batch_size):
            yield self.get_batch(np.arange(start, min(start + batch_size, len(self))))

    def materialize(self, *, max_bytes: int | None = DEFAULT_MATERIALIZATION_LIMIT) -> SequenceBatch:
        """Explicit allocation, guarded at 256 MiB by default; never truncate samples."""
        estimate = self.memory_estimate()
        if max_bytes is not None and estimate["materialized_payload_estimate_bytes"] > max_bytes:
            raise MemoryError(f"Materialization requires about {estimate['materialized_payload_estimate_bytes']:,} bytes; use batches or explicitly set max_bytes.")
        inputs = np.empty(self.shape, dtype=np.float32)
        offset = 0
        for batch in self.iter_batches():
            inputs[offset:offset + len(batch.targets)] = batch.inputs
            offset += len(batch.targets)
        targets = self.valid_target_indices
        return SequenceBatch(inputs, self.target_array[targets], self.original_target_array[targets], self.endpoint_timestamps,
                             self.target_timestamps, self.stations, self.valid_start_indices.copy(), self.valid_end_indices.copy(), targets.copy(), self.sample_ids)

    def as_torch(self) -> "TorchSequenceDataset":
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError("Optional PyTorch support requires torch in this .venv; the NumPy pipeline remains usable.") from exc
        return TorchSequenceDataset(self)


class TorchSequenceDataset:
    """Pickleable map-style PyTorch Dataset protocol; import torch only on demand."""

    def __init__(self, source: IndexedSequenceDataset) -> None:
        self.source = source

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        sample = self.source[index]
        return {"inputs": torch.from_numpy(sample.inputs.copy()), "target": torch.tensor(sample.target, dtype=torch.float32),
                "original_target": sample.original_target, "endpoint_timestamp_ns": int(sample.endpoint_timestamp.astype("int64")),
                "target_timestamp_ns": int(sample.target_timestamp.astype("int64")), "station": sample.station or "", "sample_index": index, "sample_id": sample.sample_id}
