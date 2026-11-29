"""Shared global timestamp boundaries, computed before any target filtering."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._preprocessing_common import station_frames, temporal_keys, validate_frame
from .config import TimeSeriesConfig, get_dataset_config
from .data_inspection import _json_safe
from .preprocessing import PreprocessingResult

PARTITIONS = ("train", "validation", "test")


@dataclass
class ChronologicalSplit:
    train: pd.DataFrame | PreprocessingResult
    validation: pd.DataFrame | PreprocessingResult
    test: pd.DataFrame | PreprocessingResult
    metadata: dict[str, Any]

    @property
    def frames(self) -> dict[str, pd.DataFrame]:
        return {name: value.data if isinstance(value := getattr(self, name), PreprocessingResult) else value for name in PARTITIONS}


def split_chronologically(
    observations: pd.DataFrame | PreprocessingResult, dataset_id: str,
    config: TimeSeriesConfig | None = None,
) -> ChronologicalSplit:
    """Split sorted unique timestamp positions into half-open global intervals.

    Ratio boundaries use floor(0.70*N) and floor(0.85*N) of the unique source
    timestamp axis, not station row counts or target-filtered rows. Explicit
    validation/test start dates override these inferred boundaries.
    """
    options = TimeSeriesConfig() if config is None else config
    dataset = get_dataset_config(dataset_id)
    frame = observations.data if isinstance(observations, PreprocessingResult) else observations
    validate_frame(frame, dataset, ordered=True)
    times = pd.DatetimeIndex(frame[dataset.timestamp_column].unique()).sort_values()
    if len(times) < 3:
        raise ValueError("At least three unique timestamps are required for nonempty chronological partitions.")
    if options.validation_start is None:
        first = int(np.floor(len(times) * options.train_ratio))
        second = int(np.floor(len(times) * (options.train_ratio + options.val_ratio)))
        if not 0 < first < second < len(times):
            raise ValueError("Ratios leave an empty chronological partition; supply more timestamps or different ratios.")
        validation_start, test_start = times[first], times[second]
    else:
        try:
            validation_start, test_start = pd.Timestamp(options.validation_start), pd.Timestamp(options.test_start)
            if pd.isna(validation_start) or pd.isna(test_start) or not times[0] < validation_start < test_start <= times[-1]:
                raise ValueError("Explicit dates must define three ordered, nonempty intervals within the source range.")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid explicit timestamp boundaries: {exc}") from exc
    upper = times[-1] + pd.Timedelta(options.sampling_frequency)
    boundaries = (times[0], validation_start, test_start, upper)
    slices = {}
    summaries = {}
    for name, lower, end in zip(PARTITIONS, boundaries[:-1], boundaries[1:]):
        selected = frame.loc[frame[dataset.timestamp_column].ge(lower) & frame[dataset.timestamp_column].lt(end)]
        selected = selected.sort_values(temporal_keys(dataset), kind="stable").copy()
        if selected.empty:
            raise ValueError(f"Chronological {name} partition has no observations.")
        available = np.isfinite(selected[dataset.target_column].to_numpy(dtype=float, na_value=np.nan))
        station_summary = {}
        for station, group in station_frames(selected, dataset):
            count = int(np.isfinite(group[dataset.target_column].to_numpy(dtype=float, na_value=np.nan)).sum())
            station_summary[station] = {"observations": len(group), "available_targets": count, "missing_targets": len(group) - count}
        if isinstance(observations, PreprocessingResult):
            indices = selected.index
            slices[name] = PreprocessingResult(
                selected, observations.missing_mask.loc[indices].copy(), observations.repaired_mask.loc[indices].copy(),
                observations.target_available.loc[indices].copy(), observations.anomaly_mask.loc[indices].copy(),
                {"partition": name, "rows": len(selected), "scope": "Subset masks retained; parent aggregate statistics not reused."},
            )
        else:
            slices[name] = selected
        summaries[name] = {
            "interval_start_inclusive": lower, "interval_end_exclusive": end,
            "observed_start": selected[dataset.timestamp_column].min(), "observed_end": selected[dataset.timestamp_column].max(),
            "observations": len(selected), "available_targets": int(available.sum()), "missing_targets": int((~available).sum()),
            "stations": int(selected[dataset.station_column].nunique()) if dataset.station_column else None,
            "per_station": station_summary, "actual_row_ratio": len(selected) / len(frame),
            "unique_timestamps": selected[dataset.timestamp_column].nunique(),
            "actual_timestamp_ratio": selected[dataset.timestamp_column].nunique() / len(times),
        }
    metadata = _json_safe({
        "dataset_id": dataset.dataset_id,
        "configured_ratios": dict(zip(PARTITIONS, (options.train_ratio, options.val_ratio, options.test_ratio))),
        "method": "explicit_dates" if options.validation_start is not None else "unique_timestamp_cumulative_floor",
        "validation_start": validation_start, "test_start": test_start,
        "global_start": times[0], "global_end_exclusive": upper,
        "partitions": summaries,
        "policy": "Shared half-open global timestamp intervals across all stations; no shuffling or target filtering before splitting.",
    })
    return ChronologicalSplit(slices["train"], slices["validation"], slices["test"], metadata)
