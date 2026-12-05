"""Training-only fitting, conservative partition resets, and lazy benchmark data."""

from copy import copy
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import FeatureEngineeringConfig, TimeSeriesConfig, get_dataset_config, get_benchmark_config
from .data_inspection import _json_safe
from .data_loader import load_dataset
from .data_split import PARTITIONS, split_chronologically
from .feature_engineering import FeatureEngineer, FeatureEngineeringResult
from .preprocessing import DatasetPreprocessor, PreprocessingResult, clean_dataset
from .scaling import DatasetScaler
from .time_series import IndexedSequenceDataset


@dataclass
class PreparedPartition:
    name: str
    preprocessing: PreprocessingResult
    engineered: FeatureEngineeringResult
    sequences: IndexedSequenceDataset

    def __len__(self) -> int:
        return len(self.sequences)


@dataclass
class PreparedDataset:
    dataset_id: str
    train: PreparedPartition
    validation: PreparedPartition
    test: PreparedPartition
    feature_names: tuple[str, ...]
    target_column: str
    target_unit: str
    preprocessor: DatasetPreprocessor
    feature_engineer: FeatureEngineer
    scaler: DatasetScaler
    config: TimeSeriesConfig
    metadata: dict[str, Any]

    @property
    def partitions(self) -> dict[str, PreparedPartition]:
        return {name: getattr(self, name) for name in PARTITIONS}

    def save_artifacts(self, directory: Path | str) -> None:
        """Save trusted fitted objects and schemas, excluding observation/window arrays."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        self.scaler.save(destination / "scaler.joblib")
        preprocessor = copy(self.preprocessor)
        preprocessor.reset_history()
        preprocessor._last_result = None
        joblib.dump({"preprocessor": preprocessor, "feature_engineer": self.feature_engineer,
                     "config": self.config, "feature_names": self.feature_names,
                     "dataset_id": self.dataset_id}, destination / "preparation.joblib")
        (destination / "feature_schema.json").write_text(json.dumps({"dataset_id": self.dataset_id,
            "feature_names": self.feature_names, "target_column": self.target_column,
            "target_unit": self.target_unit, "window_size": self.config.window_size,
            "prediction_horizon": self.config.prediction_horizon}, indent=2) + "\n", encoding="utf-8")
        (destination / "metadata.json").write_text(json.dumps(self.metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_preparation_artifacts(directory: Path | str) -> dict[str, Any]:
    """Load trusted local fitted artifacts; no dataset or sequences are loaded."""
    root = Path(directory)
    fitted = joblib.load(root / "preparation.joblib")
    scaler = DatasetScaler.load(root / "scaler.joblib")
    schema = json.loads((root / "feature_schema.json").read_text(encoding="utf-8"))
    if tuple(schema["feature_names"]) != tuple(scaler.feature_names_) or tuple(fitted["feature_names"]) != tuple(scaler.feature_names_):
        raise ValueError("Saved preparation feature schemas disagree.")
    if fitted["dataset_id"] != scaler.config.dataset_id or schema["dataset_id"] != fitted["dataset_id"]:
        raise ValueError("Saved preparation dataset identities disagree.")
    if schema["window_size"] != fitted["config"].window_size or schema["prediction_horizon"] != fitted["config"].prediction_horizon:
        raise ValueError("Saved preparation window/horizon configurations disagree.")
    current = get_dataset_config(fitted["dataset_id"])
    fitted["preprocessor"].config = current
    fitted["feature_engineer"].dataset = current
    fitted["scaler"] = scaler
    fitted["metadata"] = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    return fitted


def prepare_dataset(
    dataset_id: str, *, config: TimeSeriesConfig | None = None,
    feature_config: FeatureEngineeringConfig | None = None,
    dataframe: pd.DataFrame | None = None, artifact_dir: Path | str | None = None,
    **configuration_overrides: Any,
) -> PreparedDataset:
    """Prepare identical same-hour benchmark samples, fitting training only.

    Feature-scaler fit eligibility means every required engineered input is
    finite. A context row need not have a label. Optional target scaling fits
    independently to every finite training label, never to filled labels.
    ``dataframe`` permits controlled fixtures without changing source files.
    """
    options = get_benchmark_config(dataset_id) if config is None else config
    if configuration_overrides:
        options = replace(options, **configuration_overrides)
    dataset = get_dataset_config(dataset_id)
    raw = load_dataset(dataset_id) if dataframe is None else dataframe
    clean, cleaning_report = clean_dataset(raw, dataset_id)
    splits = split_chronologically(clean, dataset_id, options)
    processor = DatasetPreprocessor(dataset_id, forward_fill_limit=options.forward_fill_limit,
                                    median_fallback=options.training_median_fallback).fit(splits.train)
    processed = {}
    for name, frame in splits.frames.items():
        processor.reset_history()
        processed[name] = processor.transform(frame, carry_history=False)
    engineer = FeatureEngineer(dataset_id, feature_config)
    if engineer.config.station_encoding:
        engineer.fit(processed["train"])
    engineered = {name: engineer.transform(value) for name, value in processed.items()}
    names = engineered["train"].feature_names
    if any(result.feature_names != names for result in engineered.values()):
        raise ValueError("All chronological partitions must share one fixed numerical feature schema.")
    training = engineered["train"].data
    training_values = training[list(names)].to_numpy(dtype=float, na_value=np.nan)
    no_values = [col for col, count in zip(names, np.isfinite(training_values).sum(axis=0)) if count == 0]
    if no_values:
        raise ValueError(f"Required training features have no usable values: {no_values}")
    eligible = np.isfinite(training_values).all(axis=1)
    if not eligible.any():
        raise ValueError("No training observations have all required engineered inputs finite.")
    scaler = DatasetScaler(dataset_id, method=options.feature_scaling_method, feature_names=names)
    scaler.fit_features(training.loc[eligible])
    if options.scale_target:
        scaler.fit_target(training)
    partitions = {}
    for name in PARTITIONS:
        result = engineered[name]
        scaled = scaler.transform(result.data)
        sequences = IndexedSequenceDataset(
            scaled, names, dataset.target_column, dataset_id=dataset_id, partition_name=name,
            window_size=options.window_size, stride=options.stride, prediction_horizon=options.prediction_horizon,
            sampling_frequency=options.sampling_frequency, original_targets=result.data[dataset.target_column],
        )
        partitions[name] = PreparedPartition(name, processed[name], result, sequences)
    metadata = _json_safe({
        "dataset_id": dataset_id, "target_column": dataset.target_column, "target_unit": dataset.target_unit,
        "source_kind": ("bolzano_hourly_derived" if dataset_id in {'co2','co2_esp32'} else "raw_csv") if dataframe is None else "provided_dataframe",
        "preprocessing_configuration": {"forward_fill_limit": processor.forward_fill_limit,
            "median_fallback": processor.median_fallback, "outlier_method": processor.outlier_method,
            "threshold": processor.threshold, "window_hours": processor.window_hours,
            "min_history": processor.min_history, "outlier_policy": "flag_only"},
        "feature_names": names, "feature_count": len(names), "time_series_configuration": asdict(options),
        "feature_configuration": asdict(engineer.config), "cleaning": cleaning_report,
        "split": splits.metadata, "feature_scaler_fit_rows": int(eligible.sum()),
        "target_scaler_fit_rows": int(training[dataset.target_column].notna().sum()) if options.scale_target else 0,
        "scaler_fit_scope": "Complete-input training observations, including useful context rows with missing labels; independent target fit uses finite training labels only.",
        "preprocessing_fit_scope": "Training partition only; anomalies remain flag-only and training median fallback is disabled by default.",
        "partition_context_policy": "Reset preprocessing, feature and sequence context at each partition boundary. No cross-partition observations used.",
        "sequence_configuration": "Start candidates 0,stride,2*stride per station, fixed-length windows. Accepted sequences sorted by input endpoint time then station.",
        "rejection_priority": list(partitions["train"].sequences.rejection_counts),
        "rejection_semantics": "Exclusive reasons sum to rejected candidates. Overlapping diagnostics can exceed that total; missing/gap checks are defined only where the needed indices exist.",
        "partitions": {
            name: {"observations": len(value.engineered.data), "sequences": len(value.sequences),
                   "candidates": value.sequences.candidate_count, "exclusive_rejections": value.sequences.rejection_counts,
                   "overlapping_diagnostics": value.sequences.overlapping_diagnostic_counts,
                   "per_station": value.sequences.per_station, "shape": value.sequences.shape,
                   "memory": value.sequences.memory_estimate()}
            for name, value in partitions.items()
        },
        "randomness": "Seed recorded for future model work; no randomized splitting, filtering, or sampling occurs here.",
    })
    prepared = PreparedDataset(dataset_id, partitions["train"], partitions["validation"], partitions["test"],
                               names, dataset.target_column, dataset.target_unit, processor, engineer, scaler, options, metadata)
    if artifact_dir is not None:
        prepared.save_artifacts(artifact_dir)
    return prepared
