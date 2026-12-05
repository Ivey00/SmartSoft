"""Versioned artifact contracts shared by all four model implementations."""

from pathlib import Path, PurePosixPath
from typing import Any
import json
import re
import numpy as np
import pandas as pd
from ._chart_data import validate_prediction_frame, validate_history_frame

SCHEMA_VERSION = "1.0"
RUN_STATUSES = {"CREATED", "RUNNING", "COMPLETED", "FAILED"}
MODEL_DIRECTORIES = {"lstm": "LSTM", "cnn": "CNN", "mlp": "MLP", "linear": "LINEAR-REGRESSION"}


def safe_component(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value) or value.endswith("."):
        raise ValueError("Unsafe experiment path component.")
    stem = value.split(".")[0].upper()
    if stem in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1,10)), *(f"LPT{i}" for i in range(1,10))}:
        raise ValueError("Reserved Windows path component.")
    return value


def safe_artifact_path(root: Path | str, relative: str) -> Path:
    path = PurePosixPath(str(relative).replace("\\", "/"))
    if not relative or path.is_absolute() or ":" in str(path) or any(part in {"..", "."} for part in path.parts):
        raise ValueError("Artifacts require portable relative paths without traversal.")
    for part in path.parts:
        safe_component(part)
    base = Path(root).resolve()
    resolved = base.joinpath(*path.parts).resolve()
    if resolved == base or not resolved.is_relative_to(base):
        raise ValueError("Artifact path escapes the run directory, including through a link.")
    return resolved


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version", "run_id", "model_id", "dataset_id", "created_at", "status", "random_seed",
        "python_version", "dependency_versions", "hardware", "git", "raw_dataset_hashes", "feature_names",
        "target_name", "target_unit", "sampling_frequency", "window_size", "prediction_horizon", "split_boundaries",
        "preprocessing_configuration", "feature_configuration", "scaling_configuration", "model_hyperparameters",
        "training_configuration", "artifact_paths", "synthetic_demo", "objective",
    }
    if not isinstance(manifest, dict) or required - set(manifest):
        raise ValueError(f"Manifest missing required fields: {sorted(required-set(manifest)) if isinstance(manifest,dict) else 'mapping required'}")
    if manifest["schema_version"] != SCHEMA_VERSION or manifest["status"] not in RUN_STATUSES:
        raise ValueError("Unsupported manifest schema version or run status.")
    if not isinstance(manifest['synthetic_demo'],bool) or not isinstance(manifest['random_seed'],int) or isinstance(manifest['random_seed'],bool) or manifest['random_seed']<0:
        raise ValueError('Manifest synthetic flag and random seed have invalid types.')
    for name in ("run_id", "model_id", "dataset_id"):
        safe_component(manifest[name])
    from .config import get_dataset_config
    if not manifest['synthetic_demo']: get_dataset_config(manifest['dataset_id'])
    if not manifest["synthetic_demo"] and manifest["model_id"] not in MODEL_DIRECTORIES:
        raise ValueError("Unknown real model/dataset identity.")
    created = pd.Timestamp(manifest["created_at"])
    if pd.isna(created) or created.tzinfo is None:
        raise ValueError("Manifest creation timestamp must include a timezone.")
    names = manifest["feature_names"]
    if not isinstance(names,list) or not all(isinstance(name,str) for name in names) or len(names)!=len(set(names)):
        raise ValueError("Feature names must be an ordered unique list.")
    if manifest["target_name"] in names or any(name in {"timestamp","station","target_available"} or name.startswith(manifest['target_name']+'_') for name in names):
        raise ValueError("Labels and metadata cannot enter the saved model feature schema.")
    if manifest["window_size"] is not None and (not isinstance(manifest["window_size"],int) or manifest["window_size"]<1):
        raise ValueError("Window size must be positive when specified.")
    if manifest["prediction_horizon"] is not None and (not isinstance(manifest['prediction_horizon'],int) or isinstance(manifest['prediction_horizon'],bool) or manifest["prediction_horizon"]<0):
        raise ValueError("Prediction horizon cannot be negative.")
    for relative in manifest["artifact_paths"].values():
        safe_artifact_path(Path.cwd(),relative)
    for relative,digest in manifest['raw_dataset_hashes'].items():
        safe_artifact_path(Path.cwd(),relative)
        if not isinstance(digest,str) or not re.fullmatch(r'[0-9a-fA-F]{64}',digest):
            raise ValueError('Raw dataset hashes must be SHA256 hexadecimal digests.')
    json.dumps(manifest,allow_nan=False)
    return manifest


def validate_predictions(data: pd.DataFrame, manifest: dict | None = None) -> pd.DataFrame:
    frame = validate_prediction_frame(data)
    if manifest is not None:
        for column,key in (("dataset_id","dataset_id"),("model_id","model_id"),("target_unit","target_unit")):
            if not frame[column].eq(manifest[key]).all():
                raise ValueError(f"Prediction {column} disagrees with the experiment manifest.")
        if manifest['dataset_id'] in {'so2','o3'} and (frame.station.isna().any() or not frame.station.map(lambda value:isinstance(value,str) and bool(value)).all()):
            raise ValueError('PRSA predictions require station identifiers.')
    return frame


def validate_history(data: pd.DataFrame) -> pd.DataFrame:
    return validate_history_frame(data)


def validate_inference_compatibility(manifest: dict, *, dataset_id: str, feature_names: list[str] | tuple[str,...],
                                    window_size: int, prediction_horizon: int = 0,
                                    preprocessing_configuration: dict | None = None,
                                    input_shape: tuple | None = None) -> None:
    validate_manifest(manifest)
    if manifest["dataset_id"]!=dataset_id or manifest["feature_names"]!=list(feature_names):
        raise ValueError("Inference dataset or ordered feature schema mismatch.")
    if manifest["window_size"]!=window_size or manifest["prediction_horizon"]!=prediction_horizon:
        raise ValueError("Inference window/horizon mismatch.")
    if preprocessing_configuration is not None and manifest["preprocessing_configuration"]!=preprocessing_configuration:
        raise ValueError("Inference preprocessing configuration mismatch.")
    if input_shape is not None:
        features=len(feature_names)
        model=manifest["model_id"]
        expected=(features,window_size) if model=='cnn' else (window_size*features,) if model in {'mlp','linear'} else (window_size,features)
        if tuple(input_shape[1:])!=expected:
            raise ValueError(f"Inference input dimensions disagree with expected batch shape (N,{expected}).")
