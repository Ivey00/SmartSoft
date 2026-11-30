"""Physical-unit regression metrics with explicit coverage and undefined cases."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd


def _vector(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1:
        raise ValueError(f"{name} must be a vector or a single-column array.")
    return array


def evaluate_regression(
    y_true: Any, y_pred: Any, *, target_unit: str, dataset_id: str | None = None,
    sample_ids: Any = None, prediction_sample_ids: Any = None,
    reference_range: tuple[float, float] | None = None,
    predictions_scaled: bool = False, target_scaler: Any = None,
    invalid_policy: str = "report",
) -> dict[str, Any]:
    """Residual and positive bias mean actual minus predicted (underprediction).

    Non-finite pairs are never silently discarded: report mode explicitly
    returns PARTIAL/UNAVAILABLE, coverage, exclusions, and valid-pair metrics.
    Strict ``invalid_policy='raise'`` forbids any failed pair. NRMSE divides by
    a recorded reference range, defaulting to all finite actuals, including
    those whose predictions failed. All inputs are original physical targets;
    only predictions are optionally inverse-transformed here.
    """
    if invalid_policy not in {"report", "raise"}:
        raise ValueError("invalid_policy must be report or raise.")
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series) and not y_true.index.equals(y_pred.index):
        raise ValueError("Actual and prediction indices are not aligned.")
    actual, predicted = _vector(y_true, "actual"), _vector(y_pred, "predicted")
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted dimensions must match.")
    if predictions_scaled:
        if target_scaler is None or target_scaler.config.target_unit != target_unit:
            raise ValueError("A fitted target scaler with the matching physical unit is required.")
        predicted = target_scaler.inverse_transform_target(predicted)
    identity = None
    if sample_ids is not None:
        identifiers = np.asarray(sample_ids, dtype=str)
        if identifiers.ndim != 1 or len(identifiers) != len(actual) or len(set(identifiers)) != len(identifiers):
            raise ValueError("Sample IDs must be unique, one-dimensional, and aligned in length.")
        if prediction_sample_ids is not None and not np.array_equal(identifiers, np.asarray(prediction_sample_ids, dtype=str)):
            raise ValueError("Prediction sample identifiers/order disagree with actual samples.")
        identity = hashlib.sha256(json.dumps(identifiers.tolist(), separators=(",", ":")).encode()).hexdigest()
    elif prediction_sample_ids is not None:
        raise ValueError("Actual sample IDs are required when prediction IDs are supplied.")
    finite_actual, finite_prediction = np.isfinite(actual), np.isfinite(predicted)
    valid = finite_actual & finite_prediction
    if invalid_policy == "raise" and not valid.all():
        raise ValueError("Non-finite actuals or failed predictions; inspect explicit coverage using report mode.")
    if reference_range is None:
        available = actual[finite_actual]
        denominator = float(np.ptp(available)) if len(available) else None
        normalization = "all_finite_actual_target_range"
    else:
        if len(reference_range) != 2 or not np.isfinite(reference_range).all() or reference_range[1] < reference_range[0]:
            raise ValueError("reference_range must be finite (minimum, maximum) in physical target units.")
        denominator = float(reference_range[1] - reference_range[0])
        normalization = "explicit_reference_target_range"
    names = ("mae", "mse", "rmse", "nrmse", "r2", "pearson_r", "mean_bias_error", "median_absolute_error", "maximum_absolute_error")
    values = {name: None for name in names}
    undefined = {}
    n = int(valid.sum())
    if n:
        a, p = actual[valid], predicted[valid]
        residual = a - p
        squared = residual**2
        rmse = float(np.sqrt(np.mean(squared)))
        values.update(mae=float(np.mean(np.abs(residual))), mse=float(np.mean(squared)), rmse=rmse,
                      mean_bias_error=float(np.mean(residual)), median_absolute_error=float(np.median(np.abs(residual))),
                      maximum_absolute_error=float(np.max(np.abs(residual))))
        if denominator is not None and denominator > 0:
            values["nrmse"] = rmse / denominator
        else:
            undefined["nrmse"] = "Reference target range is zero or unavailable."
        total = float(np.sum((a - a.mean())**2))
        if n >= 2 and total > 0:
            values["r2"] = 1 - float(squared.sum()) / total
        else:
            undefined["r2"] = "At least two observations and nonconstant actual targets are required."
        if n >= 2 and np.std(a) > 0 and np.std(p) > 0:
            values["pearson_r"] = float(np.corrcoef(a, p)[0, 1])
        else:
            undefined["pearson_r"] = "At least two samples and nonconstant actual and prediction vectors are required."
    else:
        undefined = {name: "No finite aligned actual/prediction pairs." for name in names}
    # Overflow must not leak non-standard NaN/Infinity JSON or misleading scores.
    for name, value in values.items():
        if value is not None and not np.isfinite(value):
            values[name] = None
            undefined[name] = "Numerical overflow; metric is undefined."
    return {
        "dataset_id": dataset_id, "target_unit": target_unit,
        "status": "COMPLETE" if len(actual) and valid.all() else "PARTIAL" if n else "UNAVAILABLE",
        "total_samples": len(actual), "valid_pairs": n, "excluded_samples": int((~valid).sum()),
        "prediction_coverage": float(finite_prediction.sum() / len(actual)) if len(actual) else None,
        "valid_pair_coverage": float(n / len(actual)) if len(actual) else None,
        "invalid_prediction_indices": np.flatnonzero(~finite_prediction).tolist(),
        "invalid_actual_indices": np.flatnonzero(~finite_actual).tolist(),
        "metrics": values, "undefined": undefined,
        "residual_definition": "actual - predicted; positive mean bias means underprediction",
        "normalization": {"method": normalization, "denominator": denominator, "unit": target_unit, "nrmse_is_percentage": False},
        "sample_alignment_sha256": identity,
        "actual_values_sha256": hashlib.sha256(np.ascontiguousarray(actual, dtype=np.float64).tobytes()).hexdigest(),
    }


def evaluate_by_station(y_true: Any, y_pred: Any, stations: Any, **kwargs: Any) -> dict[str, Any]:
    actual, predicted = _vector(y_true, "actual"), _vector(y_pred, "predicted")
    station = np.asarray(stations, dtype=str)
    if station.ndim != 1 or len(station) != len(actual) or actual.shape != predicted.shape:
        raise ValueError("Station and prediction sample lengths disagree.")
    if isinstance(stations,pd.Series) and isinstance(y_true,pd.Series) and not stations.index.equals(y_true.index):
        raise ValueError("Station and actual indices are not aligned.")
    global_result = evaluate_regression(y_true, y_pred, **kwargs)
    per_station = {}
    for name in sorted(set(station)):
        mask = station == name
        local = dict(kwargs)
        finite_actual=actual[np.isfinite(actual)]
        if local.get('reference_range') is None and len(finite_actual):
            local['reference_range']=(float(finite_actual.min()),float(finite_actual.max()))
        for key in ("sample_ids", "prediction_sample_ids"):
            if local.get(key) is not None:
                local[key] = np.asarray(local[key])[mask]
        per_station[name] = evaluate_regression(actual[mask], predicted[mask], **local)
    macro, weighted = {}, {}
    for metric in global_result["metrics"]:
        usable = [(value["metrics"][metric], value["valid_pairs"]) for value in per_station.values() if value["metrics"][metric] is not None]
        macro[metric] = float(np.mean([x for x, _ in usable])) if usable else None
        weighted[metric] = float(np.average([x for x, _ in usable], weights=[n for _, n in usable])) if usable else None
    return {"global": global_result, "per_station": per_station, "macro_average_station_metrics": macro,
            "sample_weighted_average_station_metrics": weighted,
            "interpretation": "Global metrics pool all finite pairs. Macro/weighted station summaries are averages of station metrics, not recomputed pooled scores; undefined stations are excluded explicitly by null values."}


def compare_models(evaluations: dict[str, dict[str, Any]], metric: str = "rmse") -> list[dict[str, Any]]:
    references = {(value["dataset_id"], value["target_unit"], value["sample_alignment_sha256"], value["actual_values_sha256"]) for value in evaluations.values()}
    if len(references) != 1 or not evaluations or next(iter(references))[2] is None or next(iter(references))[0] is None:
        raise ValueError("Compare only one dataset/unit with identical explicit sample IDs and actual values.")
    if any(value["status"] != "COMPLETE" for value in evaluations.values()):
        raise ValueError("Rankings require complete identical evaluation coverage.")
    if metric=='nrmse' and len({json.dumps(value['normalization'],sort_keys=True) for value in evaluations.values()})!=1:
        raise ValueError('Normalized metric rankings require identical reference denominators/methods.')
    if any(metric not in value["metrics"] for value in evaluations.values()):
        raise ValueError("Unknown metric.")
    if any(value["metrics"][metric] is None for value in evaluations.values()):
        raise ValueError("Cannot rank undefined metrics.")
    reverse = metric in {"r2", "pearson_r"}
    rows = sorted(({"model_id": model, "dataset_id": value["dataset_id"], "metric": metric, "value": value["metrics"][metric]} for model, value in evaluations.items()), key=lambda row: abs(row['value']) if metric=='mean_bias_error' else row["value"], reverse=reverse)
    return [{**row, "rank": index + 1} for index, row in enumerate(rows)]


def evaluate_acceptance(evaluation: dict[str, Any], criteria: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    if not criteria:
        return {"status": "NOT_CONFIGURED", "criteria": {}}
    statuses = {}
    operations = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, ">": lambda a, b: a > b}
    for metric, criterion in criteria.items():
        operation, threshold = criterion["operator"], criterion["threshold"]
        if operation not in operations or not np.isfinite(threshold):
            raise ValueError("Acceptance criteria need a finite threshold and supported comparison operator.")
        value = evaluation["metrics"].get(metric)
        statuses[metric] = "UNDEFINED" if value is None or evaluation["status"] != "COMPLETE" else "PASS" if operations[operation](value, threshold) else "FAIL"
    overall = "FAIL" if "FAIL" in statuses.values() else "INDETERMINATE" if "UNDEFINED" in statuses.values() else "PASS"
    return {"status": overall, "criteria": statuses, "configured_thresholds": criteria}


def hardware_info() -> dict[str, Any]:
    return {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count()}


def _synchronize(device: str) -> None:
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA timing requested but CUDA is unavailable.")
        torch.cuda.synchronize(device)


def measure_execution(function: Callable[[], Any], *, n_samples: int = 1, batch_size: int | None = None,
                      warmup: int = 0, repeats: int = 1, device: str = "cpu", operation: str = "inference") -> dict[str, Any]:
    if any(not isinstance(value,int) or isinstance(value,bool) for value in (n_samples,repeats,warmup)) or n_samples < 1 or repeats < 1 or warmup < 0 or (batch_size is not None and (not isinstance(batch_size,int) or isinstance(batch_size,bool) or batch_size < 1)):
        raise ValueError("Timing sample/repeat/batch counts must be positive; warmup nonnegative.")
    device=str(device)
    if device!='cpu' and not device.startswith('cuda'): raise ValueError('Timing supports CPU or CUDA devices.')
    _synchronize(device)
    for _ in range(warmup):
        function()
    durations = []
    for _ in range(repeats):
        _synchronize(device)
        start = time.perf_counter()
        function()
        _synchronize(device)
        durations.append(time.perf_counter() - start)
    total = sum(durations)
    return {"operation": operation, "total_duration_seconds": total,
            "average_call_latency_seconds": total / repeats, "average_sample_latency_seconds": total / (n_samples * repeats),
            "samples_per_second": n_samples * repeats / total if total > 0 else None,
            "batch_call_durations_seconds": durations, "samples_per_call": n_samples,
            "batch_size": batch_size, "warmup_calls_excluded": warmup, "repeats": repeats,
            "device": device, "hardware": hardware_info(), "methodology": "perf_counter wall time; CUDA synchronized before and after each measured call; no timing of warm-up calls."}


def count_trainable_parameters(model: Any) -> int | None:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)) if hasattr(model, "parameters") else None


def serialized_model_size(path: Path | str) -> int:
    return Path(path).stat().st_size
