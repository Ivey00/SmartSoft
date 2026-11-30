"""Generate factual JSON and Markdown reports without altering source values.

Run from the backend directory with ``python -m utils.data_inspection``.
"""

import json
from numbers import Integral, Real
from pathlib import Path
import platform
from typing import Any

import pandas as pd

from .config import DATASETS_DIR, PROJECT_ROOT, get_dataset_config
from .data_loader import load_dataset


def _json_safe(value: Any) -> Any:
    """Convert pandas/numpy scalars to strict JSON, mapping non-finite values to null."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        result = float(value)
        return result if float("-inf") < result < float("inf") else None
    return str(value)


def inspect_dataset(dataset_id: str, data: pd.DataFrame | None = None) -> dict[str, Any]:
    """Describe one task, checking temporal continuity independently per station.

    NaN and -200 are reported separately. Effective target missingness counts
    both for AirQuality. Descriptive statistics use raw values, including -200.
    """
    config = get_dataset_config(dataset_id)
    frame = load_dataset(dataset_id) if data is None else data
    timestamp = config.timestamp_column
    required = {timestamp, *config.feature_columns, config.target_column}
    if config.station_column:
        required.add(config.station_column)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Cannot inspect {dataset_id}: missing columns {sorted(missing)}")
    count = len(frame)
    nan_counts = frame.isna().sum()
    numeric = frame.select_dtypes(include="number")
    invalid_counts = numeric.eq(-200).sum()
    target = frame[config.target_column]
    target_invalid = target.eq(-200) if -200 in config.missing_value_markers else pd.Series(False, index=frame.index)
    target_missing = target.isna() | target_invalid
    station_column = config.station_column
    groups = frame.groupby(station_column, sort=True, dropna=False) if station_column else [("single_series", frame)]
    series_reports = {}
    expected = pd.Timedelta(config.sampling_frequency)
    total_gaps = 0
    total_missing_hours = 0
    for station, group in groups:
        times = group[timestamp].dropna().drop_duplicates().sort_values().reset_index(drop=True)
        differences = times.diff()
        gaps = []
        for index in differences[differences > expected].index:
            delta = differences.loc[index]
            missing_hours = max(int(delta / expected) - 1, 0)
            gaps.append({
                "previous_timestamp": times.loc[index - 1],
                "next_timestamp": times.loc[index],
                "interval_hours": delta / pd.Timedelta(hours=1),
                "missing_hourly_observations": missing_hours,
            })
            total_missing_hours += missing_hours
        total_gaps += len(gaps)
        series_reports[str(station)] = {
            "observations": len(group),
            "timestamp_start": times.min(),
            "timestamp_end": times.max(),
            "duplicate_timestamps": int(group.duplicated(subset=[timestamp]).sum()),
            "observed_interval_counts": {str(interval): n for interval, n in differences.dropna().value_counts().sort_index().items()},
            "non_hourly_interval_count": int(differences.dropna().ne(expected).sum()),
            "gaps": gaps,
        }
    duplicate_columns = [timestamp] if not station_column else [station_column, timestamp]
    summary = {
        "dataset_id": config.dataset_id,
        "display_name": config.display_name,
        "source": config.source_name,
        "source_path": config.source_path.relative_to(PROJECT_ROOT).as_posix(),
        "loading_status": "success",
        "inspection_environment": {"python": platform.python_version(), "pandas": pd.__version__},
        "shape": list(frame.shape),
        "number_of_observations": count,
        "feature_count": len(config.feature_columns),
        "feature_columns": list(config.feature_columns),
        "column_names": list(frame.columns),
        "data_types": frame.dtypes.astype(str).to_dict(),
        "target": config.target_column,
        "target_unit": config.target_unit,
        "missing_value_markers": config.missing_value_markers,
        "missing_values": {
            col: {"count": int(nan_counts[col]), "percentage": float(nan_counts[col] / count * 100) if count else None}
            for col in frame
        },
        "invalid_minus_200_counts": {col: int(invalid_counts.get(col, 0)) for col in frame},
        "missing_target_count": int(target_missing.sum()),
        "missing_target_percentage": float(target_missing.mean() * 100) if count else None,
        "missing_target_definition": "NaN plus -200 sentinel" if -200 in config.missing_value_markers else "NaN",
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_timestamps_within_station": int(frame.duplicated(subset=duplicate_columns).sum()),
        "timestamp_range": {"start": frame[timestamp].min(), "end": frame[timestamp].max()},
        "sampling_frequency": config.sampling_frequency,
        "temporal_gap_count": total_gaps,
        "missing_hourly_observations": total_missing_hours,
        "number_of_stations": int(frame[station_column].nunique()) if station_column else None,
        "observations_per_station": frame.groupby(station_column).size().to_dict() if station_column else {},
        "time_series": series_reports,
        "numerical_descriptive_statistics": numeric.describe().to_dict(),
        "target_descriptive_statistics": target.describe().to_dict(),
        "descriptive_statistics_policy": "Raw observations; NaN excluded by pandas, -200 retained. No preprocessing applied.",
        "unique_categorical_values": {
            col: sorted(str(value) for value in frame[col].dropna().unique()) for col in config.categorical_columns
        },
    }
    return _json_safe(summary)


def _markdown(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# SmartSoft dataset inspection", "",
        "Generated from the actual raw CSV files by `utils.data_inspection`.", "",
        "Missing target percentages include NaN and the AirQuality -200 sentinel. "
        "Other missing-value counts below refer to NaN; -200 is reported separately. "
        "Numerical statistics retain -200. No imputation, filtering, resampling, or splitting was performed.", "",
        "AirQuality dates are explicitly parsed as day/month/year. Timestamps are timezone-naive: "
        "the CSVs supply no timezone metadata. AirQuality has one time series and no station identifier. "
        "PRSA continuity is checked separately for each station; stations are never joined end to end.", "",
        "| Dataset | Source | Rows | Features | Target (unit) | Missing target | Stations | Date range | Status |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |",
    ]
    for report in reports:
        date_range = report["timestamp_range"]
        lines.append(
            f"| {report['dataset_id']} | {report['source']} | {report['number_of_observations']:,} "
            f"| {report['feature_count']} | {report['target']} ({report['target_unit']}) "
            f"| {report['missing_target_percentage']:.4f}% | {report['number_of_stations'] or 'N/A'} "
            f"| {date_range['start']} to {date_range['end']} | {report['loading_status']} |"
        )
    for report in reports:
        lines.extend([
            "", f"## {report['display_name']}", "",
            f"Shape: {report['shape']}. Expected frequency: {report['sampling_frequency']}. "
            f"Duplicate rows: {report['duplicate_rows']}. Duplicate timestamps within a station/series: "
            f"{report['duplicate_timestamps_within_station']}. Gaps: {report['temporal_gap_count']}; "
            f"missing hourly observations: {report['missing_hourly_observations']}.", "",
            f"Detailed machine-readable report: [{report['dataset_id']}_inspection.json]({report['dataset_id']}_inspection.json).", "",
            "| Column | Type | NaN count | NaN % | -200 count |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        for col in report["column_names"]:
            missing = report["missing_values"][col]
            lines.append(f"| {col} | {report['data_types'][col]} | {missing['count']} | {missing['percentage']:.4f} | {report['invalid_minus_200_counts'][col]} |")
        lines.extend(["", "### Numerical statistics (raw values)", "",
                      "| Column | Count | Mean | Std | Min | 25% | Median | 75% | Max |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for col, stats in report["numerical_descriptive_statistics"].items():
            values = [f"{stats[key]:.5g}" if stats[key] is not None else "N/A" for key in ("count", "mean", "std", "min", "25%", "50%", "75%", "max")]
            lines.append(f"| {col} | " + " | ".join(values) + " |")
        lines.extend(["", "### Time series", "",
                      "| Station/series | Rows | Start | End | Duplicate timestamps | Gaps |",
                      "| --- | ---: | --- | --- | ---: | ---: |"])
        for station, series in report["time_series"].items():
            lines.append(f"| {station} | {series['observations']} | {series['timestamp_start']} | {series['timestamp_end']} | {series['duplicate_timestamps']} | {len(series['gaps'])} |")
        for col, values in report["unique_categorical_values"].items():
            lines.extend(["", f"Unique {col} values: {', '.join(values)}."])
    environment = reports[0]["inspection_environment"]
    lines.extend([
        "", "## Reproduce from the SmartSoft root", "",
        f"Generated using Python {environment['python']} and pandas {environment['pandas']}. "
        "The local validation environment contains pandas and pytest and their dependencies; "
        "this step does not certify installation of the full Step 01 requirements.", "",
        "```powershell",
        "$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')",
        ".\\.venv\\Scripts\\python.exe -m utils.data_inspection",
        ".\\.venv\\Scripts\\python.exe -m pytest -m 'not smoke' -q",
        ".\\.venv\\Scripts\\python.exe -m pytest -m smoke -q",
        "```", "",
        "Pytest is configured to keep temporary fixture files under `.cache/pytest` within SmartSoft. "
        "Source frames are cached in memory and returned as independent copies. "
        "Cache keys include file paths, modification times, and sizes.",
    ])
    return "\n".join(lines) + "\n"


def generate_reports(output_dir: Path | None = None) -> list[dict[str, Any]]:
    """Inspect all tasks, reusing source caches, and write strict JSON and Markdown."""
    destination = DATASETS_DIR / "reports" if output_dir is None else Path(output_dir)
    reports = [inspect_dataset(dataset_id) for dataset_id in ("co", "nox", "so2", "o3")]
    destination.mkdir(parents=True, exist_ok=True)
    for report in reports:
        (destination / f"{report['dataset_id']}_inspection.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
    (destination / "dataset_inspection.md").write_text(_markdown(reports), encoding="utf-8")
    return reports


def main() -> None:
    """Generate the four reports and print a compact verification summary."""
    for report in generate_reports():
        print(
            f"{report['dataset_id']}: rows={report['number_of_observations']}, "
            f"features={report['feature_count']}, missing_target={report['missing_target_percentage']:.4f}%, "
            f"stations={report['number_of_stations']}, status={report['loading_status']}"
        )
    print(f"Reports: {DATASETS_DIR / 'reports'}")


if __name__ == "__main__":
    main()
