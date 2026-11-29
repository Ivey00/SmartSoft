"""Preliminary causal diagnostics; never fit or export globally processed data."""

import hashlib
import json
import os
from pathlib import Path
import platform
from typing import Any

import numpy as np
import pandas as pd

from ._preprocessing_common import mask_counts, numeric_features, station_frames
from .config import DATASETS_DIR, PROJECT_ROOT, get_dataset_config
from .data_inspection import _json_safe
from .data_loader import load_dataset
from .outlier_detection import DetectionResult, causal_rolling_hampel
from .preprocessing import clean_dataset, forward_fill_features


def _source_hashes() -> dict[str, str]:
    paths = [DATASETS_DIR / "AirQualityUCI.csv", *sorted(DATASETS_DIR.rglob("PRSA_Data_*.csv"))]
    result = {}
    for path in paths:
        with path.open("rb") as stream:
            result[path.relative_to(PROJECT_ROOT).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def _plot_diagnostics(
    raw: pd.DataFrame, clean: pd.DataFrame, filled: pd.DataFrame,
    detection: DetectionResult, dataset_id: str, report: dict[str, Any], destination: Path,
) -> None:
    # Keep matplotlib's generated font cache inside SmartSoft, including on Windows.
    os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / ".cache" / "matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = get_dataset_config(dataset_id)
    features = list(config.feature_columns)
    numeric = numeric_features(config)
    positions = np.arange(len(features))
    figure, axes = plt.subplots(2, 2, figsize=(17, 10), layout="constrained")
    before = [report["cleaning"]["missing_feature_counts"][col] for col in features]
    after = [report["causal_fill_diagnostic"]["unresolved_feature_counts"][col] for col in features]
    axes[0, 0].bar(positions - 0.2, before, 0.4, label="Before repair: NaN + markers + infinity")
    axes[0, 0].bar(positions + 0.2, after, 0.4, label="After bounded causal forward fill (3 hours)")
    axes[0, 0].set_xticks(positions, features, rotation=45, ha="right")
    axes[0, 0].set_title("Missing/invalid input cells per feature")
    axes[0, 0].set_ylabel("Cell count")
    axes[0, 0].legend(fontsize=8)
    measurements = [*features, config.target_column]
    invalid = report["cleaning"]["invalid_marker_counts"]
    infinite = report["cleaning"]["infinite_value_counts"]
    invalid_before = [invalid[col] + infinite.get(col, 0) for col in measurements]
    x = np.arange(len(measurements))
    axes[0, 1].bar(x - 0.2, invalid_before, 0.4, label="Raw explicit markers/infinity")
    axes[0, 1].bar(x + 0.2, np.zeros(len(x)), 0.4, label="After cleaning: converted to NaN")
    axes[0, 1].set_xticks(x, measurements, rotation=45, ha="right")
    axes[0, 1].set_title("Invalid-value distribution (including target)")
    axes[0, 1].set_ylabel("Invalid cell count")
    axes[0, 1].set_ylim(0, max(1, max(invalid_before, default=0) * 1.15))
    if not any(invalid_before):
        axes[0, 1].text(0.5, 0.5, "No explicit invalid markers or infinities", transform=axes[0, 1].transAxes, ha="center")
    axes[0, 1].legend(fontsize=8)
    station, station_data = next(station_frames(clean, config))
    start = station_data[config.timestamp_column].min()
    interval = station_data.loc[station_data[config.timestamp_column] < start + pd.Timedelta(days=7)]
    feature = numeric[0]
    station_raw = raw
    if config.station_column:
        station_raw = raw.loc[raw[config.station_column].eq(station)]
    station_raw = station_raw.loc[station_raw[config.timestamp_column].isin(interval[config.timestamp_column])]
    station_raw = station_raw.sort_values(config.timestamp_column)
    axes[1, 0].plot(station_raw[config.timestamp_column], station_raw[feature], label="Raw", color="0.6", alpha=0.8)
    axes[1, 0].plot(interval[config.timestamp_column], filled.loc[interval.index, feature], label="Cleaned + causal input fill", linewidth=1)
    axes[1, 0].set_title(f"{feature}: first 7 days, {station}")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(interval[config.timestamp_column], interval[feature], label="Cleaned; anomalies retained", linewidth=1)
    flags = detection.mask.loc[interval.index, feature]
    flagged = interval.loc[flags]
    axes[1, 1].scatter(flagged[config.timestamp_column], flagged[feature], color="crimson", s=22, label="Historical Hampel flag", zorder=3)
    axes[1, 1].set_title(f"Past-only 24-hour Hampel, k=3, min history=6; {station}")
    axes[1, 1].legend(fontsize=8)
    for axis in axes[1]:
        axis.tick_params(axis="x", rotation=25)
        axis.set_ylabel(f"{feature} (source units)")
    figure.suptitle(
        f"{config.display_name}: PRELIMINARY DATA QUALITY DIAGNOSTICS\n"
        "Fixed illustrative defaults; do not use these diagnostics for threshold/model selection",
        fontsize=14,
    )
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def generate_preprocessing_reports(output_dir: Path | None = None) -> list[dict[str, Any]]:
    """Generate reports/figures for all tasks using stateless and causal operations only."""
    output = DATASETS_DIR / "reports" / "preprocessing" if output_dir is None else Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    before_hashes = _source_hashes()
    reports = []
    for dataset_id in ("co", "nox", "so2", "o3"):
        config = get_dataset_config(dataset_id)
        raw = load_dataset(dataset_id)
        clean, cleaning = clean_dataset(raw, dataset_id)
        filled, repairs = forward_fill_features(clean, dataset_id, limit=3)
        detection = causal_rolling_hampel(clean, dataset_id, window_hours=24, k=3, min_history=6)
        unresolved = mask_counts(filled[list(config.feature_columns)].isna())
        issues = [
            "Missing target labels remain unavailable for supervised samples; their rows are retained for historical context.",
            "Anomaly flags require scientific review; no input or target outlier was automatically corrected.",
            "No training-dependent imputation/scaling was fitted; chronological splitting is deferred.",
        ]
        if sum(unresolved.values()):
            issues.append("Some input values remain NaN after three-hour forward filling.")
        if config.categorical_columns:
            issues.append("Wind direction remains categorical; encoding is deferred.")
        figure_name = f"figures/{dataset_id}_quality_diagnostics.png"
        report = _json_safe({
            "dataset_id": dataset_id, "status": "success",
            "scope": "Preliminary diagnostics only, not final model preprocessing or threshold tuning.",
            "environment": {"python": platform.python_version(), "pandas": pd.__version__},
            "cleaning": cleaning,
            "causal_fill_diagnostic": {
                "limit_hours": 3, "median_fallback": False,
                "repaired_input_counts": mask_counts(repairs),
                "repaired_observations": int(repairs.any(axis=1).sum()),
                "unresolved_feature_counts": unresolved,
                "unresolved_observations": int(filled[list(config.feature_columns)].isna().any(axis=1).sum()),
                "missing_target_count": int(filled[config.target_column].isna().sum()),
            },
            "causal_anomalies": detection.statistics,
            "remaining_issues": issues,
            "assumptions": [
                "Naive source timestamps; one-hour sampling. Any non-hourly step resets forward filling.",
                "PRSA stations are independent streams; statistics and repairs never cross stations.",
                "Rolling Hampel uses exact historical median/MAD in [t-24h, t); at least six finite past values.",
                "Zero MAD uses a 1e-12 numerical tolerance. Low-variance features such as rainfall can generate many review flags.",
                "Figures show the first seven days of the first station/series, without selecting intervals based on anomalies.",
                "No processed datasets are exported. PCA anomaly detection is deferred as a possible future extension.",
            ],
            "figure": figure_name,
            "source_sha256": {
                path: digest for path, digest in before_hashes.items()
                if (path.endswith("AirQualityUCI.csv")) == (config.source_name == "AirQualityUCI")
            },
        })
        _plot_diagnostics(raw, clean, filled, detection, dataset_id, report, output / figure_name)
        (output / f"{dataset_id}_preprocessing.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
        reports.append(report)
        print(f"{dataset_id}: {len(clean):,} rows; {cleaning['missing_target_count']:,} missing targets; {detection.statistics['anomalous_observations']:,} flagged rows", flush=True)
    if _source_hashes() != before_hashes:
        raise RuntimeError("Source CSV content changed during report generation.")
    lines = [
        "# Preliminary preprocessing data quality diagnostics", "",
        "Actual raw CSVs; fixed illustrative defaults only. Do not use full-dataset diagnostics "
        "to tune thresholds, choose models, or estimate validation/test performance. "
        "No training medians, global outlier references, or scalers were fitted to these datasets. "
        "Raw source SHA256 hashes were verified unchanged.", "",
        "| Task | Rows before/after | Exact duplicates removed | Conflicting timestamps | Invalid markers | Infinity | Missing targets | Unresolved input cells after causal fill | Flagged input cells / rows | Gaps | Stations |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        cleaning = report["cleaning"]
        causal = report["causal_fill_diagnostic"]
        detection_stats = report["causal_anomalies"]
        lines.append(
            f"| {report['dataset_id']} | {cleaning['original_rows']:,}/{cleaning['cleaned_rows']:,} "
            f"| {cleaning['exact_duplicates_removed']} | {cleaning['conflicting_timestamps']} "
            f"| {sum(cleaning['invalid_marker_counts'].values()):,} | {sum(cleaning['infinite_value_counts'].values())} "
            f"| {cleaning['missing_target_count']:,} | {sum(causal['unresolved_feature_counts'].values()):,} "
            f"| {sum(detection_stats['anomaly_counts'].values()):,} / {detection_stats['anomalous_observations']:,} "
            f"| {cleaning['temporal_gaps']['count']} | {cleaning['number_of_stations'] or 'N/A'} |"
        )
    lines.extend([
        "", "Invalid-marker counts include both predictors and the target. Missing targets are never filled. "
        "Anomaly counts concern only numerical inputs, using raw cleaned histories. "
        "Forward filling covers configured inputs (including wind direction), at most three consecutive hourly entries; "
        "it does not cross station boundaries or temporal gaps.", "",
        "Hampel reference: historical median and 1.4826 × MAD; 24 elapsed hours excluding the current observation, "
        "minimum six finite historical values, k=3. Zero MAD uses a 1e-12 floor. "
        "Flags can represent valid pollution episodes or departures from constant rainfall; no outliers are automatically corrected.",
    ])
    for report in reports:
        lines.extend([
            "", f"## {report['dataset_id'].upper()}", "",
            f"[Detailed JSON]({report['dataset_id']}_preprocessing.json)", "",
            f"![Preliminary {report['dataset_id']} diagnostics]({report['figure']})", "",
            "| Feature | Missing before repair | Repaired cells | Unresolved cells | Rolling Hampel flags |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for column, missing in report["cleaning"]["missing_feature_counts"].items():
            lines.append(
                f"| {column} | {missing} | {report['causal_fill_diagnostic']['repaired_input_counts'][column]} "
                f"| {report['causal_fill_diagnostic']['unresolved_feature_counts'][column]} "
                f"| {report['causal_anomalies']['anomaly_counts'].get(column, 'N/A (categorical)')} |"
            )
        lines.extend(["", *[f"- {issue}" for issue in report["remaining_issues"]]])
    lines.extend([
        "", "## Reproduce from the SmartSoft root", "", "```powershell",
        "$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')",
        ".\\.venv\\Scripts\\python.exe -m utils.preprocessing_reports",
        ".\\.venv\\Scripts\\python.exe -m pytest -q",
        "```", "",
    ])
    (output / "preprocessing_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return reports


if __name__ == "__main__":
    generate_preprocessing_reports()
