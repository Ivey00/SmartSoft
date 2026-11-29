"""Step 04 deterministic feature reports and explicitly optional illustrations."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
from typing import Any

import numpy as np
import pandas as pd

from ._preprocessing_common import numeric_features, station_frames
from .config import DATASETS_DIR, PROJECT_ROOT, FeatureEngineeringConfig, get_dataset_config
from .data_inspection import _json_safe
from .data_loader import load_dataset
from .feature_engineering import COMPASS_DIRECTIONS, WIND_ANGLES_DEGREES, FeatureEngineer
from .preprocessing import clean_dataset, forward_fill_features
from .preprocessing_reports import _source_hashes


def _figures(
    dataset_id: str, default: Any, demo: Any, column: str,
    observed_wind: pd.Series | None, output: Path,
) -> list[str]:
    os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / ".cache" / "matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = []

    def save(figure: Any, suffix: str) -> None:
        name = f"figures/{dataset_id}_{suffix}.png"
        figure.savefig(output / name, dpi=135)
        plt.close(figure)
        figures.append(name)

    for prefix, period, labels in (
        ("hour", 24, [f"{hour:02d}:00" for hour in range(24)]),
        ("month", 12, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]),
    ):
        positions = np.arange(period)
        angle = 2 * np.pi * positions / period
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        axes[0].plot(positions, np.sin(angle), marker="o", label=f"{prefix}_sin")
        axes[0].plot(positions, np.cos(angle), marker="o", label=f"{prefix}_cos")
        axes[0].set_xticks(positions, labels, rotation=45)
        axes[0].set_xlabel("Zero-based calendar position")
        axes[0].set_ylim(-1.2, 1.2)
        axes[0].legend()
        closed = np.r_[angle, angle[0]]
        axes[1].plot(np.sin(closed), np.cos(closed), color="0.7")
        axes[1].scatter(np.sin(angle), np.cos(angle), c=positions, cmap="hsv", vmin=0, vmax=period)
        for x, y, label in zip(np.sin(angle), np.cos(angle), labels):
            axes[1].text(x * 1.14, y * 1.14, label, ha="center", va="center", fontsize=8)
        axes[1].set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), xlabel="sin", ylabel="cos", aspect="equal")
        axes[1].set_title("Adjacent cycle endpoints stay adjacent")
        fig.suptitle(f"{dataset_id.upper()}: DEFAULT {prefix} encoding — deterministic mapping, not a fitted relationship")
        save(fig, f"default_{prefix}_cycle")
    if observed_wind is not None:
        angle = np.deg2rad([WIND_ANGLES_DEGREES[value] for value in COMPASS_DIRECTIONS])
        counts = observed_wind.astype("string").str.strip().str.upper().value_counts().reindex(COMPASS_DIRECTIONS, fill_value=0)
        fig, axis = plt.subplots(figsize=(8, 7), layout="constrained")
        circle = np.linspace(0, 2 * np.pi, 360)
        axis.plot(np.sin(circle), np.cos(circle), color="0.7")
        points = axis.scatter(np.sin(angle), np.cos(angle), c=counts.to_numpy(), s=90, cmap="viridis")
        for x, y, direction in zip(np.sin(angle), np.cos(angle), COMPASS_DIRECTIONS):
            axis.text(x * 1.16, y * 1.16, direction, ha="center", va="center")
        axis.annotate("Clockwise bearings", xy=(.74, .74), xytext=(0, .3), arrowprops={"arrowstyle": "->"})
        axis.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), xlabel="wind_dir_sin", ylabel="wind_dir_cos", aspect="equal")
        fig.colorbar(points, ax=axis, label="Actual source observations before input filling")
        axis.set_title(f"{dataset_id.upper()}: DEFAULT 16-point wind-origin compass\nNorth=0 degrees; clockwise; unavailable wind remains NaN")
        save(fig, "default_wind_direction")
    time = demo.data.timestamp
    station = demo.data.station.iloc[0] if "station" in demo.data else "single series"
    for suffix, generated in (
        ("lags", [f"{column}_lag_{lag}" for lag in demo.config.lags]),
        ("rolling", [f"{column}_rolling_mean_6", f"{column}_rolling_min_6", f"{column}_rolling_max_6"]),
        ("rate_of_change", [f"{column}_delta_1"]),
    ):
        fig, axes = plt.subplots(2 if suffix in {"rolling", "rate_of_change"} else 1, 1, figsize=(15, 7), layout="constrained", squeeze=False)
        axis = axes[0, 0]
        axis.plot(time, demo.data[column], color="black", lw=1.2, label=f"{column}: current observed/preprocessed input")
        if suffix == "rate_of_change":
            second = axes[1, 0]
            second.plot(time, demo.data[generated[0]], color="tab:orange", label=generated[0])
            second.axhline(0, color="0.6", lw=.7)
            second.legend()
            second.set_ylabel("Input units per one-hour step")
        else:
            for name in generated:
                axis.plot(time, demo.data[name], label=name, alpha=.8, lw=1)
        if suffix == "rolling":
            second = axes[1, 0]
            second.plot(time, demo.data[f"{column}_rolling_std_6"], label=f"{column}_rolling_std_6 (sample ddof=1)")
            second.set_ylabel("Past-only standard deviation")
            second.legend()
        for row in axes:
            row[0].tick_params(axis="x", rotation=20)
        axis.legend(fontsize=8, ncol=2)
        axis.set_ylabel(f"{column} (source units)")
        fig.suptitle(
            f"{dataset_id.upper()}: OPTIONAL {suffix.replace('_', ' ')} demonstration — disabled by default\n"
            f"{station}, first seven chronological days; no feature/threshold/model selection"
        )
        save(fig, f"optional_{suffix}")
    return figures


def generate_feature_reports() -> list[dict[str, Any]]:
    """Inspect the fixed defaults and bounded optional demos without fitting parameters."""
    output = DATASETS_DIR / "reports" / "feature_engineering"
    (output / "figures").mkdir(parents=True, exist_ok=True)
    hashes = _source_hashes()
    reports = []
    for dataset_id in ("co", "nox", "so2", "o3"):
        config = get_dataset_config(dataset_id)
        clean, _ = clean_dataset(load_dataset(dataset_id), dataset_id)
        missing_mask = clean[list(config.feature_columns)].isna()
        filled, _ = forward_fill_features(clean, dataset_id, limit=3)
        engineer = FeatureEngineer(dataset_id)
        result = engineer.transform(filled, missing_mask=missing_mask)
        expected = 14 if config.station_column is None else 18
        if len(result.feature_names) != expected:
            raise RuntimeError(f"Unexpected default feature count for {dataset_id}.")
        pd.testing.assert_frame_equal(filled, result.data[list(filled.columns)])
        pd.testing.assert_frame_equal(missing_mask, result.missing_mask)
        station, station_data = next(station_frames(filled, config))
        start = station_data.timestamp.min()
        sample = station_data.loc[station_data.timestamp.lt(start + pd.Timedelta(days=7))]
        numerical = numeric_features(config)
        column = next((name for name in ("TEMP", "T") if name in numerical), numerical[0])
        optional_config = FeatureEngineeringConfig(
            lag_features=True, lag_columns=(column,), rolling_statistics=True, rolling_columns=(column,),
            rate_of_change=True, difference_columns=(column,), missing_indicators=True,
        )
        demo = FeatureEngineer(dataset_id, optional_config).transform(sample, missing_mask=missing_mask.loc[sample.index])
        figures = _figures(dataset_id, result, demo, column, clean.wd if "wd" in clean else None, output)
        enabled = {
            name: getattr(result.config, name) for name in (
                "hour", "day_of_week", "month", "wind_direction", "lag_features", "rolling_statistics",
                "rate_of_change", "missing_indicators", "station_encoding",
            )
        }
        report = _json_safe({
            "dataset_id": dataset_id, "rows": len(result.data), "status": "success",
            "environment": {"python": platform.python_version(), "pandas": pd.__version__},
            "source_input_policy": "Stateless normalization of invalid markers followed by existing three-hour station/gap-aware input forward fill; no fitted statistics or scaling.",
            "original_feature_names": config.feature_columns,
            "original_numeric_feature_names": numerical,
            "generated_feature_names": [name for name in result.feature_names if name not in numerical],
            "final_feature_names": result.feature_names,
            "final_numerical_feature_count": len(result.feature_names),
            "feature_descriptions": result.descriptions,
            "data_types": result.features.dtypes.astype(str).to_dict(),
            "metadata_columns": result.metadata_columns, "target_column": result.target_column,
            "default_configuration": asdict(result.config), "enabled_transformations": enabled,
            "statistics": result.statistics,
            "generated_missingness_interpretation": "Calendar features introduce no missingness with valid timestamps. Wind sin/cos both inherit missing wd; they do not invent a direction. Optional histories can be unavailable at boundaries or when source observations are missing; no NaN is imputed here.",
            "original_missing_input_counts": missing_mask.sum().astype(int).to_dict(),
            "missing_target_count": int((~result.target_available).sum()),
            "example_transformed_observations": result.data.head(5).to_dict("records"),
            "example_target_available": result.target_available.head(5).tolist(),
            "optional_demonstration": {
                "scope": "Fixed first seven days of the first station/series; explanatory only, not the default configuration or model selection.",
                "station": station, "start": sample.timestamp.min(), "end": sample.timestamp.max(), "rows": len(sample),
                "configuration": asdict(demo.config), "selected_input": column,
                "feature_names": demo.feature_names, "numerical_feature_count": len(demo.feature_names),
                "feature_descriptions": demo.descriptions, "data_types": demo.features.dtypes.astype(str).to_dict(),
                "statistics": demo.statistics, "examples": demo.data.head(5).to_dict("records"),
                "station_encoding": "Disabled; its training-only vocabulary and unknown-station policies are verified on synthetic fixtures, not fitted on full real datasets.",
            },
            "assumptions": [
                "Source timestamps are used without timezone conversion: hour 0..23, Monday weekday 0..6, January month position 0..11.",
                "Calendar cycles describe recurring time positions, not a fitted environmental relationship; month lengths are not treated as equal elapsed durations.",
                "Wind is the meteorological origin bearing: north at zero degrees, clockwise angles. Components encode bearing, not velocity.",
                "Raw wd, timestamps, stations, target labels and availability remain metadata; only final_feature_names are numerical model inputs.",
                "No target lags/differences/rolling statistics, no target availability feature, no anomaly flag feature, and no outlier correction.",
                "Temporal features do not impute source values. Lag/rolling histories reset at any unsupported hourly gap or station boundary; a long measurement outage ages out of finite historical windows.",
                "History is supplied explicitly and must precede current observations per station; no transform refits or retains implicit sensor history.",
                "Default engineered data remain incomplete where inputs or directions are unavailable; sample admissibility and sequences are deferred to Step 05.",
                "Existing DatasetScaler selects original numeric inputs only; future scaling of the full engineered schema must use final_feature_names and training-only fitting explicitly.",
                "Optional histories change available information. Fair primary comparisons must match information horizons across all four models; no experiment configuration is selected here.",
            ],
            "figures": figures,
            "source_sha256": {path: digest for path, digest in hashes.items() if path.endswith("AirQualityUCI.csv") == (config.source_name == "AirQualityUCI")},
        })
        (output / f"{dataset_id}_features.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        reports.append(report)
        print(f"{dataset_id}: {len(result.data):,} rows, {len(result.feature_names)} default numeric features, {len(figures)} figures", flush=True)
    if hashes != _source_hashes():
        raise RuntimeError("Source CSV hashes changed during feature diagnostics.")
    lines = [
        "# SmartSoft Step 04 — Shared feature engineering", "",
        "Actual source diagnostics, with fixed defaults and clearly separate optional demonstrations. "
        "No full-data statistical preprocessing, feature selection, model optimization, final splits, or sequences. "
        "Source SHA256 hashes verified unchanged; all labels and observations retained. "
        "No full engineered, scaled, or imputed datasets are exported.", "",
        "Inputs use stateless cleaning plus the existing three-hour bounded causal forward fill. "
        "Original pre-fill missing masks are retained. Anomaly flags never trigger corrections or become default model inputs.", "",
        "| Task | Rows | Original numeric inputs | Calendar additions | Wind additions | Final default numerical count |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        lines.append(f"| {report['dataset_id']} | {report['rows']:,} | {len(report['original_numeric_feature_names'])} | 6 | {2 if report['enabled_transformations']['wind_direction'] else 0} | {report['final_numerical_feature_count']} |")
    lines.extend(["", "The six default calendar features encode hour, day of week, and month as sine/cosine pairs. "
        "January and Monday are zero-based positions; midnight and year/week boundaries stay adjacent on their circles. "
        "PRSA replaces raw categorical wd in the numeric schema with two clockwise meteorological bearing components; "
        "raw wd remains metadata. Missing directions yield NaN, and unknown directions raise by default.", "",
        "Lag, rolling, first-difference, missing-indicator, and station one-hot features are disabled by default. "
        "Optional plots use one temperature input over the first seven days of one station/series, "
        "with original missing indicators also enabled in the demonstration schema. "
        "No selection is inferred from these full-source diagnostics.", ""])
    for report in reports:
        task = report["dataset_id"]
        lines.extend([f"## {task.upper()}", "", f"[Complete feature JSON]({task}_features.json)", "",
            "Ordered numerical inputs: " + ", ".join(f"`{name}`" for name in report["final_feature_names"]) + ".", "",
            "| Generated default feature | Data type | Missing observations |",
            "| --- | --- | ---: |"])
        for name in report["generated_feature_names"]:
            lines.append(f"| {name} | {report['data_types'][name]} | {report['statistics']['generated_missing_counts'][name]} |")
        demo = report["optional_demonstration"]
        lines.extend(["", f"Missing targets retained: {report['missing_target_count']:,}. "
            f"Optional demonstration: {demo['rows']} rows from {demo['station']}, {demo['start']} through {demo['end']}; "
            f"{demo['numerical_feature_count']} numeric features including optional {demo['selected_input']} histories and original-missing indicators. "
            "Its per-feature descriptions/default types, optional names and missing counts, and example rows are recorded in JSON. "
            "Station one-hot encoding is tested with synthetic training vocabularies; no real station encoder is fitted here.", ""])
        for figure in report["figures"]:
            lines.extend([f"![{task} feature diagnostics]({figure})", ""])
    lines.extend(["## Integration and limitations", "",
        "Use `FeatureEngineer.transform(PreprocessingResult)` to preserve original missing, repaired, anomaly, and target availability masks. "
        "For a DataFrame, supply `missing_mask` explicitly when enabling original-missing indicators. "
        "Use `result.features` or `result.data.loc[:, list(result.feature_names)]` as the model-input schema; "
        "never select all numeric columns indiscriminately because labels/metadata can be numeric too.", "",
        "Histories use only configured original numeric inputs. Lags select exact preceding hourly rows inside contiguous station segments. "
        "Rolling statistics use [t-window,t), skipping missing observations subject to an explicit minimum count; std uses sample ddof=1 by default. "
        "First differences need two finite hourly neighbors. Long missing runs are not filled by feature engineering. "
        "Current calendar encoding and known wind directions remain available independently of measurement history.", "",
        "Validation/testing/online history is an explicit already preprocessed DataFrame (or PreprocessingResult) supplied through `history`. "
        "It must be strictly earlier per station; overlapping/future context raises. Independent calls have independent warm-up NaN. "
        "Station encoding uses a sorted training-only vocabulary and a stable schema; unknown stations either raise or are explicitly logged and represented with all-zero one-hot values.", "",
        "All four models should share the default 14/18-feature configuration. Lag/rolling features are optional extra experiments; "
        "LSTM/CNN will obtain history from Step 05 sequences, so comparisons must match historical information. "
        "No supervised sequences, model architecture, split, scaling fit, or training is implemented here. "
        "The existing DatasetScaler handles original numeric inputs only, not the expanded schema; "
        "future engineered-feature scaling must explicitly use the returned ordered names and fit on training data alone.", "",
        "## Reproduce from the SmartSoft root", "", "```powershell",
        "$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')",
        ".\\.venv\\Scripts\\python.exe -m utils.feature_engineering_reports",
        ".\\.venv\\Scripts\\python.exe -m pytest -q", "```", "",
    ])
    (output / "feature_engineering_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return reports


if __name__ == "__main__":
    generate_feature_reports()
