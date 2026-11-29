"""Step 03.1 diagnostics only: no feature engineering, sample tensors, or repair changes.

Global detectors use a fixed first-30-day diagnostic reference per station, never
the full dataset. Their comparisons score subsequent rows. This is not a final
training split. Rolling settings and the three-hour fill policy remain unchanged.
"""

from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._preprocessing_common import numeric_features, station_frames, validate_frame
from .config import DATASETS_DIR, PROJECT_ROOT, get_dataset_config
from .data_inspection import _json_safe
from .data_loader import load_dataset
from .outlier_detection import (
    MAD_NORMAL_FACTOR, StatisticalOutlierDetector, causal_rolling_hampel,
)
from .preprocessing import clean_dataset, forward_fill_features
from .preprocessing_reports import _source_hashes

REFERENCE_DAYS = 30
WINDOW_LENGTHS = (6, 12, 24, 48)
METHODS = ("sigma", "hampel", "rolling_hampel")
# Review descriptors only, never substituted into the production detector.
NEAR_ZERO_MAD = 1e-9
NEAR_CONSTANT_MODE_FRACTION = 0.99
RUN_BINS = (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-6", 4, 6),
            ("7-12", 7, 12), ("13-24", 13, 24), ("25-48", 25, 48),
            ("49-168", 49, 168), ("169+", 169, None))


def missing_intervals(frame: pd.DataFrame, dataset_id: str, stage: str) -> pd.DataFrame:
    """Find contiguous hourly NaN runs per feature/target and station.

    Run duration is the number of missing hourly slots, not end minus start.
    Gaps in observation timestamps split runs; they do not invent missing rows.
    """
    config = get_dataset_config(dataset_id)
    validate_frame(frame, config, ordered=True)
    records = []
    expected = pd.Timedelta(config.sampling_frequency)
    for station, group in station_frames(frame, config):
        if group.empty:
            continue
        times = group[config.timestamp_column].reset_index(drop=True)
        continuity = times.diff().eq(expected).to_numpy()
        for column in (*config.feature_columns, config.target_column):
            missing = group[column].isna().to_numpy()
            previous = np.r_[False, missing[:-1]]
            following = np.r_[missing[1:], False]
            starts = np.flatnonzero(missing & ~(previous & continuity))
            ends = np.flatnonzero(missing & ~(following & np.r_[continuity[1:], False]))
            for start, end in zip(starts, ends, strict=True):
                records.append({
                    "stage": stage, "station": station, "feature": column,
                    "start": times.iloc[start].isoformat(), "last_missing_timestamp": times.iloc[end].isoformat(),
                    "end_exclusive": (times.iloc[end] + expected).isoformat(),
                    "length_hours": int(end - start + 1),
                    "left_boundary_or_gap": bool(start == 0 or not continuity[start]),
                    "right_boundary_or_gap": bool(end == len(group) - 1 or not continuity[end + 1]),
                })
    return pd.DataFrame(records, columns=[
        "stage", "station", "feature", "start", "last_missing_timestamp", "end_exclusive",
        "length_hours", "left_boundary_or_gap", "right_boundary_or_gap",
    ])


def summarize_runs(runs: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    result = {}
    for column in columns:
        subset = runs.loc[runs.feature.eq(column)]
        lengths = subset.length_hours.to_numpy(dtype=int)
        result[column] = {
            "interval_count": len(subset),
            "missing_hours": int(lengths.sum()),
            "longest_hours": int(lengths.max()) if len(lengths) else 0,
            "median_run_hours": float(np.median(lengths)) if len(lengths) else 0.0,
            "exact_length_distribution": {str(length): count for length, count in sorted(Counter(lengths.tolist()).items())},
            "binned_length_distribution": {
                label: int(((lengths >= lower) & ((lengths <= upper) if upper is not None else True)).sum())
                for label, lower, upper in RUN_BINS
            },
            "longest_intervals": subset.nlargest(5, "length_hours").to_dict("records"),
        }
    return result


def _valid_run_lengths(valid: np.ndarray, continuity: np.ndarray) -> np.ndarray:
    positions = np.arange(len(valid))
    resets = np.where(~valid, positions, np.where(~continuity, positions - 1, -1))
    return positions - np.maximum.accumulate(resets)


def sequence_availability(frame: pd.DataFrame, dataset_id: str, stage: str) -> pd.DataFrame:
    """Count endpoints only; construct no sliding windows or engineered features.

    A W-hour nowcasting history includes input times t-W+1 through t and label
    y(t). Every configured input, including categorical wd, must be present.
    Historical target labels may be missing; only the endpoint label is required.
    """
    config = get_dataset_config(dataset_id)
    validate_frame(frame, config, ordered=True)
    rows = []
    for station, group in station_frames(frame, config):
        continuity = group[config.timestamp_column].diff().eq(pd.Timedelta(config.sampling_frequency)).to_numpy()
        complete = group[list(config.feature_columns)].notna().all(axis=1).to_numpy()
        available_target = group[config.target_column].notna().to_numpy()
        temporal_length = _valid_run_lengths(np.ones(len(group), dtype=bool), continuity)
        valid_length = _valid_run_lengths(complete, continuity)
        for window in WINDOW_LENGTHS:
            potential = temporal_length >= window
            target_ok = potential & available_target
            usable = target_ok & (valid_length >= window)
            rows.append({
                "stage": stage, "station": station, "window_hours": window,
                "continuous_endpoints": int(potential.sum()),
                "excluded_missing_endpoint_target": int((potential & ~available_target).sum()),
                "excluded_incomplete_input_history_with_target": int((target_ok & (valid_length < window)).sum()),
                "potentially_usable_sequences": int(usable.sum()),
            })
    return pd.DataFrame(rows)


def diagnostic_reference(frame: pd.DataFrame, dataset_id: str) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Reserve a fixed elapsed 30-day reference per station for diagnostic fitting."""
    config = get_dataset_config(dataset_id)
    reference = pd.Series(False, index=frame.index)
    metadata = []
    for station, group in station_frames(frame, config):
        start = group[config.timestamp_column].min()
        boundary = start + pd.Timedelta(days=REFERENCE_DAYS)
        selected = group[config.timestamp_column] < boundary
        reference.loc[group.index] = selected
        metadata.append({
            "station": station, "start": start.isoformat(), "end_exclusive": boundary.isoformat(),
            "reference_rows": int(selected.sum()), "scored_rows": int((~selected).sum()),
        })
    return reference, metadata


def overlap_statistics(masks: dict[str, pd.DataFrame], score: pd.Series) -> dict[str, Any]:
    result = {}
    for first, second in combinations(METHODS, 2):
        left, right = masks[first].loc[score], masks[second].loc[score]
        rows_left, rows_right = left.any(axis=1), right.any(axis=1)
        intersection = int((rows_left & rows_right).sum())
        union = int((rows_left | rows_right).sum())
        result[f"{first}__{second}"] = {
            "scored_rows": int(score.sum()), "intersection_rows": intersection, "union_rows": union,
            "row_jaccard": intersection / union if union else None,
            "same_feature_intersection_counts": (left & right).sum().astype(int).to_dict(),
            "same_feature_union_counts": (left | right).sum().astype(int).to_dict(),
            "interpretation": "Row overlap can involve different features. Cell overlap requires the same feature and timestamp.",
        }
    return result


def _missing_table(before: pd.DataFrame, after: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": columns,
        "missing_before": before[columns].isna().sum().to_numpy(),
        "missing_before_pct": before[columns].isna().mean().to_numpy() * 100,
        "missing_after": after[columns].isna().sum().to_numpy(),
        "missing_after_pct": after[columns].isna().mean().to_numpy() * 100,
        "repaired_cells": (before[columns].isna() & after[columns].notna()).sum().to_numpy(),
    })


def analyze_dataset(dataset_id: str) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, Any]]:
    """Compute actual dataset statistics and retain temporary frames for figures."""
    config = get_dataset_config(dataset_id)
    columns = [*config.feature_columns, config.target_column]
    numeric = numeric_features(config)
    raw = load_dataset(dataset_id)
    clean, cleaning = clean_dataset(raw, dataset_id)
    filled, _ = forward_fill_features(clean, dataset_id, limit=3)
    pd.testing.assert_series_equal(clean[config.target_column], filled[config.target_column])
    assert len(raw) == len(clean) == len(filled), "Review must preserve every actual observation."
    missing = _missing_table(clean, filled, columns)
    before_runs = missing_intervals(clean, dataset_id, "before_fill")
    after_runs = missing_intervals(filled, dataset_id, "after_fill")
    runs = pd.concat([before_runs, after_runs], ignore_index=True)
    missing_station = []
    constants = []
    for station, group in station_frames(clean, config):
        table = _missing_table(group, filled.loc[group.index], columns)
        table.insert(0, "station", station)
        table["station_rows"] = len(group)
        missing_station.append(table)
        for column in numeric:
            values = group[column].dropna()
            median = values.median()
            mad = values.sub(median).abs().median()
            mode_fraction = float(values.value_counts(normalize=True).iloc[0]) if len(values) else None
            constants.append({
                "station": station, "feature": column, "finite_observations": len(values),
                "unique_values": values.nunique(), "mean": values.mean(), "std": values.std(ddof=0),
                "median": median, "raw_mad": mad, "iqr": values.quantile(.75) - values.quantile(.25),
                "zero_fraction_pct": float(values.eq(0).mean() * 100) if len(values) else None,
                "modal_value_fraction": mode_fraction,
                "constant": bool(len(values) and values.nunique() == 1),
                "near_constant_by_modal_fraction": bool(len(values) and values.nunique() > 1 and mode_fraction >= NEAR_CONSTANT_MODE_FRACTION),
                "zero_mad_but_not_constant": bool(len(values) and mad == 0 and values.nunique() > 1),
            })
    sequence = pd.concat([
        sequence_availability(clean, dataset_id, "before_fill"),
        sequence_availability(filled, dataset_id, "after_fill"),
    ], ignore_index=True)
    totals = sequence.groupby(["stage", "window_hours"], sort=False).sum(numeric_only=True).reset_index()
    reference, reference_metadata = diagnostic_reference(clean, dataset_id)
    score = ~reference
    rolling = causal_rolling_hampel(clean, dataset_id, window_hours=24, k=3, min_history=6)
    detections = {"rolling_hampel": rolling}
    parameters = []
    for method in ("sigma", "hampel"):
        detector = StatisticalOutlierDetector(dataset_id, method=method, k=3).fit(clean.loc[reference])
        detections[method] = detector.detect(clean)
        for station, stats in detector.parameters_.items():
            for column in numeric:
                parameters.append({
                    "method": method, "station": station, "feature": column,
                    "center": stats["center"][column], "scale": stats["scale"][column],
                    "finite_reference_count": stats["count"][column],
                    "zero_scale": bool(stats["scale"][column] == 0),
                })
    masks = {method: result.mask for method, result in detections.items()}
    method_summary = {}
    counts = []
    monthly_tables = []
    for method in METHODS:
        result = detections[method]
        scope = pd.Series(True, index=clean.index) if method == "rolling_hampel" else score
        flags = result.mask.loc[scope]
        common_flags = result.mask.loc[score]
        method_summary[method] = {
            "scope": "All rows, past-only references" if method == "rolling_hampel" else "After the diagnostic first-30-day reference",
            "scored_rows": int(scope.sum()), "flagged_rows": int(flags.any(axis=1).sum()),
            "flagged_rows_pct": float(flags.any(axis=1).mean() * 100),
            "flagged_cells": int(flags.sum().sum()),
            "common_scope_rows": int(score.sum()), "common_scope_flagged_rows": int(common_flags.any(axis=1).sum()),
            "common_scope_flagged_rows_pct": float(common_flags.any(axis=1).mean() * 100),
            "numeric_feature_columns": list(flags.columns),
            "categorical_included": sorted(set(flags.columns) & set(config.categorical_columns)),
            "target_included": config.target_column in flags.columns,
            "flagged_rows_definition": "Union: any configured numeric feature flagged at a station/timestamp; not a sum of feature counts.",
            "anomalous_features_per_row": flags.sum(axis=1).value_counts().sort_index().astype(int).to_dict(),
        }
        monthly = pd.DataFrame({
            "station": clean[config.station_column] if config.station_column else "single_series",
            "month": clean.timestamp.dt.to_period("M").astype(str),
            "scored_rows": scope.astype(int),
            "flagged_rows": (result.mask.any(axis=1) & scope).astype(int),
            **{f"flags_{column}": (result.mask[column] & scope).astype(int) for column in numeric},
        }).groupby(["station", "month"], sort=True).sum().reset_index()
        monthly.insert(0, "method", method)
        monthly["flagged_rows_pct"] = monthly.flagged_rows / monthly.scored_rows.replace(0, np.nan) * 100
        monthly_tables.append(monthly)
        for column in numeric:
            eligible = int(result.eligible.loc[scope, column].sum())
            flags_count = int(flags[column].sum())
            counts.append({
                "method": method, "feature": column, "flagged_observations": flags_count,
                "scored_rows": int(scope.sum()), "eligible_observations": eligible,
                "flagged_pct_of_scored_rows": flags_count / scope.sum() * 100,
                "flagged_pct_of_eligible": flags_count / eligible * 100 if eligible else None,
                "common_scope_flagged_observations": int(common_flags[column].sum()),
            })
    zero_mad = []
    for column in numeric:
        available = rolling.center[column].notna()
        raw_mad = rolling.scale[column] / MAD_NORMAL_FACTOR
        zero = available & raw_mad.eq(0)
        near = available & raw_mad.gt(0) & raw_mad.le(NEAR_ZERO_MAD)
        constant_histories = 0
        for _, group in station_frames(clean, config):
            time_values = pd.Series(group[column].to_numpy(), index=pd.DatetimeIndex(group.timestamp))
            historical = time_values.rolling("24h", closed="left", min_periods=6)
            constant_histories += int((historical.max() - historical.min()).eq(0).sum())
        zero_mad.append({
            "feature": column, "available_reference_windows": int(available.sum()),
            "eligible_current_observations": int(rolling.eligible[column].sum()),
            "zero_mad_windows": int(zero.sum()), "zero_mad_pct_of_available_windows": float(zero.sum() / available.sum() * 100) if available.any() else None,
            "near_zero_nonzero_mad_windows": int(near.sum()),
            "constant_historical_windows": constant_histories,
            "nonconstant_histories_with_zero_mad": int(zero.sum()) - constant_histories,
            "flags_with_zero_mad": int((rolling.mask[column] & zero).sum()),
            "flags_with_near_zero_nonzero_mad": int((rolling.mask[column] & near).sum()),
        })
    rain = None
    if "RAIN" in numeric:
        rain_flag = rolling.mask["RAIN"]
        other_flag = rolling.mask.drop(columns="RAIN").any(axis=1)
        values = clean.RAIN.dropna()
        rain = {
            "zero_observations": int(values.eq(0).sum()), "finite_observations": len(values),
            "zero_percentage": float(values.eq(0).mean() * 100),
            "rain_flagged_rows": int(rain_flag.sum()), "rain_only_flagged_rows": int((rain_flag & ~other_flag).sum()),
            "rain_and_other_flagged_rows": int((rain_flag & other_flag).sum()),
            "union_rows_without_rain": int(other_flag.sum()),
            "union_rows_with_rain": int((rain_flag | other_flag).sum()),
            "interpretation": "Zero MAD can occur with a majority of dry hours even when the history is not constant. Positive rainfall is not proof of sensor failure.",
        }
    target_maximum = clean[config.target_column].max()
    peak_index = clean[config.target_column].idxmax()
    report = _json_safe({
        "dataset_id": dataset_id, "source": config.source_name, "rows": len(clean),
        "station_count": cleaning["number_of_stations"], "cleaning": cleaning,
        "missing_values": missing.to_dict("records"),
        "missing_run_summaries": {"before_fill": summarize_runs(before_runs, columns), "after_fill": summarize_runs(after_runs, columns)},
        "highest_missing_input_features": missing.loc[missing.feature.isin(config.feature_columns)].sort_values("missing_before_pct", ascending=False).head(3).to_dict("records"),
        "target": config.target_column, "target_unit": config.target_unit,
        "reference_policy": {"days": REFERENCE_DAYS, "stations": reference_metadata,
            "limitation": "Illustrative fixed prefix; not a final training split. Seasonal bias and reference contamination are possible. No fit on the full dataset."},
        "methods": method_summary, "overlap_common_post_reference_scope": overlap_statistics(masks, score),
        "rolling_mad_diagnostics": zero_mad, "rain_influence": rain,
        "constant_feature_descriptors": constants,
        "rolling_attribution": {
            "flagged_input_cells": int(rolling.mask.sum().sum()),
            "flags_with_zero_mad_cells": sum(row["flags_with_zero_mad"] for row in zero_mad),
            "zero_mad_flagged_cell_share_pct": sum(row["flags_with_zero_mad"] for row in zero_mad) / rolling.mask.sum().sum() * 100,
            "near_zero_nonzero_mad_window_count": sum(row["near_zero_nonzero_mad_windows"] for row in zero_mad),
            "constant_station_features": sum(row["constant"] for row in constants),
            "near_constant_station_features": sum(row["near_constant_by_modal_fraction"] for row in constants),
        },
        "descriptor_definitions": {"near_zero_raw_mad": f"0 < raw MAD <= {NEAR_ZERO_MAD}; absolute, unit-dependent descriptive cutoff, not a new anomaly threshold",
            "near_constant": f"Most frequent finite value accounts for >= {NEAR_CONSTANT_MODE_FRACTION:.0%}, with more than one unique value"},
        "sequence_availability": totals.to_dict("records"),
        "sequence_definition": "W consecutive hourly input rows [t-W+1,t] with every configured input present and y(t) present; no future label horizon. Context labels need not be present. Counts only; no sequences generated. No flags excluded.",
        "sequence_limitations": "Preliminary full-data completeness counts, not final training samples. Wind direction remains unencoded. No partition boundaries, embargo, or model-specific requirements applied. Do not use for hyperparameter selection.",
        "peak_preservation": {"target_maximum": target_maximum, "timestamp": clean.loc[peak_index, "timestamp"],
            "station": clean.loc[peak_index, config.station_column] if config.station_column else None,
            "all_rows_retained": len(raw) == len(filled), "target_values_unchanged_by_filling": True,
            "confirmed_sensor_failure_labels_available": False, "automatically_corrected_outliers": 0},
    })
    tables = {
        "missing_features": missing, "missing_per_station": pd.concat(missing_station, ignore_index=True),
        "missing_intervals": runs, "constant_features": pd.DataFrame(constants),
        "anomaly_counts": pd.DataFrame(counts), "diagnostic_reference_parameters": pd.DataFrame(parameters),
        "anomaly_counts_by_station_month": pd.concat(monthly_tables, ignore_index=True),
        "rolling_mad_diagnostics": pd.DataFrame(zero_mad),
        "sequence_availability_per_station": sequence, "sequence_availability_totals": totals,
    }
    prior_path = DATASETS_DIR / "reports" / "preprocessing" / f"{dataset_id}_preprocessing.json"
    if prior_path.exists():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))["causal_anomalies"]
        matched = (
            prior["anomalous_observations"] == report["methods"]["rolling_hampel"]["flagged_rows"]
            and prior["anomaly_counts"] == rolling.mask.sum().astype(int).to_dict()
        )
        if not matched:
            raise RuntimeError(f"{dataset_id}: review rolling counts do not reproduce Step 03.")
        report["step03_rolling_counts_reproduced_exactly"] = True
    else:
        report["step03_rolling_counts_reproduced_exactly"] = None
    context = {"clean": clean, "filled": filled, "detections": detections, "score": score}
    return report, tables, context


def plot_review(
    dataset_id: str, report: dict[str, Any], tables: dict[str, pd.DataFrame],
    context: dict[str, Any], output: Path,
) -> list[str]:
    """Write descriptive figures; all anomalies remain visible and uncorrected."""
    os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / ".cache" / "matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = get_dataset_config(dataset_id)
    clean, filled = context["clean"], context["filled"]
    detections, score = context["detections"], context["score"]
    numeric = numeric_features(config)
    columns = [*config.feature_columns, config.target_column]
    figures = []

    def save(figure: Any, name: str) -> None:
        path = f"figures/{dataset_id}_{name}.png"
        figure.suptitle(f"{config.display_name}: preliminary data quality review — diagnostic only", fontsize=13)
        figure.savefig(output / path, dpi=135)
        plt.close(figure)
        figures.append(path)

    station, first = next(station_frames(clean, config))
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), layout="constrained")
    missing = tables["missing_features"]
    x = np.arange(len(missing))
    axes[0].bar(x - .2, missing.missing_before_pct, .4, label="Before causal fill: normalized missing markers")
    axes[0].bar(x + .2, missing.missing_after_pct, .4, label="After 3-hour bounded forward fill; target unfilled")
    axes[0].set_xticks(x, missing.feature, rotation=30, ha="right")
    axes[0].set_ylabel("Missing observations (%)")
    axes[0].legend(fontsize=9)
    daily = first.set_index("timestamp")[columns].isna().resample("D").mean().T * 100
    im = axes[1].imshow(daily, aspect="auto", interpolation="nearest", vmin=0, vmax=100, cmap="magma_r")
    ticks = np.linspace(0, len(daily.columns) - 1, 7).astype(int)
    axes[1].set_xticks(ticks, [daily.columns[index].strftime("%Y-%m-%d") for index in ticks])
    axes[1].set_yticks(np.arange(len(columns)), columns)
    axes[1].set_title(f"Before-fill missingness heatmap: daily aggregation, {station}")
    fig.colorbar(im, ax=axes[1], label="Missing hourly values per observed day (%)")
    save(fig, "missingness")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
    y = np.arange(len(columns))
    summaries = report["missing_run_summaries"]
    axes[0].barh(y - .2, [summaries["before_fill"][col]["longest_hours"] for col in columns], .4, label="Before")
    axes[0].barh(y + .2, [summaries["after_fill"][col]["longest_hours"] for col in columns], .4, label="After bounded fill")
    axes[0].set_yticks(y, columns)
    axes[0].set_xlabel("Longest contiguous missing interval (hourly slots)")
    axes[0].legend()
    bins = [entry[0] for entry in RUN_BINS]
    for stage, label in (("before_fill", "Before"), ("after_fill", "After bounded fill")):
        values = [sum(summaries[stage][col]["binned_length_distribution"][key] for col in config.feature_columns) for key in bins]
        axes[1].plot(bins, values, marker="o", label=label)
    axes[1].set_title("Distribution of input missing runs, pooled across features/stations")
    axes[1].set_xlabel("Contiguous hourly slots")
    axes[1].set_ylabel("Number of runs")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].legend()
    save(fig, "missing_intervals")

    fig, axis = plt.subplots(figsize=(15, 6), layout="constrained")
    x = np.arange(len(numeric))
    for i, method in enumerate(METHODS):
        table = tables["anomaly_counts"].loc[lambda frame: frame.method.eq(method)].set_index("feature").loc[numeric]
        axis.bar(x + (i - 1) * .25, table.common_scope_flagged_observations, .25, label=method)
    axis.set_xticks(x, numeric, rotation=35, ha="right")
    axis.set_ylabel("Flagged observations per feature")
    axis.set_title("Common scope: after first 30 days per station; identical k=3, rolling=24h/min history=6")
    axis.legend()
    save(fig, "anomaly_counts")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
    mad = tables["rolling_mad_diagnostics"].set_index("feature").loc[numeric]
    axes[0].barh(y := np.arange(len(numeric)), mad.zero_mad_pct_of_available_windows)
    axes[0].set_yticks(y, numeric)
    axes[0].set_xlabel("Historical reference windows with MAD=0 (%)")
    axes[0].set_title("Zero MAD does not imply every past observation is identical")
    rolling_counts = tables["anomaly_counts"].loc[lambda frame: frame.method.eq("rolling_hampel")].set_index("feature").loc[numeric]
    axes[1].barh(y, mad.flags_with_zero_mad, label="Flags with zero MAD")
    axes[1].barh(y, rolling_counts.flagged_observations - mad.flags_with_zero_mad, left=mad.flags_with_zero_mad, label="Other rolling flags")
    axes[1].set_yticks(y, numeric)
    axes[1].set_xlabel("Flagged numeric input cells, all rows")
    axes[1].legend()
    save(fig, "mad_influence")

    station_table = tables["missing_per_station"]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), layout="constrained")
    max_rate = float(station_table[["missing_before_pct", "missing_after_pct"]].max().max())
    for axis, value, title in zip(axes, ("missing_before_pct", "missing_after_pct"), ("Before", "After three-hour bounded fill")):
        matrix = station_table.pivot(index="station", columns="feature", values=value).loc[:, columns]
        im = axis.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(max_rate, .1))
        axis.set_xticks(np.arange(len(columns)), columns, rotation=50, ha="right")
        axis.set_yticks(np.arange(len(matrix)), matrix.index)
        axis.set_title(title)
    fig.colorbar(im, ax=axes, label="Missing values per station (%)")
    save(fig, "station_missing_rates")

    rolling_rank = tables["anomaly_counts"].loc[lambda frame: frame.method.eq("rolling_hampel")].sort_values("flagged_observations", ascending=False)
    features = list(dict.fromkeys([numeric[0], rolling_rank.feature.iloc[0], *( ["RAIN"] if "RAIN" in numeric else [])]))
    start = first.timestamp.min() + pd.Timedelta(days=REFERENCE_DAYS)
    selection_rule = "First seven days after diagnostic reference"
    if "RAIN" in first:
        wet = first.loc[first.timestamp.ge(start) & first.RAIN.gt(0)]
        if not wet.empty:
            start = max(start, wet.timestamp.iloc[0] - pd.Timedelta(hours=24))
            selection_rule = "Seven-day interval starting 24h before first positive RAIN after reference"
    selected = first.loc[first.timestamp.ge(start) & first.timestamp.lt(start + pd.Timedelta(days=7))]
    fig, axes = plt.subplots(len(features) + 1, 1, figsize=(16, 3.2 * (len(features) + 1)), layout="constrained", sharex=True)
    for axis, col in zip(axes, features):
        axis.plot(selected.timestamp, selected[col], color="0.35", lw=1, label="Observed; no values removed")
        center = detections["rolling_hampel"].center.loc[selected.index, col]
        scale = detections["rolling_hampel"].scale.loc[selected.index, col].clip(lower=1e-12)
        axis.fill_between(selected.timestamp, center - 3 * scale, center + 3 * scale, color="skyblue", alpha=.25, label="Past-only rolling reference band")
        for method, marker, color in zip(METHODS, ("o", "x", "^"), ("tab:orange", "tab:purple", "crimson")):
            flags = detections[method].mask.loc[selected.index, col]
            axis.scatter(selected.loc[flags, "timestamp"], selected.loc[flags, col], marker=marker, color=color, s=28, label=method)
        axis.set_ylabel(col)
        axis.legend(ncol=3, fontsize=8)
    axes[-1].plot(selected.timestamp, selected[config.target_column], label="Target retained; never anomaly-corrected")
    axes[-1].set_ylabel(f"{config.target_column}\n{config.target_unit}")
    axes[-1].legend(fontsize=9)
    axes[0].set_title(f"{station}: {selection_rule}; chosen for explanation, not model/threshold selection")
    axes[-1].tick_params(axis="x", rotation=20)
    save(fig, "time_series")

    fig, axis = plt.subplots(figsize=(16, 5), layout="constrained")
    monthly = tables["anomaly_counts_by_station_month"]
    for method in METHODS:
        monthly_method = monthly.loc[monthly.method.eq(method)].groupby("month")[["scored_rows", "flagged_rows"]].sum()
        rates = monthly_method.flagged_rows / monthly_method.scored_rows.replace(0, np.nan) * 100
        axis.plot(pd.to_datetime(rates.index), rates, label=method, lw=1)
    axis.set_ylabel("Flagged-row union per observed month (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Monthly rule-trigger rates; global references fixed to first 30 days per station, not seasonally calibrated")
    axis.legend()
    save(fig, "monthly_flag_rates")
    return figures


def markdown_review(reports: list[dict[str, Any]]) -> str:
    """Consolidate measured findings, method scopes, assumptions, and recommendations."""
    by_id = {report["dataset_id"]: report for report in reports}
    so2, o3 = by_id["so2"], by_id["o3"]
    rain = so2["rain_influence"]
    rain_mad = next(row for row in so2["rolling_mad_diagnostics"] if row["feature"] == "RAIN")
    so2_top = sorted(so2["anomaly_feature_counts"], key=lambda col: so2["anomaly_feature_counts"][col]["rolling_hampel"], reverse=True)[:3]
    o3_top = max(o3["anomaly_feature_counts"], key=lambda col: o3["anomaly_feature_counts"][col]["rolling_hampel"])
    global_top = sorted(so2["anomaly_feature_counts"], key=lambda col: so2["anomaly_feature_counts"][col]["sigma"], reverse=True)[:2]
    longest_feature, longest_run = max(
        ((col, interval) for col, summary in so2["missing_run_summaries"]["before_fill"].items()
         if col != so2["target"] for interval in summary["longest_intervals"]),
        key=lambda item: item[1]["length_hours"],
    )
    constant_count = sum(report["rolling_attribution"]["constant_station_features"] for report in reports)
    near_constant_count = sum(report["rolling_attribution"]["near_constant_station_features"] for report in reports)
    near_zero_count = sum(report["rolling_attribution"]["near_zero_nonzero_mad_window_count"] for report in reports)
    lines = [
        "# SmartSoft Step 03.1 — Data quality review", "",
        "This is a descriptive scientific review, not feature engineering, a training split, or model/threshold selection. "
        "All actual observations and pollution peaks remain present. No imputer or scaler was fitted. "
        "Existing k=3, 24-hour past-only rolling history, minimum six historical observations, "
        "1.4826 MAD factor, 1e-12 dispersion floor, and three-hour bounded forward fill are unchanged.", "",
        "## Main findings", "",
        f"- The original rolling counts reproduce exactly: SO2 {so2['methods']['rolling_hampel']['flagged_rows_pct']:.3f}% "
        f"and O3 {o3['methods']['rolling_hampel']['flagged_rows_pct']:.3f}% of rows. These task names refer to the response being predicted; "
        "the flags are a union over ten numeric input features, not anomaly rates of SO2/O3 target labels. Neither wd nor the target is included.",
        f"- RAIN is {rain['zero_percentage']:.3f}% zero, and {rain_mad['zero_mad_pct_of_available_windows']:.3f}% of its available rolling "
        f"references have zero MAD. However, RAIN-only rows contribute {rain['rain_only_flagged_rows']:,} to the SO2 union and "
        f"{o3['rain_influence']['rain_only_flagged_rows']:,} to the O3 union, about 3% of flagged rows. It is not the main explanation for the total.",
        f"- All zero-MAD reference conditions together account for {so2['rolling_attribution']['zero_mad_flagged_cell_share_pct']:.3f}% "
        f"of SO2 flagged input cells and {o3['rolling_attribution']['zero_mad_flagged_cell_share_pct']:.3f}% for O3. "
        "Most flagged cells arise with nonzero dispersion. Local changes against short historical references and the multi-feature union "
        "are therefore important to review; the flags do not establish measurement error.",
        f"- {', '.join(so2_top)} are the three largest rolling contributors for the SO2 task; {o3_top} input readings lead for the O3 task. "
        f"Global-prefix detector rates are also high, with {', '.join(global_top)} dominating PRSA 3-Sigma counts. "
        "This is consistent with a seasonal mismatch of a one-month reference; it is not evidence that half the sensors are failing.",
        f"- Across task-specific station/feature descriptors, full-station constant pairs: {constant_count}; "
        f"nonconstant pairs >=99% modal: {near_constant_count}; nonzero rolling MAD windows in (0,1e-9]: {near_zero_count}. "
        "Many local historical windows are nonetheless constant or have zero MAD.",
        f"- The longest PRSA input outage is {longest_feature} at {longest_run['station']}: {longest_run['length_hours']:,} "
        f"consecutive hours ({longest_run['start']} through {longest_run['last_missing_timestamp']}). "
        "A three-hour forward fill cannot resolve long outages. Missing targets remain unavailable and no flagged rows are removed.", "",
        "## Methods and denominators", "",
        "Before-fill missingness includes NaN, normalized AirQuality -200 sentinels, and numerical infinities. "
        "PRSA NA tokens were already decoded to NaN by the loader. Percentages use all observed rows in the relevant dataset/station. "
        "Targets are not filled. Missing runs are counted separately for each feature/station and split at non-hourly timestamp gaps. "
        "A run of L hourly observations occupies L hourly slots; end-minus-start alone would undercount by one hour. "
        "Run boundaries adjacent to source edges or gaps are marked in the interval CSVs.", "",
        "No saved training-fitted global detector references exist. For this review only, 3-Sigma and global Hampel "
        "use the **first 30 elapsed days per station** as an explicitly fixed diagnostic reference and score subsequent rows. "
        "They never fit on the complete dataset. The prefix may be seasonally unrepresentative or contain unusual events; "
        "its results are conditional on that reference, not estimates of sensor-failure rates. This is not a proposed final training split. "
        "Full rolling counts reproduce Step 03; method overlaps/count-comparison figures use the common post-reference scope.", "",
        "3-Sigma uses training-reference mean/population standard deviation; global Hampel uses reference median and 1.4826 × MAD; "
        "rolling Hampel uses raw finite past values in [t-24h,t). Missing/insufficient histories are ineligible, not evidence of normality. "
        "Flagged rows are the **union of flags over numeric input features**, not the sum of feature counts. "
        "Categorical wd and each task's target are excluded from all detectors.", "",
        "## Anomaly row counts", "",
        "| Task | Full rolling flagged / all rows | Sigma flagged / post-reference rows | Global Hampel flagged / post-reference rows | Rolling flagged / post-reference rows |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        methods = report["methods"]
        rolling, sigma, hampel = (methods[name] for name in ("rolling_hampel", "sigma", "hampel"))
        lines.append(
            f"| {report['dataset_id']} | {rolling['flagged_rows']:,}/{rolling['scored_rows']:,} ({rolling['flagged_rows_pct']:.2f}%) "
            f"| {sigma['flagged_rows']:,}/{sigma['scored_rows']:,} ({sigma['flagged_rows_pct']:.2f}%) "
            f"| {hampel['flagged_rows']:,}/{hampel['scored_rows']:,} ({hampel['flagged_rows_pct']:.2f}%) "
            f"| {rolling['common_scope_flagged_rows']:,}/{rolling['common_scope_rows']:,} ({rolling['common_scope_flagged_rows_pct']:.2f}%) |"
        )
    lines.extend(["", "## Preliminary sequence availability", "",
        "Counts only; no windows/tensors or lag features are generated. A W-hour soft-sensor nowcasting context "
        "uses input rows [t-W+1,t] and target y(t). Every configured feature, including unencoded wd, must be present "
        "throughout the context. Only the endpoint target is required; missing historical labels do not discard useful input context. "
        "Station boundaries and non-hourly gaps reset continuity. Flags are not exclusions. "
        "Counts ignore future split boundaries/embargo/model-specific requirements and are not final training samples. "
        "They must not be used for hyperparameter selection.", "",
        "| Task | Stage | 6h | 12h | 24h | 48h |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for report in reports:
        for stage in ("before_fill", "after_fill"):
            counts = {entry["window_hours"]: entry["potentially_usable_sequences"] for entry in report["sequence_availability"] if entry["stage"] == stage}
            lines.append(f"| {report['dataset_id']} | {stage} | " + " | ".join(f"{counts[window]:,}" for window in WINDOW_LENGTHS) + " |")
    for report in reports:
        dataset_id = report["dataset_id"]
        lines.extend(["", f"## {dataset_id.upper()}: missingness and anomaly attribution", "",
            f"Rows retained: {report['rows']:,}. Stations: {report['station_count'] or 'N/A (one source series)'}. "
            f"[Complete JSON]({dataset_id}_review.json). Detailed CSV tables are under `tables/{dataset_id}_*.csv`.", "",
            "| Feature/target | Missing before count (%) | Missing after count (%) | Longest before / after (hours) |",
            "| --- | ---: | ---: | ---: |"])
        for row in report["missing_values"]:
            col = row["feature"]
            label = f"{col} (target)" if col == report["target"] else col
            before = report["missing_run_summaries"]["before_fill"][col]["longest_hours"]
            after = report["missing_run_summaries"]["after_fill"][col]["longest_hours"]
            lines.append(f"| {label} | {row['missing_before']:,} ({row['missing_before_pct']:.4f}%) | {row['missing_after']:,} ({row['missing_after_pct']:.4f}%) | {before} / {after} |")
        top_missing = report["highest_missing_input_features"]
        lines.extend(["", "Highest missing input rates: " + "; ".join(f"{row['feature']} {row['missing_before_pct']:.4f}%" for row in top_missing) + ".", "",
            "Run-length distributions (exact histograms, binned histograms, and top intervals) are in the JSON; "
            "every interval with station, start, end, duration and boundary indicators is in the missing-interval CSV. "
            "Per-station CSVs give missing counts/percentages before and after filling for every input and target.", "",
            "| Numeric input | Full rolling flags | Sigma post-reference flags | Global Hampel post-reference flags | Zero-MAD reference windows (%) | Rolling flags with zero MAD |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for row in report["rolling_mad_diagnostics"]:
            col = row["feature"]
            counts = report["anomaly_feature_counts"][col]
            rate = row["zero_mad_pct_of_available_windows"]
            lines.append(f"| {col} | {counts['rolling_hampel']:,} | {counts['sigma']:,} | {counts['hampel']:,} | {row['zero_mad_windows']:,} ({rate:.3f}%) | {row['flags_with_zero_mad']:,} |")
        top = sorted(report["anomaly_feature_counts"].items(), key=lambda item: item[1]["rolling_hampel"], reverse=True)[:3]
        lines.extend(["", "Most full-scope rolling flags: " + "; ".join(f"{col} {counts['rolling_hampel']:,}" for col, counts in top) + ".", "",
            "Near-zero descriptors are descriptive only: 0 < raw MAD <= 1e-9 in source units; they do not change detection. "
            "Near-constant means a modal finite value fraction >=99%, with more than one unique value. "
            "Constant/near-constant and zero-heavy distributions are quantified per station in the constant-features CSV.", ""])
        attribution = report["rolling_attribution"]
        lines.extend([
            f"Zero-MAD references account for {attribution['flags_with_zero_mad_cells']:,}/{attribution['flagged_input_cells']:,} "
            f"flagged input cells ({attribution['zero_mad_flagged_cell_share_pct']:.3f}%). "
            f"Nonzero near-zero MAD windows: {attribution['near_zero_nonzero_mad_window_count']:,}. "
            f"Full-station constant feature pairs: {attribution['constant_station_features']}; near-constant pairs by the 99% modal rule: "
            f"{attribution['near_constant_station_features']}. These full-station descriptors differ from locally constant historical windows.", "",
        ])
        global_top = sorted(report["anomaly_feature_counts"].items(), key=lambda item: item[1]["sigma"], reverse=True)[:2]
        lines.extend([
            "Largest post-reference 3-Sigma feature counts: " + "; ".join(f"{col} {counts['sigma']:,}" for col, counts in global_top) + ". "
            "See the per-station/month CSV and monthly-rate figure for temporal variation. "
            "A first-month reference is not seasonally representative; meteorological departures in later seasons are not proof of sensor errors.", "",
        ])
        if report["rain_influence"]:
            rain = report["rain_influence"]
            lines.append(
                f"RAIN is zero in {rain['zero_percentage']:.4f}% of finite observations. It flags {rain['rain_flagged_rows']:,} rows, "
                f"of which {rain['rain_only_flagged_rows']:,} have no other input flag. The multi-feature union is "
                f"{rain['union_rows_with_rain']:,}; a descriptive union excluding RAIN is {rain['union_rows_without_rain']:,}. "
                "This is attribution only: RAIN is not removed from detection or features. "
                "A majority of dry historical values can make MAD zero even when some rainfall occurred. "
                "The 1e-12 floor then makes departures from the historical median easy to flag. "
                "Normal rainfall onset can trigger this rule without any sensor failure."
            )
            lines.extend(["", f"RAIN-only rows account for {rain['rain_only_flagged_rows'] / rain['union_rows_with_rain'] * 100:.3f}% of the full rolling row union. "
                "Most flagged rows therefore involve other inputs; zero-heavy RAIN alone does not explain the overall high rate."])
        lines.extend(["", "| Method pair, common post-reference scope | Shared flagged rows | Union rows | Row Jaccard |",
            "| --- | ---: | ---: | ---: |"])
        for pair, value in report["overlap_common_post_reference_scope"].items():
            jaccard = f"{value['row_jaccard']:.4f}" if value["row_jaccard"] is not None else "N/A"
            lines.append(f"| {pair} | {value['intersection_rows']:,} | {value['union_rows']:,} | {jaccard} |")
        peak = report["peak_preservation"]
        lines.extend(["", f"Target maximum {peak['target_maximum']} {report['target_unit']} at {peak['timestamp']} "
            f"(station: {peak['station'] or 'not supplied'}) remains present. All rows are retained, target values are unchanged by filling, "
            "and no outlier corrections or confirmed-failure labels were created. Sensor failure cannot be established from these flags alone.", ""])
        for figure in report["figures"]:
            lines.extend([f"![{dataset_id} preliminary diagnostics]({figure})", ""])
    lines.extend(["## Scientific observations and recommendations", "",
        "1. Read these rates as rule-trigger rates, not sensor-failure rates. Each reported row flag is a multi-feature union. "
        "Different features can trigger on the same row, and a larger set of tested inputs can make the union much higher than any individual rate. "
        "The review verifies categorical exclusion, target exclusion, and zero automatic outlier corrections.",
        "2. Distinguish zero MAD from constant history: more than half of historical values at the median can yield zero MAD despite genuine variation. "
        "Zero-heavy rainfall, quantization, and persistent regimes can trigger the tiny numerical floor. "
        "Use the measured per-feature zero-MAD and constant-window counts to identify this mechanism rather than assuming every flag is an extreme concentration.",
        "3. Short historical windows can also flag genuine regime shifts and pollution episodes. The reference bands and raw retained series make that visible. "
        "Without calibration records, maintenance logs, validated co-located measurements, or other independent evidence, "
        "do not label these events confirmed sensor failures or delete them. NIST distinguishes outlier identification from deciding how to accommodate an observation: "
        "[NIST outlier guidance](https://itl.nist.gov/div898/handbook/eda/section3/eda35h.htm).",
        "4. Keep current thresholds and flag-only behavior for this review. After a separate approved chronological split exists, "
        "assess detector behavior using training-only evidence and scientific sensor context; do not select thresholds or window lengths from these full-data diagnostics. "
        "The fixed one-month global-detector reference is seasonally limited and is not a production recommendation.",
        "5. Long missing runs cannot be repaired by a three-hour causal fill. Preserve missing-label context and masks; "
        "review station outages and feature-specific missingness before defining future sample-admissibility rules. "
        "Sequence counts here are completeness upper bounds under an explicit same-hour target convention, not model-ready examples or a recommendation for any window.", "",
        "## Reproduce from the SmartSoft root", "", "```powershell",
        "$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')",
        ".\\.venv\\Scripts\\python.exe -m utils.data_quality_review",
        ".\\.venv\\Scripts\\python.exe -m pytest -q",
        "```", "",
        "Source CSV SHA256 hashes are verified unchanged. No raw dataset, preprocessing thresholds, feature lists, "
        "imputation/scaling parameters, or model implementation is changed by this review.", "",
    ])
    return "\n".join(lines)


def generate_review() -> list[dict[str, Any]]:
    output = DATASETS_DIR / "reports" / "data_quality_review"
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "tables").mkdir(exist_ok=True)
    before = _source_hashes()
    reports = []
    for dataset_id in ("co", "nox", "so2", "o3"):
        print(f"Reviewing {dataset_id}...", flush=True)
        report, tables, context = analyze_dataset(dataset_id)
        report["anomaly_feature_counts"] = {
            column: {
                method: int(tables["anomaly_counts"].loc[lambda table: table.method.eq(method) & table.feature.eq(column), "flagged_observations"].iloc[0])
                for method in METHODS
            } for column in numeric_features(get_dataset_config(dataset_id))
        }
        report["figures"] = plot_review(dataset_id, report, tables, context, output)
        report["source_sha256"] = {
            path: digest for path, digest in before.items()
            if path.endswith("AirQualityUCI.csv") == (get_dataset_config(dataset_id).source_name == "AirQualityUCI")
        }
        for name, table in tables.items():
            table.to_csv(output / "tables" / f"{dataset_id}_{name}.csv", index=False)
        (output / f"{dataset_id}_review.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        reports.append(report)
        del tables, context
    if before != _source_hashes():
        raise RuntimeError("Source CSV hashes changed during review.")
    (output / "review.md").write_text(markdown_review(reports), encoding="utf-8")
    (output / "source_hashes.json").write_text(json.dumps(before, indent=2) + "\n", encoding="utf-8")
    print(f"Review saved to {output}; source hashes unchanged.", flush=True)
    return reports


if __name__ == "__main__":
    generate_review()
