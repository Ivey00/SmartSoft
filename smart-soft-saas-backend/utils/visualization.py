"""Scientific Matplotlib diagnostics; callers supply measured/recorded results."""

import os
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats
from .config import PROJECT_ROOT
from ._chart_data import validate_prediction_frame, segmented_groups, chart_ready_data


def _plt():
    os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / ".cache" / "matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig: Any, path: str | Path, *, svg: bool = False) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=135)
    if svg:
        fig.savefig(destination.with_suffix(".svg"))
    _plt().close(fig)
    return destination


def _context(frame: pd.DataFrame) -> str:
    return f"dataset={','.join(frame.dataset_id.unique())}; model={','.join(frame.model_id.unique())}; station={','.join(str(x) for x in frame.station.unique())}"


def plot_training_history(history: pd.DataFrame, path: str | Path, *, dataset_id: str, model_id: str,
                          early_stopping_epoch: int | None = None, figsize: tuple = (13, 8), svg: bool = False) -> Path:
    from ._chart_data import validate_history_frame
    history = validate_history_frame(history)
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained")
    axes[0, 0].plot(history.epoch, history.train_loss, label="Recorded training loss")
    axes[0, 1].plot(history.epoch, history.validation_loss, label="Recorded validation loss", color="tab:orange")
    axes[1, 0].plot(history.epoch, history.train_loss, label="Training")
    axes[1, 0].plot(history.epoch, history.validation_loss, label="Validation")
    if history.validation_loss.notna().any():
        best = history.loc[history.validation_loss.idxmin(), "epoch"]
        for axis in axes.flat:
            axis.axvline(best, color="tab:green", ls="--", label=f"Best recorded validation epoch {best}")
    if early_stopping_epoch is not None:
        if early_stopping_epoch not in set(history.epoch):
            raise ValueError("Early-stopping epoch must be a recorded epoch.")
        axes[1, 0].axvline(early_stopping_epoch, color="crimson", ls=":", label="Recorded early stop")
    if "learning_rate" in history:
        axes[1, 1].plot(history.epoch, history.learning_rate, label="Recorded learning rate")
    else:
        axes[1, 1].text(.2, .5, "Learning rate not recorded", transform=axes[1, 1].transAxes)
    for axis in axes.flat:
        axis.set_xlabel("Recorded epoch")
        axis.set_ylabel("Loss" if axis is not axes[1, 1] else "Learning rate")
        axis.legend(fontsize=8)
    fig.suptitle(f"{dataset_id} — {model_id}: recorded training diagnostics")
    return _save(fig, path, svg=svg)


def plot_regression_evaluation(data: pd.DataFrame, path: str | Path, *, figsize: tuple = (16, 11), svg: bool = False) -> Path:
    frame = validate_prediction_frame(data)
    if frame.target_unit.nunique() != 1:
        raise ValueError("A scientific error figure must use one physical unit.")
    unit = frame.target_unit.iloc[0]
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=figsize, layout="constrained")
    for i, group in enumerate(segmented_groups(frame, ["actual", "predicted", "residual"])):
        clean = group.replace([np.inf, -np.inf], np.nan)
        label = f"{group.model_id.iloc[0]}/{group.station.iloc[0]}"
        axes[0, 0].plot(clean.timestamp, clean.actual, color="black", lw=1, label=f"Actual {label}" if i < 4 else None)
        axes[0, 0].plot(clean.timestamp, clean.predicted, lw=1, label=f"Predicted {label}" if i < 4 else None)
        axes[0, 2].plot(clean.timestamp, clean.residual, lw=1)
        axes[1, 2].plot(clean.timestamp, clean.absolute_error, lw=1)
    finite = np.isfinite(frame.actual) & np.isfinite(frame.predicted)
    actual, predicted, residual = frame.loc[finite, "actual"], frame.loc[finite, "predicted"], frame.loc[finite, "residual"]
    axes[0, 1].scatter(actual, predicted, s=10, alpha=.5, label="Aligned finite pairs")
    if len(actual):
        lower, upper = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        axes[0, 1].plot([lower, upper], [lower, upper], "--", label="Ideal prediction")
    axes[1, 0].hist(residual, bins=min(30, max(1, len(residual))), label="Residual distribution")
    if len(residual) >= 3:
        (theoretical, observed), (slope, intercept, _) = stats.probplot(residual)
        axes[1, 1].scatter(theoretical, observed, s=8, label="Residual quantiles")
        axes[1, 1].plot(theoretical, slope * theoretical + intercept, "--", label="Normal reference")
    axes[0, 0].set(title="Actual versus predicted", xlabel="Timestamp", ylabel=f"Target ({unit})")
    axes[0, 1].set(title="Prediction scatter", xlabel=f"Actual ({unit})", ylabel=f"Predicted ({unit})")
    axes[0, 2].set(title="Residual = actual - predicted", xlabel="Timestamp", ylabel=f"Residual ({unit})")
    axes[0, 2].axhline(0, color="0.5", lw=.7)
    axes[1, 0].set(title="Residual histogram", xlabel=f"Residual ({unit})", ylabel="Samples")
    axes[1, 1].set(title="Residual distribution (normal Q-Q)", xlabel="Theoretical standard-normal quantile", ylabel=f"Residual quantile ({unit})")
    axes[1, 2].set(title="Absolute error evolution", xlabel="Timestamp", ylabel=f"Absolute error ({unit})")
    for axis in axes.flat:
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7)
    for axis in (axes[0, 0], axes[0, 2], axes[1, 2]):
        axis.tick_params(axis="x", rotation=20)
    fig.suptitle(f"{_context(frame)}\nFinite plotted error pairs: {int(finite.sum())}/{len(frame)}; no evaluation performed on display subsampling")
    return _save(fig, path, svg=svg)


def plot_station_errors(data: pd.DataFrame, path: str | Path, *, figsize: tuple = (13, 5)) -> Path:
    frame = validate_prediction_frame(data)
    if frame.target_unit.nunique() != 1:
        raise ValueError("Station errors require one unit.")
    groups = [(str(station), group.loc[np.isfinite(group.residual), "residual"]) for station, group in frame.groupby("station", dropna=False)]
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    axes[0].boxplot([values.to_numpy() for _, values in groups], tick_labels=[name for name, _ in groups])
    axes[0].set(title="Residual distribution by station", ylabel=f"Residual ({frame.target_unit.iloc[0]})")
    positions = np.arange(len(groups))
    axes[1].bar(positions - .2, [values.abs().mean() for _, values in groups], .4, label="MAE")
    axes[1].bar(positions + .2, [np.sqrt((values**2).mean()) for _, values in groups], .4, label="RMSE")
    axes[1].set_xticks(positions, [name for name, _ in groups])
    axes[1].set(title="Station performance; finite pairs only", ylabel=f"Physical error ({frame.target_unit.iloc[0]})")
    axes[1].legend()
    fig.suptitle(_context(frame))
    return _save(fig, path)


def plot_feature_correlation(features: pd.DataFrame, path: str | Path, *, dataset_id: str, figsize: tuple = (10, 8)) -> Path:
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise TypeError("Pass the explicit numeric feature schema, excluding target and metadata.")
    correlation = features.corr()
    plt = _plt()
    fig, axis = plt.subplots(figsize=figsize, layout="constrained")
    image = axis.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(np.arange(len(correlation)), correlation.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(correlation)), correlation.columns)
    fig.colorbar(image, ax=axis, label="Pearson input correlation (unitless)")
    axis.set_title(f"{dataset_id}: input correlation; descriptive only, not feature selection")
    return _save(fig, path)


def plot_metric_comparison(evaluations: dict, path: str | Path, *, metrics: tuple = ("mae", "rmse", "r2", "nrmse")) -> Path:
    identities = {(value["dataset_id"], value["target_unit"], value["sample_alignment_sha256"], value["actual_values_sha256"]) for value in evaluations.values()}
    if len(identities) != 1 or next(iter(identities))[2] is None:
        raise ValueError("Metric comparisons require identical sample identities, actuals, dataset and units.")
    if 'nrmse' in metrics and len({str(value['normalization']) for value in evaluations.values()})!=1:
        raise ValueError('NRMSE chart denominators must match.')
    plt = _plt()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 5), layout="constrained", squeeze=False)
    for axis, metric in zip(axes[0], metrics):
        values = [result["metrics"][metric] for result in evaluations.values()]
        axis.bar(list(evaluations), [np.nan if value is None else value for value in values])
        axis.set_title(metric)
        axis.set_ylabel(next(iter(identities))[1] if metric in {"mae", "rmse", "mean_bias_error"} else "Unitless")
        axis.tick_params(axis="x", rotation=30)
    fig.suptitle(f"{next(iter(identities))[0]}: model/metric comparison on identical samples")
    return _save(fig, path)


def plot_model_time_series(frames: dict[str, pd.DataFrame], path: str | Path) -> Path:
    from ._chart_data import aligned_models
    aligned=aligned_models(frames)
    first=next(iter(aligned.values()))
    if first.target_unit.nunique()!=1 or first.dataset_id.nunique()!=1:
        raise ValueError('Compare one dataset/physical unit per scientific time-series figure.')
    plt=_plt(); fig,axes=plt.subplots(2,1,figsize=(14,8),layout='constrained',sharex=True)
    for i,group in enumerate(segmented_groups(first,['actual'])):
        axes[0].plot(group.timestamp,group.actual,color='black',label='Actual' if i==0 else None)
    for name,frame in aligned.items():
        for i,group in enumerate(segmented_groups(frame,['predicted','residual'])):
            axes[0].plot(group.timestamp,group.predicted,label=name if i==0 else None)
            axes[1].plot(group.timestamp,group.residual,label=name if i==0 else None)
    unit=first.target_unit.iloc[0]
    axes[0].set_ylabel(f'Target ({unit})'); axes[1].set_ylabel(f'Residual actual-predicted ({unit})')
    axes[1].set_xlabel('Timestamp'); axes[1].axhline(0,color='0.5',lw=.7)
    for axis in axes: axis.legend(fontsize=8)
    fig.suptitle(f'{first.dataset_id.iloc[0]}: aligned model comparison, separate station/gap segments')
    return _save(fig,path)


def plot_sensor_quality(data: pd.DataFrame, path: str | Path, *, measurement: str, dataset_id: str, target_unit: str, station: str | None = None) -> Path:
    frame = data.loc[data.station.eq(station)] if station is not None and "station" in data else data
    if "station" in frame and frame.station.nunique() > 1:
        raise ValueError("Select one station for sensor-quality time series.")
    if not frame.timestamp.is_monotonic_increasing:
        raise ValueError("Sensor observations must be chronological.")
    plt = _plt()
    fig, axis = plt.subplots(figsize=(14, 4), layout="constrained")
    for _, group in frame.groupby(frame.timestamp.diff().ne(pd.Timedelta(hours=1)).cumsum()):
        axis.plot(group.timestamp, group[measurement], color="tab:blue")
    missing = ~np.isfinite(frame[measurement])
    for timestamp in frame.loc[missing, "timestamp"]:
        axis.axvspan(timestamp, timestamp + pd.Timedelta(hours=1), color="0.5", alpha=.15)
    if "anomaly_flag" in frame:
        flagged = frame.loc[frame.anomaly_flag.fillna(False)]
        axis.scatter(flagged.timestamp, flagged[measurement], color="crimson", label="Suspicious flag; not confirmed failure")
        axis.legend()
    axis.set(title=f"{dataset_id}: {measurement}, station={station}; gray=missing interval", xlabel="Timestamp", ylabel=f"Measurement ({target_unit})")
    return _save(fig, path)


def plot_chronological_split(data: pd.DataFrame, boundaries: dict, path: str | Path, *, dataset_id: str) -> Path:
    plt = _plt()
    fig, axis = plt.subplots(figsize=(13, 3), layout="constrained")
    for name, color in zip(("train", "validation", "test"), ("tab:blue", "tab:orange", "tab:green")):
        interval = boundaries["partitions"][name]
        axis.axvspan(pd.Timestamp(interval["interval_start_inclusive"]), pd.Timestamp(interval["interval_end_exclusive"]), color=color, alpha=.4, label=name)
    axis.set(title=f"{dataset_id}: shared global chronological intervals", xlabel="Timestamp", ylabel="Partition")
    axis.legend()
    return _save(fig, path)
