"""Bounded, offline-capable display animations, never a benchmark evaluator."""

from copy import deepcopy
import base64
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ._chart_data import aligned_models, validate_history_frame, validate_prediction_frame


def _controls(figure: go.Figure, labels: list[str], frame_ms: int) -> go.Figure:
    figure.update_layout(updatemenus=[{"type": "buttons", "buttons": [
        {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": frame_ms, "redraw": True}, "fromcurrent": True}]},
        {"label": "Pause", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}]},
    ]}], sliders=[{"steps": [{"label": label, "method": "animate", "args": [[str(index)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]} for index, label in enumerate(labels)]}])
    if figure.frames:
        figure.update_layout(figure.frames[0].layout.to_plotly_json())
        for trace, indices in zip(figure.frames[0].data, figure.frames[0].traces or range(len(figure.frames[0].data))):
            figure.data[indices].update(trace.to_plotly_json())
    return figure


def _broken_curve(frame: pd.DataFrame, column: str) -> tuple[list, list]:
    x, y = [], []
    for _, group in frame.groupby(["partition", "station"], dropna=False, sort=False):
        previous = None
        for timestamp, value in zip(group.timestamp, group[column]):
            if previous is None or timestamp - previous != pd.Timedelta(hours=1):
                x.append(None); y.append(None)
            x.append(timestamp.isoformat())
            y.append(float(value) if pd.notna(value) and np.isfinite(value) else None)
            previous = timestamp
        x.append(None); y.append(None)
    return x, y


def _prediction_animation(
    data: pd.DataFrame, *, kind: str, station: str | None = None,
    start: str | None = None, end: str | None = None, max_frames: int = 60,
    frame_stride: int = 1, visible_window_hours: int = 72, frame_ms: int = 150,
    residual_threshold: float | None = None,
) -> go.Figure:
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in (max_frames, frame_stride, visible_window_hours, frame_ms)):
        raise ValueError("Animation limits, strides, windows and speed must be positive integers.")
    frame = validate_prediction_frame(data)
    if station is not None:
        frame = frame.loc[frame.station.eq(station)]
    if frame.station.nunique(dropna=False) > 1:
        raise ValueError("Select one station; animations never connect stations.")
    if start is not None:
        frame = frame.loc[frame.timestamp.ge(pd.Timestamp(start))]
    if end is not None:
        frame = frame.loc[frame.timestamp.le(pd.Timestamp(end))]
    if frame.empty or frame.target_unit.nunique() != 1 or frame.dataset_id.nunique() != 1:
        raise ValueError("Animation needs nonempty observations from one dataset and physical unit.")
    models = list(frame.model_id.unique())
    if kind != "comparison" and len(models) != 1:
        raise ValueError("Select one model or use animate_model_comparison.")
    times = pd.DatetimeIndex(frame.timestamp.unique()).sort_values()
    sampled = times[::frame_stride][:max_frames]
    two_rows = kind in {"comparison", "supervision"}
    figure = make_subplots(rows=2 if two_rows else 1, cols=1, shared_xaxes=True)
    if kind == "residual":
        specs = [(models[0], "residual", 1, "Residual = actual - predicted")]
    else:
        specs = [(models[0], "actual", 1, "Measured / actual")]
        specs.extend((model, "predicted", 1, model) for model in models)
        if kind == "comparison":
            specs.extend((model, "residual", 2, f"Residual: {model}") for model in models)
        if kind == "supervision":
            frame = frame.copy()
            frame["output_available_numeric"] = frame.get("output_available", pd.Series(False, index=frame.index)).astype(float)
            specs.append((models[0], "output_available_numeric", 2, "Published output available (1/0)"))
    for _, _, row, label in specs:
        figure.add_trace(go.Scatter(name=label, mode="lines+markers", marker={"size":3}, connectgaps=False), row=row, col=1)
    if "anomaly_flag" in frame:
        figure.add_trace(go.Scatter(name="Suspicious/annotated anomaly", mode="markers", marker={"color": "crimson", "symbol": "x"}), row=1, col=1)
    frames = []
    unit = frame.target_unit.iloc[0]
    dataset = frame.dataset_id.iloc[0]
    for index, timestamp in enumerate(sampled):
        visible = frame.loc[frame.timestamp.le(timestamp) & frame.timestamp.ge(timestamp - pd.Timedelta(hours=visible_window_hours))]
        traces = []
        for model, column, _, _ in specs:
            x, y = _broken_curve(visible.loc[visible.model_id.eq(model)], column)
            traces.append(go.Scatter(x=x, y=y))
        if "anomaly_flag" in frame:
            flagged = visible.loc[visible.anomaly_flag.fillna(False)]
            value = "residual" if kind == "residual" else "actual"
            traces.append(go.Scatter(x=flagged.timestamp.astype(str).tolist(), y=flagged[value].replace([np.inf, -np.inf], np.nan).tolist()))
        current = visible.loc[visible.timestamp.eq(timestamp)].iloc[0]
        details = f"actual={current.actual:.4g}, predicted={current.predicted:.4g}, residual={current.residual:.4g} {unit}"
        if kind == "supervision":
            details += f"; status={current.get('sensor_status','not supplied')}; source={current.get('output_source','not supplied')}; inputs={current.get('inputs_available','not supplied')}; estimate={current.get('estimate_available','not supplied')}; output={current.get('output_available',False)}"
        frames.append(go.Frame(name=str(index), data=traces, traces=list(range(len(traces))), layout={
            "title": {"text": f"{dataset} — {', '.join(models)} — station={station or str(current.station)}<br>{timestamp}: {details}"},
            "xaxis": {"range": [(timestamp - pd.Timedelta(hours=visible_window_hours)).isoformat(), (timestamp + pd.Timedelta(hours=1)).isoformat()]},
        }))
    figure.frames = frames
    figure.update_yaxes(title_text=f"{'Residual' if kind=='residual' else 'Target'} ({unit})", row=1, col=1)
    if two_rows:
        figure.update_yaxes(title_text="Output availability (1/0)" if kind == "supervision" else f"Residual ({unit})", row=2, col=1)
    if kind == "residual":
        figure.add_hline(y=0, line_dash="dash")
        if residual_threshold is not None:
            if not np.isfinite(residual_threshold) or residual_threshold <= 0:
                raise ValueError("Configured residual threshold must be finite and positive.")
            figure.add_hline(y=residual_threshold, line_color="crimson")
            figure.add_hline(y=-residual_threshold, line_color="crimson")
    if kind == "supervision" and "fault_mask" in frame:
        # Ground-truth display annotations only; never used to derive detector status.
        mask = frame.loc[frame.model_id.eq(models[0])].fault_mask.fillna(False).to_numpy(dtype=bool)
        base = frame.loc[frame.model_id.eq(models[0])].timestamp.reset_index(drop=True)
        starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
        stops = np.flatnonzero(mask & ~np.r_[mask[1:], False])
        for first, last in zip(starts, stops):
            figure.add_vrect(x0=base.iloc[first], x1=base.iloc[last] + pd.Timedelta(hours=1), fillcolor="crimson", opacity=.1, line_width=0, annotation_text="Injected ground-truth fault")
    figure.update_layout(meta={"display_only": True, "source_rows": len(frame), "source_timestamps": len(times),
        "display_frames": len(sampled), "frame_stride": frame_stride, "frame_limit": max_frames,
        "display_subsampling_not_evaluation": True, "kind": kind})
    return _controls(figure, [timestamp.isoformat() for timestamp in sampled], frame_ms)


def animate_predictions(data: pd.DataFrame, **kwargs: Any) -> go.Figure:
    return _prediction_animation(data, kind="prediction", **kwargs)


def animate_residuals(data: pd.DataFrame, **kwargs: Any) -> go.Figure:
    return _prediction_animation(data, kind="residual", **kwargs)


def animate_supervision(data: pd.DataFrame, **kwargs: Any) -> go.Figure:
    return _prediction_animation(data, kind="supervision", **kwargs)


def animate_model_comparison(frames: dict[str, pd.DataFrame], **kwargs: Any) -> go.Figure:
    aligned = aligned_models(frames)
    return _prediction_animation(pd.concat(aligned.values(), ignore_index=True), kind="comparison", **kwargs)


def animate_training_history(history: pd.DataFrame, *, dataset_id: str, model_id: str, max_frames: int = 60,
                             frame_stride: int = 1, frame_ms: int = 150, early_stopping_epoch: int | None = None) -> go.Figure:
    frame = validate_history_frame(history)
    if max_frames < 1 or frame_stride < 1 or frame_ms < 1 or frame.empty:
        raise ValueError("Recorded history and positive frame controls are required.")
    if early_stopping_epoch is not None and early_stopping_epoch not in set(frame.epoch):
        raise ValueError("Early stopping must reference a recorded epoch.")
    figure = go.Figure([go.Scatter(name="Recorded training loss",mode='lines+markers'), go.Scatter(name="Recorded validation loss",mode='lines+markers'),
                       go.Scatter(name='Best observed validation epoch',mode='markers',marker={'symbol':'diamond','size':10})])
    indices = list(range(0, len(frame), frame_stride))[:max_frames]
    frames = []
    for index, end in enumerate(indices):
        observed = frame.iloc[:end + 1]
        best = observed.loc[observed.validation_loss.idxmin()] if observed.validation_loss.notna().any() else None
        detail = f"epoch={observed.epoch.iloc[-1]}, train={observed.train_loss.iloc[-1]:.4g}, validation={observed.validation_loss.iloc[-1]:.4g}"
        if best is not None:
            detail += f", best observed validation={best.validation_loss:.4g} at epoch {best.epoch}"
        frames.append(go.Frame(name=str(index), data=[go.Scatter(x=observed.epoch, y=observed.train_loss), go.Scatter(x=observed.epoch, y=observed.validation_loss),
            go.Scatter(x=[best.epoch] if best is not None else [],y=[best.validation_loss] if best is not None else [])], traces=[0,1,2], layout={"title":{"text":f"{dataset_id} — {model_id}<br>{detail}"}}))
    figure.frames = frames
    figure.update_layout(xaxis_title="Recorded epoch (no invented intermediate values)", yaxis_title="Recorded loss",
        meta={"display_only":True,"display_frames":len(indices),"source_epochs":len(frame),"kind":"training"})
    if early_stopping_epoch is not None:
        figure.add_vline(x=early_stopping_epoch, line_dash="dash", annotation_text="Recorded early stop")
    return _controls(figure, [str(frame.epoch.iloc[index]) for index in indices], frame_ms)


def export_html(figure: go.Figure, path: str | Path, *, standalone: bool = True) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(destination, include_plotlyjs=True if standalone else "directory", auto_play=False)
    return destination


def _matplotlib_renderer(figure: go.Figure, max_frames: int):
    from .visualization import _plt
    plt = _plt()
    rows = 2 if getattr(figure.layout, "yaxis2", None) is not None else 1
    fig, axes = plt.subplots(rows, 1, figsize=(10, 3.5 * rows), squeeze=False, layout="constrained")
    frames = list(figure.frames[:max_frames]) or [None]

    def draw(index: int):
        for axis in axes.flat:
            axis.clear()
        traces = [deepcopy(trace.to_plotly_json()) for trace in figure.data]
        current = frames[index]
        if current is not None:
            for patch, target in zip(current.data, current.traces or range(len(current.data))):
                traces[target].update(patch.to_plotly_json())
        for trace in traces:
            axis = axes[1 if trace.get("yaxis") == "y2" and rows > 1 else 0, 0]
            def decode(value):
                if isinstance(value, dict) and "bdata" in value:
                    return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
                return value
            x, y = decode(trace.get("x", [])), decode(trace.get("y", []))
            if not len(x) or not len(y):
                continue
            if any(isinstance(value, str) for value in x if value is not None):
                x = pd.to_datetime(x, errors="coerce").to_numpy()
            axis.plot(x, y, label=trace.get("name", "series"), lw=1, marker='o', markersize=2.5)
        for row, axis in enumerate(axes[:,0]):
            label = getattr(figure.layout, "yaxis2" if row else "yaxis", None)
            axis.set_ylabel(label.title.text if label and label.title else "Value")
            axis.set_xlabel("Timestamp / recorded epoch")
            axis.tick_params(axis="x", rotation=20)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=7)
        title = current.layout.title.text if current is not None and current.layout.title.text else figure.layout.title.text
        fig.suptitle((title or "Display-only animation preview").replace("<br>", "\n"), fontsize=9)
        return axes.flat
    return fig, frames, draw


def export_preview(figure: go.Figure, path: str | Path) -> Path:
    from .visualization import _save
    fig, _, draw = _matplotlib_renderer(figure, 1)
    draw(0)
    return _save(fig, path)


def export_gif(figure: go.Figure, path: str | Path, *, max_frames: int = 20, fps: int = 4) -> Path:
    from matplotlib.animation import FuncAnimation, PillowWriter
    from .visualization import _plt
    if max_frames < 1 or fps < 1:
        raise ValueError("GIF controls must be positive.")
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    fig, frames, draw = _matplotlib_renderer(figure, max_frames)
    animation = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    animation.save(destination, writer=PillowWriter(fps=fps), dpi=75)
    _plt().close(fig)
    return destination


def export_mp4(figure: go.Figure, path: str | Path, *, max_frames: int = 20, fps: int = 4) -> Path:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("Optional MP4 export needs an existing ffmpeg installation; HTML/GIF remain available.")
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    from .visualization import _plt
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    fig, frames, draw = _matplotlib_renderer(figure, max_frames)
    animation = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    animation.save(destination, writer=FFMpegWriter(fps=fps), dpi=75)
    _plt().close(fig)
    return destination
