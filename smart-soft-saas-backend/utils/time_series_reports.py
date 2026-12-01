"""Real-data preparation diagnostics, without fitting a predictive model."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATASETS_DIR, PROJECT_ROOT
from .data_pipeline import prepare_dataset
from .model_adapters import adapt_for_model
from .preprocessing_reports import _source_hashes


def generate_time_series_reports() -> list[dict]:
    os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / ".cache" / "matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    output = DATASETS_DIR / "reports" / "time_series"
    (output / "figures").mkdir(parents=True, exist_ok=True)
    hashes = _source_hashes()
    reports = []
    for task in ("co", "nox", "so2", "o3"):
        prepared = prepare_dataset(task, artifact_dir=output / "artifacts" / task)
        report = prepared.metadata
        report["source_sha256"] = hashes
        report["leakage_checks"] = {
            "training_precedes_validation": bool(prepared.train.sequences.endpoint_timestamps.max() < prepared.validation.sequences.endpoint_timestamps.min()),
            "validation_precedes_test": bool(prepared.validation.sequences.endpoint_timestamps.max() < prepared.test.sequences.endpoint_timestamps.min()),
            "statistical_fits": "Training only; verified by synthetic perturbation tests.",
            "partition_context": "Reset; no cross-partition history.",
        }
        for name, partition in prepared.partitions.items():
            report["partitions"][name]["adapter_shapes"] = {model: adapt_for_model(partition, model).shape for model in ("lstm", "cnn", "mlp", "linear")}
            sample = partition.sequences[0]
            report["partitions"][name]["first_sample"] = {"endpoint": str(sample.endpoint_timestamp), "station": sample.station, "original_target": sample.original_target}
        names = list(prepared.partitions)
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
        for name, color in zip(names, ("tab:blue", "tab:orange", "tab:green")):
            split = report["split"]["partitions"][name]
            axes[0, 0].axvspan(pd.Timestamp(split["interval_start_inclusive"]), pd.Timestamp(split["interval_end_exclusive"]), color=color, alpha=.35, label=name)
        axes[0, 0].set(title="Shared global chronological intervals", xlabel="Source timestamp", ylabel="Partition membership")
        axes[0, 0].legend()
        axes[0, 1].bar(names, [len(part) for part in prepared.partitions.values()])
        axes[0, 1].set(title="Valid supervised sequences (no model evaluation)", ylabel="Sequences")
        reasons = list(prepared.train.sequences.rejection_counts)
        x = np.arange(len(reasons))
        for i, name in enumerate(names):
            axes[1, 0].bar(x + (i - 1) * .25, list(prepared.partitions[name].sequences.rejection_counts.values()), .25, label=name)
        axes[1, 0].set_xticks(x, reasons, rotation=30, ha="right")
        axes[1, 0].set(title="Mutually exclusive rejection reasons", ylabel="Candidate windows")
        axes[1, 0].legend()
        train = prepared.train.sequences
        sample = train[0]
        a, b = sample.start_index, min(sample.end_index + 49, len(train.feature_array))
        times = train.timestamp_array[a:b]
        axes[1, 1].plot(times, train.feature_array[a:b, 0], label=prepared.feature_names[0])
        axes[1, 1].axvspan(train.timestamp_array[sample.start_index], sample.endpoint_timestamp, alpha=.25, label="One valid 24-hour input window")
        axes[1, 1].set(title=f"Training interval, station={sample.station or 'single series'}", ylabel="Standardized input (unitless)", xlabel="Timestamp")
        axes[1, 1].legend(fontsize=8)
        for axis in (axes[0, 0], axes[1, 1]):
            axis.tick_params(axis="x", rotation=20)
        fig.suptitle(f"{task.upper()}: default shared preparation — diagnostic only")
        fig.savefig(output / "figures" / f"{task}_sequences.png", dpi=130)
        plt.close(fig)
        station_names = list(train.per_station)
        fig, axis = plt.subplots(figsize=(13, 5), layout="constrained")
        for i, name in enumerate(names):
            counts = prepared.partitions[name].sequences.per_station
            axis.bar(np.arange(len(station_names)) + (i - 1) * .25, [counts.get(station, {}).get("valid_sequences", 0) for station in station_names], .25, label=name)
        axis.set_xticks(np.arange(len(station_names)), station_names, rotation=30, ha="right")
        axis.set(title=f"{task.upper()}: valid sequences per station and partition", ylabel="Sequences")
        axis.legend()
        fig.savefig(output / "figures" / f"{task}_stations.png", dpi=130)
        plt.close(fig)
        # Display a bounded training-only interval; every full dataset remains indexed.
        selected = [i for i in range(min(500, len(train))) if train[i].station == sample.station][:32]
        last = train[selected[-1]].end_index
        display_time = pd.to_datetime(train.timestamp_array[a:last + 1])
        figure = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Standardized input (unitless)", f"Observed target ({prepared.target_unit}); not a prediction"))
        figure.add_trace(go.Scatter(x=display_time, y=train.feature_array[a:last + 1, 0], name="Training input", line={"color": "gray"}), row=1, col=1)
        figure.add_trace(go.Scatter(name="Active input window", line={"color": "royalblue", "width": 3}), row=1, col=1)
        figure.add_trace(go.Scatter(name="Observed endpoint target", mode="markers"), row=2, col=1)
        frames = []
        for frame_index, index in enumerate(selected):
            current = train[index]
            frames.append(go.Frame(name=str(frame_index), data=[
                go.Scatter(x=pd.to_datetime(train.timestamp_array[current.start_index:current.end_index + 1]), y=current.inputs[:, 0]),
                go.Scatter(x=[pd.Timestamp(current.target_timestamp)], y=[current.original_target]),
            ], traces=[1, 2]))
        figure.frames = frames
        figure.update_layout(title=f"{task.upper()}: training-only sliding input window, horizon=0 (no model)",
            updatemenus=[{"type": "buttons", "buttons": [
                {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": 150}, "fromcurrent": True}]},
                {"label": "Pause", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0}}]},
            ]}], sliders=[{"steps": [{"label": str(train[index].endpoint_timestamp), "method": "animate", "args": [[str(i)], {"mode": "immediate", "frame": {"duration": 0}}]} for i, index in enumerate(selected)]}])
        figure.write_html(output / "figures" / f"{task}_sliding_window.html", include_plotlyjs="directory", auto_play=False)
        report["figures"] = [f"figures/{task}_sequences.png", f"figures/{task}_stations.png", f"figures/{task}_sliding_window.html"]
        (output / f"{task}_sequences.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        reports.append(report)
        print(task, {name: len(part) for name, part in prepared.partitions.items()}, flush=True)
        del prepared
    if hashes != _source_hashes():
        raise RuntimeError("Raw sources changed during time-series reports.")
    lines = ["# Shared time-series preparation", "", "Real source data; no model architectures, training, predictions, or model performance. Default 70/15/15 shared timestamps, 24-hour windows, stride=1, horizon=0, StandardScaler, no target scaling. Fitting uses training only. Every partition resets context.", "",
        "| Task | Validation starts | Test starts | Train sequences | Validation sequences | Test sequences | Features |", "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for report in reports:
        task = report["dataset_id"]
        lines.append(f"| {task} | {report['split']['validation_start']} | {report['split']['test_start']} | {report['partitions']['train']['sequences']:,} | {report['partitions']['validation']['sequences']:,} | {report['partitions']['test']['sequences']:,} | {report['feature_count']} |")
    for report in reports:
        task = report["dataset_id"]
        lines.extend(["", f"## {task.upper()}", "", f"[Full counts, memory, rejection reasons and shapes]({task}_sequences.json)", ""])
        for figure in report["figures"]:
            lines.append(f"[{Path(figure).name}]({figure})" if figure.endswith("html") else f"![{task} preparation]({figure})")
            lines.append("")
    lines.extend(["## Policies", "", "Input scalers fit complete-input training rows, including context rows without labels. Optional target scaling fits available training labels independently. Intermediate missing labels do not invalidate windows. Target and raw categorical metadata never enter model inputs. Exclusive rejections use the recorded priority; overlapping diagnostics must not be summed as unique rejected sequences.", "",
        "Lazy arrays use float32 inputs and float64 model/original targets; timestamps retain nanoseconds. Memory estimates cover stored numeric arrays and potential materialization payloads, excluding retained pandas preprocessing/engineered frames, source caches, and Python/runtime overhead. The 256 MiB materialization guard can be explicitly overridden; samples are never truncated. All adapters share indices and chronological ordering; static models flatten oldest-time-first, features-within-time.", "",
        "Trusted fitted artifacts are under `artifacts/<dataset>/`; no window arrays or model checkpoints are saved. HTMLs reuse a local Plotly JavaScript bundle for offline operation. Preparing test inputs and reporting completeness is not test model evaluation. No window choice was made from test performance.", "",
        "```powershell", "$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')", ".\\.venv\\Scripts\\python.exe -m utils.time_series_reports", ".\\.venv\\Scripts\\python.exe -m pytest -q", "```", ""])
    (output / "time_series_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return reports


if __name__ == "__main__":
    generate_time_series_reports()
