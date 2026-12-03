"""Controlled validation replays using the shared supervisor and fault simulator."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from utils.animations import animate_supervision, export_gif, export_html
from utils.fault_simulation import inject_fault
from utils.supervision import SensorSupervisor, SupervisionConfig, calibrate_residual_reference, evaluate_fault_events
from utils.visualization import _plt, _save
from validate import artifact

FAULT_TYPES = ("spike", "offset", "drift", "frozen", "missing", "disconnection")


def validation_intervals(predictions):
    """Select one contiguous station segment by timestamps, without scoring it."""
    validation = predictions.loc[predictions.partition.eq("validation")]
    candidates = []
    for station, rows in validation.groupby("station", dropna=False):
        calibration, replay = rows.iloc[:24], rows.iloc[24:]
        groups = replay.timestamp.diff().ne(pd.Timedelta(hours=1)).cumsum()
        candidates.extend((part.timestamp.iloc[0], str(station), calibration, part)
                          for _, part in replay.groupby(groups) if len(part) >= 23)
    if not candidates:
        raise ValueError("A contiguous 23-hour validation replay after 24 calibration samples is required.")
    _, _, calibration, replay = min(candidates, key=lambda item: item[:2])
    return calibration.copy(), replay.iloc[:23].reset_index(drop=True)


def replay_fault(source, config, fault_type, scale):
    station = source.station.iloc[0]
    station = None if pd.isna(station) else station
    injection = inject_fault(source, column="actual", fault_type=fault_type, station=station,
                             start=source.timestamp.iloc[6], duration_hours=1 if fault_type == "spike" else 10,
                             magnitude=6 * scale if fault_type == "spike" else 4 * scale)
    supervisor = SensorSupervisor(config)
    records = []
    for i, row in injection.modified.iterrows():
        state = supervisor.update(
            timestamp=row.timestamp, station=station or "single_series",
            measured_value=row.actual, predicted_value=row.predicted,
            inputs_available=bool(row.prediction_available), estimate_trusted=row.predicted >= 0,
            measurement_received=bool(injection.measurement_received.iloc[i]),
        )
        records.append(state)
    states = pd.DataFrame(records)
    trace = injection.modified.assign(
        reference_actual=injection.original.actual, residual=injection.modified.actual - source.predicted,
        fault_mask=injection.fault_mask, anomaly_flag=states.alarm,
        measurement_received=injection.measurement_received,
    )
    for column in ("sensor_status", "output_available", "output_value", "output_source",
                   "inputs_available", "estimate_available", "cusum_positive", "cusum_negative",
                   "residual_monitoring_available"):
        trace[column] = states[column]
    trace["monitored_residual"] = states.residual
    trace["evidence"] = states.fault_type.map(", ".join)
    evaluation = evaluate_fault_events(trace.timestamp, trace.fault_mask, trace.anomaly_flag,
                                       output_available=trace.output_available,
                                       soft_sensor_available=trace.estimate_available)
    return trace, {"event": injection.event, "evaluation": evaluation,
                   "fault_hours_with_soft_output": int((trace.fault_mask & trace.output_source.eq("soft_sensor")).sum())}


def plot_trace(trace, destination, gas, kind):
    plt = _plt()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(13, 8), layout="constrained")
    for column, label in (("reference_actual", "Reference"), ("actual", "Injected physical"),
                          ("predicted", "Model"), ("output_value", "Published output")):
        axes[0].plot(trace.timestamp, trace[column], label=label, alpha=.8)
    axes[0].set_ylabel(trace.target_unit.iloc[0])
    axes[0].legend(ncol=4)
    for column, label in (("cusum_positive", "CUSUM +"), ("cusum_negative", "CUSUM −")):
        axes[1].plot(trace.timestamp, trace[column], label=label)
    axes[1].legend()
    axes[2].step(trace.timestamp, trace.sensor_status, where="post")
    axes[2].tick_params(axis="x", labelrotation=20)
    active = trace.loc[trace.fault_mask, "timestamp"]
    for axis in axes:
        axis.axvspan(active.min(), active.max() + pd.Timedelta(hours=1), alpha=.15, color="orange")
    fig.suptitle(f"{gas.upper()} {kind}: controlled validation fault injection")
    _save(fig, destination)


def save_experiments(run, predictions):
    if "fault_experiments" in run.manifest["artifact_paths"]:
        return
    calibration, source = validation_intervals(predictions)
    reference = calibrate_residual_reference(calibration.residual, partition="calibration")
    scale = reference["reference_std"]
    config = SupervisionConfig(reference_mean=reference["reference_mean"], reference_std=scale,
                               reference_scope="calibration", cusum_k=.5, cusum_h=5,
                               residual_threshold=3 * scale, spike_threshold=4 * scale,
                               frozen_observations=6, drift_threshold_per_hour=scale,
                               persistence_observations=2)
    results = {}
    gas = run.manifest["dataset_id"]
    for kind in FAULT_TYPES:
        trace, results[kind] = replay_fault(source, config, kind, scale)
        prefix = f"supervision_{kind}"
        artifact(run, prefix + "_trace", f"supervision/{kind}.csv",
                 lambda path: trace.to_csv(path, index=False))
        artifact(run, prefix + "_plot", f"supervision/{kind}.png",
                 lambda path: plot_trace(trace, path, gas, kind))
        figure = animate_supervision(trace, max_frames=48)
        artifact(run, prefix + "_animation", f"supervision/{kind}.html",
                 lambda path: export_html(figure, path))
        if kind == "disconnection":
            artifact(run, prefix + "_gif", "supervision/disconnection.gif",
                     lambda path: export_gif(figure, path, max_frames=12))
    run.save_json("fault_experiments", "supervision/experiments.json", {
        "scope": "Controlled injected analyzer faults on real validation rows and archived model estimates.",
        "calibration": reference,
        "calibration_start": calibration.timestamp.iloc[0].isoformat(),
        "calibration_end": calibration.timestamp.iloc[-1].isoformat(),
        "replay_start": source.timestamp.iloc[0].isoformat(),
        "replay_end": source.timestamp.iloc[-1].isoformat(),
        "configuration": asdict(config),
        "faults": results,
    })
