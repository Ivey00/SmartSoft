"""Read-only benchmark audit and supplemental validation, timing, and fault study."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import torch

from evaluate import load_selection, predict_partition
from inference import MLPInference
from utils.animations import animate_supervision, animate_training_history, export_html, export_gif
from utils.config import PROJECT_ROOT, TimeSeriesConfig
from utils.data_pipeline import prepare_dataset
from utils.fault_simulation import inject_fault
from utils.metrics import count_trainable_parameters, evaluate_regression, measure_execution, serialized_model_size
from utils.model_adapters import adapt_for_model
from utils.persistence import ExperimentRun, create_experiment, read_history, read_predictions
from utils.supervision import SensorSupervisor, SupervisionConfig, calibrate_residual_reference, evaluate_fault_events
from utils.visualization import plot_regression_evaluation, plot_training_history, _plt, _save


MLP = Path(__file__).resolve().parent
COMPARISON = MLP / "results" / "comparison"
FAULTS = ("spike", "offset", "drift", "frozen", "missing", "disconnection")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def final_run(gas):
    matches = list((MLP / "results" / gas).glob("*/evaluation_provenance.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one original evaluation for {gas}; found {len(matches)}.")
    return ExperimentRun(matches[0].parent)


class StudyRun(ExperimentRun):
    """Retry shared atomic manifest writes when Windows briefly holds the file open."""

    def _manifest_write(self):
        for attempt in range(5):
            try:
                return super()._manifest_write()
            except PermissionError:
                if attempt == 4:
                    raise
                sleep(.25 * (attempt + 1))


def complete(run):
    if run.manifest["status"] != "COMPLETED":
        run.set_status("COMPLETED")
    if "report" not in run.manifest["artifact_paths"]:
        run.generate_report()
    return run


def timing(model, prepared, checkpoint):
    adapter = adapt_for_model(prepared.validation, "mlp")
    tensors = [torch.from_numpy(batch.inputs) for batch in adapter.iter_batches(256)]
    single = tensors[0][:1]

    @torch.inference_mode()
    def forward(inputs):
        for values in inputs:
            model(values)

    return {
        "scope": "CPU forward pass only on prebuilt validation tensors; excludes I/O, preprocessing and supervision.",
        "threads": torch.get_num_threads(),
        "single": measure_execution(lambda: forward([single]), batch_size=1, warmup=10, repeats=100),
        "batch": measure_execution(lambda: forward(tensors[:1]), n_samples=len(tensors[0]), batch_size=256,
                                   warmup=10, repeats=100),
        "full_validation": measure_execution(lambda: forward(tensors), n_samples=len(adapter), batch_size=256,
                                             warmup=1),
        "parameters": count_trainable_parameters(model), "checkpoint_bytes": serialized_model_size(checkpoint),
    }


def supervision(run, prepared, training, validation):
    reference = calibrate_residual_reference(training.residual, partition="train")
    threshold = float((validation.residual - reference["reference_mean"]).abs().quantile(.99))
    config = SupervisionConfig(
        reference_mean=reference["reference_mean"], reference_std=reference["reference_std"],
        reference_scope="train", cusum_k=.5, cusum_h=5, residual_threshold=threshold,
        spike_threshold=threshold, frozen_observations=4, drift_threshold_per_hour=threshold / 4,
    )
    groups = []
    for _, station in validation.groupby("station", sort=True, dropna=False):
        segments = station.timestamp.diff().ne(pd.Timedelta(hours=1)).cumsum()
        groups.extend(segment for _, segment in station.groupby(segments))
    reference_rows = max(groups, key=len).head(72)
    if len(reference_rows) < 12:
        raise ValueError("Require at least 12 uninterrupted validation endpoints.")
    event_index = min(25, len(reference_rows) // 2)
    duration = min(8, (len(reference_rows) - event_index) // 2)
    partition = prepared.validation
    sequences = partition.sequences
    keys = ["station", "timestamp"] if prepared.dataset_id in {"so2", "o3"} else ["timestamp"]
    ordered = partition.preprocessing.data.sort_values(keys, kind="stable").index
    missing = partition.preprocessing.missing_mask.loc[ordered].to_numpy()
    flagged = partition.preprocessing.anomaly_mask.loc[ordered].to_numpy()
    health = [not (missing[a:b+1].any() or flagged[a:b+1].any())
              for a, b in zip(sequences.valid_start_indices[reference_rows.index],
                              sequences.valid_end_indices[reference_rows.index])]
    gas = prepared.dataset_id
    source = reference_rows.reset_index(drop=True)
    station_id = source.station.iloc[0] if pd.notna(source.station.iloc[0]) else None
    summaries = {}
    for fault in FAULTS:
        simulated = inject_fault(source, column="actual", fault_type=fault, start=source.timestamp.iloc[event_index],
                                 duration_hours=1 if fault == "spike" else duration,
                                 magnitude=5 * reference["reference_std"], station=station_id,
                                 random_seed=prepared.config.random_seed, partition="validation")
        monitor = SensorSupervisor(config)
        data = simulated.modified.copy()
        records = []
        for index, row in data.iterrows():
            state = monitor.update(timestamp=row.timestamp, station=station_id or "single_series",
                                   measured_value=row.actual, predicted_value=row.predicted,
                                   inputs_available=health[index], estimate_trusted=bool(row.predicted >= 0),
                                   measurement_received=bool(simulated.measurement_received.iloc[index]))
            # Keep SO2 in diagnostic mode while recording its residual/CUSUM evidence.
            if gas == "so2" and state["output_source"] == "soft_sensor":
                state.update(output_source="unavailable", output_available=False, output_value=None)
            if gas == "so2":
                state["estimate_available"] = False
            records.append(state)
        states = pd.DataFrame(records)
        for name in ("sensor_status", "output_value", "output_source", "output_available", "estimate_available",
                     "inputs_available", "cusum_positive", "cusum_negative"):
            data[name] = states[name]
        data["reference"] = source.actual
        data["fault_mask"] = simulated.fault_mask
        data["anomaly_flag"] = states.alarm
        data["residual"] = data.actual - data.predicted
        diagnostics = evaluate_fault_events(data.timestamp, simulated.fault_mask, states.alarm,
                                            output_available=states.output_available,
                                            soft_sensor_available=states.estimate_available)
        summaries[fault] = {"event": simulated.event, "diagnostics": diagnostics,
                            "status_counts": states.sensor_status.value_counts().to_dict(),
                            "source_counts": states.output_source.value_counts().to_dict()}
        output = run.directory / "supervision"
        output.mkdir(exist_ok=True)
        data.to_csv(output / f"{fault}.csv", index=False)
        figure, axes = _plt().subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
        for column, label in (("reference", "Unmodified validation measurement"), ("actual", "Fault-injected measurement"),
                              ("predicted", "MLP estimate"), ("output_value", "Published output")):
            axes[0].plot(data.timestamp, data[column], label=label)
        axes[0].set_ylabel(prepared.target_unit)
        for column in ("cusum_positive", "cusum_negative"):
            axes[1].plot(data.timestamp, data[column], label=column)
        axes[2].step(data.timestamp, data.anomaly_flag.astype(int), where="post", label="Alarm")
        axes[2].step(data.timestamp, data.fault_mask.astype(int), where="post", label="Injected fault")
        for axis in axes:
            axis.legend(fontsize=8)
        figure.suptitle(f"{gas.upper()} | controlled validation fault: {fault}")
        _save(figure, output / f"{fault}.png")
        export_html(animate_supervision(data.iloc[max(0, event_index - 10):event_index + duration + 15],
                                        station=station_id, max_frames=40),
                    output / f"{fault}.html", standalone=False)
        for extension in ("csv", "png", "html"):
            run.register_artifact(f"fault_{fault}_{extension}", f"supervision/{fault}.{extension}")
    run.register_artifact("plotly_js", "supervision/plotly.min.js")
    return {"calibration": reference, "configuration": asdict(config), "station": station_id,
            "threshold_method": "99th percentile of centered absolute validation residuals",
            "synthetic_fault_injection_on_real_validation": True, "experiments": summaries}


def study_gas(gas, config):
    final = final_run(gas)
    selected, winner = load_selection(gas)
    assert read_json(final.read_artifact("evaluation_provenance"))["source_run_id"] == selected.manifest["run_id"]
    for path in sorted(final.directory.parent.glob("*/study_provenance.json"), reverse=True):
        previous = StudyRun(path.parent)
        if "study_provenance" not in previous.manifest["artifact_paths"]:
            continue
        provenance = read_json(previous.read_artifact("study_provenance"))
        if provenance["final_run"] == final.directory.name and previous.manifest["status"] in {"RUNNING", "COMPLETED"}:
            for key in previous.manifest["artifact_paths"]:
                previous.read_artifact(key)
            return complete(previous)
    prepared = prepare_dataset(gas, config=config)
    reference_counts = {"co": (4834, 993, 1257), "nox": (4876, 1018, 1253),
                        "so2": (256433, 59087, 57601), "o3": (257197, 58794, 57296)}
    counts = {key: len(value.sequences) for key, value in prepared.partitions.items()}
    assert tuple(counts.values()) == reference_counts[gas]
    test = read_predictions(final)
    sequence = prepared.test.sequences
    np.testing.assert_array_equal(test.sample_id, sequence.sample_ids)
    np.testing.assert_array_equal(test.actual, sequence.original_target_array[sequence.valid_target_indices])
    test_metrics = read_json(final.read_artifact("metrics"))["test"]
    assert evaluate_regression(test.actual, test.predicted, target_unit=prepared.target_unit, dataset_id=gas,
                               sample_ids=sequence.sample_ids, prediction_sample_ids=test.sample_id) == test_metrics
    engine = MLPInference(final.directory)
    batch = winner["training_configuration"]["batch_size"]
    train, _, _ = predict_partition(engine.model, prepared, batch, "train")
    train["residual"] = train.actual - train.predicted
    validation, metrics, stations = predict_partition(engine.model, prepared, batch, "validation")
    validation["residual"] = validation.actual - validation.predicted
    created = create_experiment("mlp", gas, prepared=prepared, objective="Supplemental validation and controlled sensor faults",
                            model_hyperparameters=selected.manifest["model_hyperparameters"],
                            training_configuration=selected.manifest["training_configuration"])
    run = StudyRun(created.directory)
    run.set_status("RUNNING")
    try:
        run.save_predictions(validation)
        run.save_metrics({"validation": metrics})
        if stations:
            run.save_json("validation_station_metrics", "station_metrics.json", stations)
        run.save_json("timing", "timing.json", timing(engine.model, prepared, final.read_artifact("model_checkpoint")))
        history = read_history(selected).assign(learning_rate=winner["training_configuration"]["learning_rate"])
        run.save_history(history)
        figures = run.directory / "figures"
        plot_training_history(history, figures / "training.png", dataset_id=gas, model_id="mlp",
                              early_stopping_epoch=winner["early_stopping_epoch"])
        plot_regression_evaluation(validation, figures / "validation.png")
        if stations:
            station = sorted(test.station.unique())[0]
            plot_regression_evaluation(test[test.station.eq(station)], figures / "station_example.png")
        animations = run.directory / "animations"
        progress = animate_training_history(history, dataset_id=gas, model_id="mlp",
                                             early_stopping_epoch=winner["early_stopping_epoch"])
        export_html(progress, animations / "training.html")
        if gas == "co":
            export_gif(progress, animations / "training.gif")
        for folder in (figures, animations):
            for item in folder.iterdir():
                run.register_artifact(f"{folder.name}_{item.stem}_{item.suffix[1:]}", item.relative_to(run.directory).as_posix())
        run.save_json("supervision", "supervision/summary.json", supervision(run, prepared, train, validation))
        run.save_json("study_provenance", "study_provenance.json",
                      {"final_run": final.directory.name, "selected_run": selected.directory.name, "counts": counts})
    except Exception as error:
        run.set_status("FAILED", failure_reason=f"{type(error).__name__}: {error}")
        raise
    complete(run)
    print(f"{gas}: {run.directory}", flush=True)
    return run


def main():
    os.environ["MPLCONFIGDIR"] = str(MLP / ".cache" / "matplotlib")
    import matplotlib
    matplotlib.get_cachedir()
    torch.set_num_threads(1)
    benchmark = read_json(PROJECT_ROOT / "configs" / "shared_benchmark.json")
    config = TimeSeriesConfig(**benchmark["time_series"])
    raw_hashes = read_json(PROJECT_ROOT / "datasets/reports/data_quality_review/source_hashes.json")
    assert len(raw_hashes) == 13
    for name, digest in raw_hashes.items():
        assert hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() == digest, name
    COMPARISON.mkdir(parents=True, exist_ok=True)
    rows = []
    for gas in benchmark["datasets"]:
        study = study_gas(gas, config)
        final = final_run(gas)
        train_run, trial = load_selection(gas)
        info = read_json(study.read_artifact("timing"))
        for partition, run in (("validation", study), ("test", final)):
            result = read_json(run.read_artifact("metrics"))[partition]
            rows.append(dict(gas=gas, partition=partition, unit=result["target_unit"], samples=result["total_samples"],
                             coverage=result["valid_pair_coverage"], **result["metrics"],
                             training_seconds=trial["training_and_validation_seconds"], parameters=info["parameters"],
                             checkpoint_bytes=info["checkpoint_bytes"],
                             single_ms=1000 * info["single"]["average_call_latency_seconds"],
                             batch_ms=1000 * info["batch"]["average_call_latency_seconds"],
                             inference_seconds=info["full_validation"]["total_duration_seconds"],
                             samples_per_second=info["full_validation"]["samples_per_second"],
                             study_run=study.directory.name, test_run=final.directory.name,
                             selected_run=train_run.directory.name))
    table = pd.DataFrame(rows)
    table.to_csv(COMPARISON / "metrics.csv", index=False)
    (COMPARISON / "summary.json").write_text(json.dumps({"raw_files_verified": 13, "rows": rows}, indent=2), encoding="utf-8")
    figure, axes = _plt().subplots(1, 3, figsize=(11, 4), layout="constrained")
    for axis, name in zip(axes, ("nrmse", "r2", "pearson_r")):
        table.pivot(index="gas", columns="partition", values=name).plot.bar(ax=axis, title=name, rot=0)
    figure.suptitle("MLP validation and test | dimensionless metrics")
    _save(figure, COMPARISON / "normalized_comparison.png")
    columns = ["gas", "partition", "samples", "coverage", "unit", "mae", "rmse", "nrmse", "r2", "pearson_r"]
    lines = ["# MLP scientific comparison", "", "| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for record in table[columns].itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{item:.5g}" if isinstance(item, float) else str(item) for item in record) + " |")
    lines += ["", "Raw errors use task-specific physical units. NRMSE is normalized by the observed range for each partition.",
              "Timing uses validation tensors only and excludes input preparation and online supervision.",
              "", "![Dimensionless comparison](normalized_comparison.png)"]
    (COMPARISON / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
