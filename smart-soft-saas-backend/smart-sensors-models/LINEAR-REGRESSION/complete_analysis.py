"""Generate missing diagnostics for four existing official Linear Regression runs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from inference import LinearSensor
from sensor_experiments import save_experiments, validation_intervals
from utils.config import PROJECT_ROOT, TimeSeriesConfig
from utils.data_pipeline import prepare_dataset
from utils.metrics import evaluate_regression, measure_execution
from utils.model_adapters import adapt_for_model
from utils.persistence import ExperimentRun, read_predictions
from utils.visualization import _plt, _save, plot_regression_evaluation
from validate import artifact, verify_metrics

MODEL = Path(__file__).resolve().parent


def replay(run, predictions, config):
    if "benchmark_replay" in run.manifest["artifact_paths"]:
        return json.loads(run.read_artifact("benchmark_replay").read_text(encoding="utf-8"))
    sensor = LinearSensor(run.directory)
    if sensor.config != config:
        raise ValueError("Saved preparation differs from the shared benchmark.")
    gas = sensor.dataset.dataset_id
    prepared = prepare_dataset(gas, config=config)
    metrics = json.loads(run.read_artifact("metrics").read_text(encoding="utf-8"))
    record = {"dataset_id": gas, "partitions": {}}
    for name, partition in prepared.partitions.items():
        sequence = partition.sequences
        adapter = adapt_for_model(partition, "linear")
        assert adapter.shape[1] == sensor.model.n_features_in_
        assert np.array_equal(sequence.valid_target_indices, sequence.valid_end_indices)
        assert np.all(sequence.station_codes[sequence.valid_start_indices] == sequence.station_codes[sequence.valid_end_indices])
        assert np.all(sequence.timestamp_array[sequence.valid_end_indices] -
                      sequence.timestamp_array[sequence.valid_start_indices] == np.timedelta64(23, "h"))
        actual = sequence.original_target_array[sequence.valid_target_indices]

        def predict_partition():
            return np.concatenate([
                sensor.model.predict(batch.inputs.astype(np.float64)) for batch in adapter.iter_batches(4096)
            ])

        values = predict_partition()
        evaluation = evaluate_regression(
            actual, values, target_unit=prepared.target_unit, dataset_id=gas,
            sample_ids=sequence.sample_ids, invalid_policy="raise",
        )
        if name != "train":
            saved = predictions.loc[predictions.partition.eq(name)]
            np.testing.assert_array_equal(saved.sample_id, sequence.sample_ids)
            np.testing.assert_array_equal(saved.timestamp.to_numpy(dtype="datetime64[ns]"),
                                          sequence.timestamp_array[sequence.valid_end_indices])
            np.testing.assert_allclose(saved.actual, actual, atol=1e-12)
            np.testing.assert_allclose(saved.predicted, values, rtol=1e-10, atol=1e-8)
            for key in ("sample_alignment_sha256", "actual_values_sha256"):
                assert evaluation[key] == metrics[name][key]
        record["partitions"][name] = {"evaluation": evaluation, "input_shape": adapter.shape,
                                       "window_rejections": sequence.rejection_counts}
        if name == "test":
            inputs = next(adapter.iter_batches(256)).inputs.astype(np.float64)
            record["timing"] = {
                "scope": "CPU, four BLAS threads. Prepared inference includes adapter batching and float64 conversion. Single and batch calls use pre-adapted arrays.",
                "total_prepared_inference": measure_execution(predict_partition, n_samples=len(adapter), batch_size=4096,
                                                               warmup=1, repeats=1),
                "single_estimator_call": measure_execution(lambda: sensor.model.predict(inputs[:1]), repeats=100, warmup=5),
                "batch_estimator_call": measure_execution(lambda: sensor.model.predict(inputs), n_samples=len(inputs),
                                                           batch_size=len(inputs), repeats=40, warmup=5),
            }
    diagnostics = json.loads(run.read_artifact("fit_diagnostics").read_text(encoding="utf-8"))
    record["fit"] = diagnostics
    coefficients = pd.DataFrame(sensor.model.coef_.reshape(sensor.window_size, -1), columns=sensor.feature_names,
                                index=pd.Index(range(1 - sensor.window_size, 1), name="lag_hours"))
    artifact(run, "coefficients", "coefficients.csv", lambda path: coefficients.to_csv(path))
    record["intercept"] = float(sensor.model.intercept_)

    def plot(path):
        figure, axis = _plt().subplots(figsize=(13, 7), layout="constrained")
        scale = float(np.max(np.abs(coefficients.to_numpy())))
        colors = axis.imshow(coefficients.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-scale, vmax=scale)
        axis.set_xticks(range(len(coefficients.columns)), coefficients.columns, rotation=55, ha="right")
        axis.set_yticks([0, 5, 11, 17, 23], [-23, -18, -12, -6, 0])
        axis.set(ylabel="Lag (hours)", title=f"{gas.upper()} fitted coefficients by feature and lag")
        figure.colorbar(colors, ax=axis, label=f"{prepared.target_unit} per standardized input unit")
        _save(figure, path)

    artifact(run, "coefficient_figure", "figures/coefficients.png", plot)
    if "station_metrics" in run.manifest["artifact_paths"]:
        stations = json.loads(run.read_artifact("station_metrics").read_text(encoding="utf-8"))
        record["station_rmse_extremes"] = {}
        for name, scope in stations.items():
            assert len(scope["per_station"]) == 12
            ranked = sorted((value["metrics"]["rmse"], station) for station, value in scope["per_station"].items())
            record["station_rmse_extremes"][name] = {"best": ranked[0], "worst": ranked[-1]}
    run.save_json("benchmark_replay", "benchmark_replay.json", record)
    return record


def verify_sources():
    inventory = json.loads((PROJECT_ROOT / "datasets/reports/data_quality_review/source_hashes.json").read_text())
    assert len(inventory) == 13
    for relative, expected in inventory.items():
        assert sha256((PROJECT_ROOT / relative).read_bytes()).hexdigest() == expected, relative
    return inventory


def generate(runs):
    benchmark = json.loads((PROJECT_ROOT / "configs/shared_benchmark.json").read_text())
    config = TimeSeriesConfig(**benchmark["time_series"])
    inventory = verify_sources()
    summary, reports, faults = [], [], []
    with threadpool_limits(limits=4, user_api="blas"):
        for run in runs:
            assert run.manifest["raw_dataset_hashes"] == inventory
            predictions = read_predictions(run)
            summary.extend(verify_metrics(run, predictions))
            save_experiments(run, predictions)
            reports.append(replay(run, predictions, config))
            gas = run.manifest["dataset_id"]
            if gas in {"so2", "o3"}:
                _, station_example = validation_intervals(predictions)
                artifact(run, "validation_station_example", "figures/validation_station_example.png",
                         lambda path: plot_regression_evaluation(station_example, path))
            study = json.loads(run.read_artifact("fault_experiments").read_text(encoding="utf-8"))
            faults.extend({"dataset_id": gas, "fault": name, **result["evaluation"],
                           "fault_hours_with_soft_output": result["fault_hours_with_soft_output"]}
                          for name, result in study["faults"].items())
            print(f"Completed additional analysis for {gas}.", flush=True)
    destination = MODEL / "results" / "comparison"
    destination.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(summary)
    table.to_csv(destination / "metrics.csv", index=False)
    pd.DataFrame(faults).to_csv(destination / "fault_experiments.csv", index=False)
    payload = {"metrics": summary, "reports": reports, "fault_experiments": faults,
               "verified_raw_sha256": inventory}
    (destination / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figure, axes = _plt().subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, metric, label in zip(axes, ("nrmse", "r2"), ("Range-normalized RMSE", "R²")):
        table.pivot(index="dataset_id", columns="partition", values=metric).plot.bar(ax=axis, rot=0)
        axis.set(xlabel="Task", ylabel=label)
        axis.axhline(0, color="gray", lw=.7)
    _save(figure, destination / "comparison.png")
    lines = ["# Linear Regression comparison", "",
             "NRMSE uses the measured concentration range within each partition. R² compares with the corresponding partition mean.",
             "Ranges and pollutant distributions differ across tasks. Timing is local CPU timing.", "",
             "## Benchmark integrity and fitted models", "",
             "All 13 raw file hashes matched the shared source inventory. Four existing checkpoints were replayed with "
             "the common 70/15/15 chronological split and 24-hour same-hour windows. Validation and test sample IDs "
             "and original-target digests matched the official archives. The analysis did not fit a new estimator.", "",
             "| Task | Train windows | Validation windows | Test windows | Coefficients + intercept | Fit time (s) | Checkpoint (bytes) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for report in reports:
        fit = report["fit"]
        windows = [str(report["partitions"][name]["input_shape"][0]) for name in ("train", "validation", "test")]
        lines.append(f"| {report['dataset_id'].upper()} | {' | '.join(windows)} | {fit['coefficients']} + 1 | "
                     f"{fit['timing']['total_duration_seconds']:.3f} | {fit['checkpoint_bytes']} |")
    lines.extend(["", "## Evaluation and timing", "",
                  "[Full validation and test metrics](metrics.csv) and [replay and timing details](summary.json)", "",
             "| Task | Test NRMSE | Test R² | Single-call latency (ms) |", "|---|---:|---:|---:|"]
    )
    for report in reports:
        metrics = report["partitions"]["test"]["evaluation"]["metrics"]
        latency = report["timing"]["single_estimator_call"]["average_call_latency_seconds"] * 1000
        lines.append(f"| {report['dataset_id'].upper()} | {metrics['nrmse']:.4f} | {metrics['r2']:.3f} | {latency:.3f} |")
    lines.extend(["", "## Saved runs", ""])
    for run, report in zip(runs, reports, strict=True):
        prefix = "../" + run.directory.relative_to(MODEL / "results").as_posix()
        links = [f"[{label}]({prefix}/{run.manifest['artifact_paths'][key]})" for label, key in (
            ("checkpoint", "model_checkpoint"), ("regression figure", "test_regression_figure"),
            ("prediction animation", "test_animation_measured_predicted"), ("replay", "benchmark_replay"),
        )]
        lines.append(f"- **{report['dataset_id'].upper()}** · " + " · ".join(links))
        if "station_rmse_extremes" in report:
            extremes = report["station_rmse_extremes"]["test"]
            lines.append(f"  Lowest test station RMSE was {extremes['best'][0]:.2f} µg/m³ at {extremes['best'][1]}. "
                         f"Highest was {extremes['worst'][0]:.2f} µg/m³ at {extremes['worst'][1]}.")
    lines.extend(["", "## Controlled validation fault experiments", "",
                  "Event scores refer to injected analyzer faults on validation copies. Delays are measured in hours. "
                  "Dash indicates an undefined or unobserved value.", "",
                  "| Task | Fault | Precision | Recall | F1 | False alarm episodes | Detection delay | Recovery delay | Soft availability |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for event in faults:
        values = [event["precision"], event["recall"], event["f1"], event["false_positive_alarm_events"],
                  event["mean_detection_delay_hours"], event["recovery_delays_hours"][0],
                  event["soft_sensor_availability"]]
        scores = " | ".join("–" if value is None else f"{value:.3g}" for value in values)
        lines.append(f"| {event['dataset_id'].upper()} | {event['fault']} | {scores} |")
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=4, type=Path)
    args = parser.parse_args()
    runs = [ExperimentRun(path) for path in args.runs]
    if {run.manifest["dataset_id"] for run in runs} != {"co", "nox", "so2", "o3"} or any(
        run.directory.parent.parent != MODEL / "results" or run.manifest["model_id"] != "linear"
        or run.manifest["synthetic_demo"] or run.manifest["status"] != "COMPLETED" for run in runs
    ):
        parser.error("Supply one completed official run directory under this model's results for each gas.")
    generate(runs)
