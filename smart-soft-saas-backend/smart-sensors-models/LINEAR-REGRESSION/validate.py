"""Verify official runs and register supplemental scientific artifacts without fitting estimators."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from inference import LinearSensor
from utils.animations import animate_predictions, animate_residuals, export_html
from utils.data_pipeline import prepare_dataset
from utils.metrics import evaluate_regression
from utils.model_adapters import adapt_for_model
from utils.persistence import ExperimentRun, read_predictions
from utils.visualization import plot_feature_correlation, plot_regression_evaluation, plot_station_errors


def evaluate(frame: pd.DataFrame) -> dict:
    return evaluate_regression(
        frame.actual, frame.predicted, dataset_id=frame.dataset_id.iloc[0],
        target_unit=frame.target_unit.iloc[0], sample_ids=frame.sample_id,
        prediction_sample_ids=frame.sample_id, invalid_policy="raise",
    )


def verify_metrics(run: ExperimentRun, predictions: pd.DataFrame) -> list[dict]:
    official = json.loads(run.read_artifact("metrics").read_text(encoding="utf-8"))
    summary = []
    if set(official) != {"validation", "test"} or set(predictions.partition) != set(official):
        raise ValueError("Expect exactly the official validation and test partitions.")
    for partition, expected in official.items():
        actual = evaluate(predictions.loc[predictions.partition.eq(partition)])
        for key in ("status", "valid_pairs", "total_samples", "sample_alignment_sha256", "valid_pair_coverage"):
            if actual[key] != expected[key]:
                raise ValueError(f"{partition}: official {key} disagrees with saved predictions.")
        if actual["status"] != "COMPLETE" or actual["undefined"] or set(actual["metrics"]) != set(expected["metrics"]):
            raise ValueError(f"{partition}: incomplete metrics.")
        for metric, value in actual["metrics"].items():
            np.testing.assert_allclose(value, expected["metrics"][metric], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual["normalization"]["denominator"], expected["normalization"]["denominator"])
        summary.append({
            "dataset_id": expected["dataset_id"], "partition": partition, "unit": expected["target_unit"],
            "sample_count": expected["valid_pairs"], "coverage": expected["valid_pair_coverage"],
            **expected["metrics"], "nrmse_target_range": expected["normalization"]["denominator"],
        })
    return summary


def artifact(run: ExperimentRun, key: str, relative: str, render) -> None:
    if key in run.manifest["artifact_paths"]:
        run.read_artifact(key)
        return
    path = run.directory / relative
    if path.exists():
        raise FileExistsError(f"Unregistered file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    render(path)
    run.register_artifact(key, relative)


def visuals(run: ExperimentRun, test: pd.DataFrame) -> None:
    artifact(run, "test_regression_figure", "figures/test_regression.png",
             lambda path: plot_regression_evaluation(test, path))
    station = None
    if test.station.notna().any():
        artifact(run, "test_station_errors", "figures/test_station_errors.png",
                 lambda path: plot_station_errors(test, path))
        counts = test.groupby("station").size()
        station = sorted(counts.index[counts.eq(counts.max())])[0]
    display = test if station is None else test.loc[test.station.eq(station)]
    start = display.timestamp.min()
    end = start + pd.Timedelta(days=7)
    for key, animator in (("measured_predicted", animate_predictions), ("residuals", animate_residuals)):
        artifact(run, f"test_animation_{key}", f"animations/{key}.html",
                 lambda path: export_html(animator(
                     display, station=station, start=start.isoformat(), end=end.isoformat(),
                     max_frames=60, frame_stride=3, visible_window_hours=72,
                 ), path))
    if "animation_scope" not in run.manifest["artifact_paths"]:
        run.save_json("animation_scope", "animations/scope.json", {
            "partition": "test", "station": station, "start_inclusive": start.isoformat(),
            "end_inclusive": end.isoformat(), "frame_limit": 60, "frame_stride": 3,
            "selection": "Earliest seven days of the station with most eligible test windows; ties alphabetical.",
            "display_only": True,
        })


def describe(values) -> dict:
    array = np.asarray(values, dtype=float)
    q05, median, q95 = np.quantile(array, [0.05, 0.5, 0.95])
    return dict(mean=float(array.mean()), std=float(array.std()),
                p05=float(q05), median=float(median), p95=float(q95))


def so2_diagnostics(run: ExperimentRun, saved: pd.DataFrame) -> None:
    if "so2_diagnostics" in run.manifest["artifact_paths"]:
        run.read_artifact("so2_diagnostics")
        return
    sensor = LinearSensor(run.directory)
    # Rebuild shared windows for analysis. This does not fit the estimator.
    prepared = prepare_dataset("so2", config=sensor.config)
    model = sensor.model
    diagnostics = {
        "numerical_rank": int(model.rank_), "feature_count": int(model.n_features_in_),
        "largest_singular_value": float(model.singular_[0]),
        "smallest_retained_singular_value": float(model.singular_[model.rank_ - 1]),
        "effective_condition_number": float(model.singular_[0] / model.singular_[model.rank_ - 1]),
        "partitions": {},
    }
    training_means = None
    for name, partition in prepared.partitions.items():
        sequence = partition.sequences
        adapter = adapt_for_model(partition, "linear")
        time = sequence.timestamp_array
        np.testing.assert_array_equal(sequence.valid_end_indices, sequence.valid_target_indices)
        np.testing.assert_array_equal(
            time[sequence.valid_end_indices] - time[sequence.valid_start_indices],
            np.full(len(sequence), np.timedelta64(23, "h")),
        )
        assert np.all(sequence.station_codes[sequence.valid_start_indices] == sequence.station_codes[sequence.valid_end_indices])
        assert prepared.target_column not in sequence.feature_names
        actual = sequence.original_target_array[sequence.valid_target_indices]
        if name == "train":
            predicted = np.concatenate([
                model.predict(batch.inputs.astype(np.float64)) for batch in adapter.iter_batches(4096)
            ])
        else:
            rows = saved.loc[saved.partition.eq(name)]
            np.testing.assert_array_equal(rows.sample_id, sequence.sample_ids)
            np.testing.assert_array_equal(rows.timestamp.to_numpy(dtype="datetime64[ns]"), time[sequence.valid_end_indices])
            np.testing.assert_allclose(rows.actual, actual, rtol=1e-13)
            predicted = rows.predicted.to_numpy()
        evaluated = evaluate_regression(actual, predicted, dataset_id="so2", target_unit=prepared.target_unit,
                                        sample_ids=sequence.sample_ids, invalid_policy="raise")
        partition_result = {
            "evaluation": evaluated,
            "actual": describe(actual), "predicted": describe(predicted),
            "bias_fraction_of_mse": evaluated["metrics"]["mean_bias_error"] ** 2 / evaluated["metrics"]["mse"],
            "train_mean_baseline_rmse": float(np.sqrt(np.mean((actual - (
                actual.mean() if name == "train" else diagnostics["partitions"]["train"]["actual"]["mean"]
            )) ** 2))),
            "split": prepared.metadata["split"]["partitions"][name],
            "window_rejections": sequence.rejection_counts,
            "repair": {key: partition.preprocessing.statistics[key] for key in (
                "repaired_observations", "unresolved_observations", "missing_target_count", "anomalous_observations"
            )},
        }
        if name in {"train", "validation"}:
            endpoints = pd.DataFrame(sequence.feature_array[sequence.valid_end_indices], columns=sequence.feature_names)
            means = endpoints.mean()
            if name == "train":
                training_means = means
            corr = endpoints.corr()
            pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
            top_pairs = pairs.loc[pairs.abs().nlargest(8).index]
            targets = endpoints.corrwith(pd.Series(actual)).dropna()
            strongest = targets.loc[targets.abs().nlargest(8).index]
            partition_result.update(
                strongest_endpoint_feature_pairs=[
                    {"first": first, "second": second, "pearson_r": float(value)}
                    for (first, second), value in top_pairs.items()
                ],
                strongest_endpoint_target_correlations=strongest.to_dict(),
                endpoint_mean_shift_from_train_standardized=(means - training_means).to_dict(),
            )
            artifact(run, f"so2_{name}_correlation", f"figures/{name}_feature_correlation.png",
                     lambda path: plot_feature_correlation(endpoints, path, dataset_id=f"SO2 {name} endpoints"))
        diagnostics["partitions"][name] = partition_result
    run.save_json("so2_diagnostics", "so2_diagnostics.json", diagnostics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=4, type=Path, help="The four official completed run directories.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "results"
    runs = [ExperimentRun(path) for path in args.runs]
    if {run.manifest["dataset_id"] for run in runs} != {"co", "nox", "so2", "o3"}:
        parser.error("Supply one official run per gas.")
    if any(run.directory.parent.parent != root or run.manifest["model_id"] != "linear"
           or run.manifest["status"] != "COMPLETED" or run.manifest["synthetic_demo"] for run in runs):
        parser.error("Runs must be completed real Linear Regression runs in this model's results directory.")
    summary = []
    with threadpool_limits(limits=4, user_api="blas"):
        for run in runs:
            for key in run.manifest["artifact_paths"]:
                run.read_artifact(key)
            predictions = read_predictions(run)
            rows = verify_metrics(run, predictions)
            if "verified_metrics_summary" not in run.manifest["artifact_paths"]:
                run.save_json("verified_metrics_summary", "verified_metrics_summary.json", rows)
            summary.extend(rows)
            visuals(run, predictions.loc[predictions.partition.eq("test")])
            if run.manifest["dataset_id"] == "so2":
                so2_diagnostics(run, predictions)
            print(f"Verified {run.manifest['dataset_id']} and registered supplemental artifacts.", flush=True)
    pd.DataFrame(summary).to_csv(root / "verified_metrics_summary.csv", index=False)


if __name__ == "__main__":
    main()
