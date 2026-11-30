"""Compare two CPU-friendly MLP configurations with the initial validation run."""

import argparse
import json
import math
from pathlib import Path

import torch

from model import GasMLP
from train import train_prepared_model, validate_epoch
from utils.config import PROJECT_ROOT, TimeSeriesConfig
from utils.data_pipeline import prepare_dataset
from utils.model_adapters import adapt_for_model
from utils.persistence import ExperimentRun, read_history


INITIAL_RUNS = {
    "co": "20261130T195937-b4dee1eab918",
    "nox": "20261130T195941-fd4b428e55a2",
    "so2": "20261130T200009-feb2eef2c05a",
    "o3": "20261130T200137-cd3e200539c3",
}
TRIALS = {
    "A": dict(hidden_dims=(64, 32), learning_rate=0.002, batch_size=256, epochs=10, patience=3),
    "B": dict(hidden_dims=(96, 48), learning_rate=0.003, batch_size=512, epochs=8, patience=2),
}
BENCHMARK_FIELDS = (
    "dataset_id", "random_seed", "feature_names", "target_unit", "window_size", "prediction_horizon",
    "sampling_frequency", "split_boundaries", "scaling_configuration", "raw_dataset_hashes",
    "feature_configuration", "preprocessing_configuration",
)


def read_trial(label, run):
    if run.manifest["status"] != "COMPLETED":
        raise ValueError(f"Run {run.directory.name} is not complete.")
    trial = json.loads(run.read_artifact("training_summary").read_text(encoding="utf-8"))
    history = read_history(run)
    best = history.loc[history["is_best_epoch"]]
    if (len(best) != 1 or len(history) != trial["epochs_completed"]
            or int(best["epoch"].iloc[0]) != trial["best_epoch"]
            or not math.isclose(history["validation_loss"].min(), trial["best_validation_loss"], rel_tol=1e-9)
            or not math.isclose(best["validation_loss"].iloc[0], trial["best_validation_loss"], rel_tol=1e-9)):
        raise ValueError(f"Inconsistent validation history for {run.directory.name}.")
    return {"configuration_id": label, "run_id": run.directory.name,
            "architecture": run.manifest["model_hyperparameters"],
            "training_configuration": run.manifest["training_configuration"], **trial}


def optimize_dataset(dataset_id, config):
    results = Path(__file__).resolve().parent / "results" / dataset_id
    initial_run = ExperimentRun(results / INITIAL_RUNS[dataset_id])
    initial = read_trial("initial", initial_run)
    initial_loss = initial["best_validation_loss"]
    prepared = prepare_dataset(dataset_id, config=config)
    trials = [initial]
    for label, parameters in TRIALS.items():
        print(f"{dataset_id.upper()} | trial {label}", flush=True)
        run = train_prepared_model(prepared, **parameters)
        trial = read_trial(label, run)
        if (any(run.manifest[key] != initial_run.manifest[key] for key in BENCHMARK_FIELDS)
                or any(trial[key] != initial[key] for key in ("training_windows", "validation_windows"))):
            raise ValueError("Trial and initial run must use the same benchmark and sample counts.")
        trials.append(trial)

    for trial in trials:
        trial["improvement_percent"] = (
            100 * (initial_loss - trial["best_validation_loss"]) / initial_loss if initial_loss > 0 else None
        )
    winner = min(trials, key=lambda trial: trial["best_validation_loss"])
    selected = ExperimentRun(results / winner["run_id"])
    checkpoint = selected.load_torch_checkpoint()
    model = GasMLP(**checkpoint["architecture_configuration"])
    model.load_state_dict(checkpoint["state_dict"])
    validation = adapt_for_model(prepared.validation, "mlp")
    mse = validate_epoch(model, validation, torch.nn.MSELoss(), winner["training_configuration"]["batch_size"])
    if not math.isclose(mse, winner["best_validation_loss"], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Selected checkpoint MSE {mse} differs from recorded validation MSE.")

    report = run.save_json("optimization_summary", "optimization_summary.json", {
        "dataset_id": dataset_id, "selection_metric": "validation_loss", "selected_run_id": winner["run_id"],
        "verified_checkpoint_validation_mse": mse, "trials": trials,
    })
    print(f"{dataset_id.upper()} | selected {winner['configuration_id']} | MSE {mse:.6f} | {report}", flush=True)


def main():
    benchmark = json.loads((PROJECT_ROOT / "configs" / "shared_benchmark.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=benchmark["datasets"], nargs="+", default=benchmark["datasets"])
    args = parser.parse_args()
    config = TimeSeriesConfig(**benchmark["time_series"])
    for dataset_id in args.dataset:
        optimize_dataset(dataset_id, config)


if __name__ == "__main__":
    main()
