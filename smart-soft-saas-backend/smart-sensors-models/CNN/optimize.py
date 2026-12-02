"""Run a controlled random search over CNN training hyperparameters."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import uuid

from train import train_prepared_model
from utils.config import PROJECT_ROOT, TimeSeriesConfig
from utils.data_pipeline import prepare_dataset


CNN_DIRECTORY = Path(__file__).resolve().parent
OPTIMIZATION_RESULTS_ROOT = CNN_DIRECTORY / "optimization_results"
SUPPORTED_DATASETS = ("co", "nox", "so2", "o3")
OPTIMIZATION_METHOD = "random_search_without_replacement"
OPTIMIZATION_OBJECTIVE = "validation_mse"
OPTIMIZATION_EPOCHS = 20
CONV_CHANNELS = (32, 64)
NUMBER_OF_TRIALS = 8
SEARCH_SPACE = {
    "learning_rate": (0.0001, 0.0005, 0.001, 0.002),
    "batch_size": (32, 64, 128),
    "patience": (3, 5, 7),
    "epochs": (OPTIMIZATION_EPOCHS,),
    "conv_channels": (CONV_CHANNELS,),
}


def _all_configurations():
    """Return all 36 valid combinations in a stable order."""
    return [
        {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "patience": patience,
            "epochs": OPTIMIZATION_EPOCHS,
            "conv_channels": CONV_CHANNELS,
        }
        for learning_rate in SEARCH_SPACE["learning_rate"]
        for batch_size in SEARCH_SPACE["batch_size"]
        for patience in SEARCH_SPACE["patience"]
    ]


def select_configurations(optimization_seed: int) -> list[dict]:
    """Select eight distinct configurations using a local reproducible RNG."""
    if (not isinstance(optimization_seed, int) or isinstance(optimization_seed, bool)
            or optimization_seed < 0):
        raise ValueError("optimization_seed must be a nonnegative integer.")
    return random.Random(optimization_seed).sample(_all_configurations(), NUMBER_OF_TRIALS)


def load_shared_benchmark_config() -> TimeSeriesConfig:
    """Load the project's actual shared time-series benchmark configuration."""
    path = PROJECT_ROOT / "configs" / "shared_benchmark.json"
    benchmark = json.loads(path.read_text(encoding="utf-8"))
    if set(SUPPORTED_DATASETS) - set(benchmark.get("datasets", [])):
        raise ValueError("Shared benchmark configuration does not list all CNN tasks.")
    return TimeSeriesConfig(**benchmark["time_series"])


def _new_optimization_id() -> str:
    """Generate a unique Windows-safe optimization identifier."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{timestamp}-{uuid.uuid4().hex[:12]}"


def _run_id(run) -> str | None:
    manifest = getattr(run, "manifest", None)
    if isinstance(manifest, dict) and manifest.get("run_id"):
        return str(manifest["run_id"])
    directory = getattr(run, "directory", None)
    if directory is not None:
        return Path(directory).name
    return None


def _read_validation_score(run) -> float:
    """Read and validate the actual best-validation-loss training artifact."""
    summary_path = run.read_artifact("training_summary")
    training_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    score = training_summary.get("best_validation_loss")
    if (not isinstance(score, (int, float)) or isinstance(score, bool)
            or not math.isfinite(score) or score < 0):
        raise ValueError("training_summary.best_validation_loss must be finite and nonnegative.")
    return float(score)


def _write_summary(summary: dict, *, dataset_id: str, output_root: Path | str | None = None) -> Path:
    """Create a dedicated optimization directory and write JSON without overwriting."""
    root = Path(output_root) if output_root is not None else OPTIMIZATION_RESULTS_ROOT
    dataset_directory = root / dataset_id
    dataset_directory.mkdir(parents=True, exist_ok=True)
    result_directory = dataset_directory / summary["optimization_id"]
    result_directory.mkdir(exist_ok=False)
    summary_path = result_directory / "optimization_summary.json"
    serialized = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with summary_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(serialized)
    return summary_path


def optimize_dataset(
    dataset_id: str,
    *,
    optimization_seed: int = 2026,
    output_root: Path | str | None = None,
) -> tuple[dict, Path]:
    """Optimize one dataset using eight validation-only random-search trials.

    The shared dataset preparation is performed once and the exact same prepared
    object is passed to every call of ``train_prepared_model``. Failed trials
    are retained in the summary without a fabricated score.
    """
    if dataset_id not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset {dataset_id!r}; choose from {SUPPORTED_DATASETS}.")
    configurations = select_configurations(optimization_seed)
    benchmark_config = load_shared_benchmark_config()
    prepared = prepare_dataset(dataset_id, config=benchmark_config)

    trials = []
    for trial_number, hyperparameters in enumerate(configurations, start=1):
        trial = {
            "trial_number": trial_number,
            "hyperparameters": hyperparameters,
            "status": "FAILED",
            "run_id": None,
        }
        run = None
        try:
            run = train_prepared_model(prepared, **hyperparameters)
            trial["run_id"] = _run_id(run)
            manifest = getattr(run, "manifest", None)
            if isinstance(manifest, dict) and manifest.get("status") != "COMPLETED":
                raise ValueError("Training run did not complete successfully.")
            trial["best_validation_loss"] = _read_validation_score(run)
            trial["status"] = "COMPLETED"
        except Exception as error:
            trial["run_id"] = trial["run_id"] or (_run_id(run) if run is not None else None)
            trial["error"] = f"{type(error).__name__}: {error}"
        trials.append(trial)

    successful_trials = [trial for trial in trials if trial["status"] == "COMPLETED"]
    best_trial = min(successful_trials, key=lambda trial: trial["best_validation_loss"]) if successful_trials else None
    optimization_id = _new_optimization_id()
    summary = {
        "schema_version": "1.0",
        "optimization_id": optimization_id,
        "status": "COMPLETED" if best_trial is not None else "FAILED",
        "model_id": "cnn",
        "dataset_id": dataset_id,
        "optimization_method": OPTIMIZATION_METHOD,
        "optimization_seed": optimization_seed,
        "objective": OPTIMIZATION_OBJECTIVE,
        "epochs": OPTIMIZATION_EPOCHS,
        "conv_channels": list(CONV_CHANNELS),
        "search_space": {
            "learning_rate": list(SEARCH_SPACE["learning_rate"]),
            "batch_size": list(SEARCH_SPACE["batch_size"]),
            "patience": list(SEARCH_SPACE["patience"]),
            "epochs": OPTIMIZATION_EPOCHS,
            "conv_channels": list(CONV_CHANNELS),
        },
        "number_of_trials": NUMBER_OF_TRIALS,
        "completed_trials": len(successful_trials),
        "failed_trials": len(trials) - len(successful_trials),
        "best_run_id": best_trial["run_id"] if best_trial else None,
        "best_validation_mse": best_trial["best_validation_loss"] if best_trial else None,
        "best_hyperparameters": best_trial["hyperparameters"] if best_trial else None,
        "trials": trials,
    }
    # Keep the returned value identical to the JSON representation (tuples become lists).
    summary = json.loads(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    summary_path = _write_summary(summary, dataset_id=dataset_id, output_root=output_root)
    if best_trial is None:
        raise RuntimeError(f"All {NUMBER_OF_TRIALS} optimization trials failed; summary saved to {summary_path}.")
    print(
        f"{dataset_id.upper()}: best validation MSE {summary['best_validation_mse']:.6f} "
        f"(run {summary['best_run_id']}); summary: {summary_path}",
        flush=True,
    )
    return summary, summary_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, required=True)
    parser.add_argument("--optimization-seed", type=int, default=2026)
    args = parser.parse_args()
    optimize_dataset(args.dataset, optimization_seed=args.optimization_seed)


if __name__ == "__main__":
    main()
