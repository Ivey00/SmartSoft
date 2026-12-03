"""Synthetic tests for the CNN validation-only random-search optimizer."""

from pathlib import Path
import random
import sys
import json

import pytest

CNN_DIRECTORY = Path(__file__).resolve().parent
if str(CNN_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CNN_DIRECTORY))

import optimize as cnn_optimize  # noqa: E402


class FakeTrainingRun:
    def __init__(self, run_id, summary_path, *, status="COMPLETED"):
        self.manifest = {"run_id": run_id, "status": status}
        self.summary_path = Path(summary_path)
        self.read_keys = []

    def read_artifact(self, key):
        self.read_keys.append(key)
        assert key == "training_summary"
        return self.summary_path


def patch_synthetic_search(monkeypatch, tmp_path, scores, *, fail_trials=()):
    """Patch data preparation/training while keeping score reads on JSON files."""
    prepared = object()
    config = object()
    prepare_calls = []
    training_calls = []
    scores = list(scores)
    failed = set(fail_trials)

    monkeypatch.setattr(cnn_optimize, "load_shared_benchmark_config", lambda: config)

    def prepare(dataset_id, *, config):
        prepare_calls.append((dataset_id, config))
        return prepared

    def train(prepared_argument, **hyperparameters):
        trial_number = len(training_calls) + 1
        training_calls.append((prepared_argument, hyperparameters.copy()))
        if trial_number in failed:
            raise RuntimeError(f"synthetic training failure {trial_number}")
        score = scores[trial_number - 1]
        summary_path = tmp_path / f"trial-{trial_number}.json"
        summary_path.write_text(
            json.dumps({"best_validation_loss": score}, allow_nan=True),
            encoding="utf-8",
        )
        return FakeTrainingRun(f"run-{trial_number}", summary_path)

    monkeypatch.setattr(cnn_optimize, "prepare_dataset", prepare)
    monkeypatch.setattr(cnn_optimize, "train_prepared_model", train)
    return prepared, config, prepare_calls, training_calls


def test_search_selects_eight_distinct_reproducible_configurations():
    first = cnn_optimize.select_configurations(2026)
    repeat = cnn_optimize.select_configurations(2026)
    other_seed = cnn_optimize.select_configurations(2027)

    assert len(first) == 8
    assert first == repeat
    assert first != other_seed
    assert len({tuple(sorted(configuration.items())) for configuration in first}) == 8
    assert len(cnn_optimize._all_configurations()) == 36
    assert all(configuration["conv_channels"] == (32, 64) for configuration in first)
    assert all(configuration["epochs"] == 20 for configuration in first)
    assert all(configuration["learning_rate"] in cnn_optimize.SEARCH_SPACE["learning_rate"] for configuration in first)
    assert all(configuration["batch_size"] in cnn_optimize.SEARCH_SPACE["batch_size"] for configuration in first)
    assert all(configuration["patience"] in cnn_optimize.SEARCH_SPACE["patience"] for configuration in first)


def test_search_uses_local_rng_and_rejects_invalid_seed():
    random.seed(1234)
    initial_state = random.getstate()
    cnn_optimize.select_configurations(50)
    assert random.getstate() == initial_state

    for invalid in (-1, True, 1.5, "12"):
        with pytest.raises(ValueError, match="optimization_seed"):
            cnn_optimize.select_configurations(invalid)


def test_optimize_prepares_once_reuses_same_object_and_selects_minimum_json_score(
    monkeypatch, tmp_path
):
    scores = [0.8, 0.2, 0.6, 0.5, 0.7, 0.4, 0.9, 0.3]
    prepared, config, prepare_calls, training_calls = patch_synthetic_search(
        monkeypatch, tmp_path, scores, fail_trials=(4,)
    )
    monkeypatch.setattr(cnn_optimize, "_new_optimization_id", lambda: "fixed-optimization-id")

    summary, summary_path = cnn_optimize.optimize_dataset(
        "co", optimization_seed=99, output_root=tmp_path / "out"
    )

    assert prepare_calls == [("co", config)]
    assert len(training_calls) == 8
    assert all(prepared_argument is prepared for prepared_argument, _ in training_calls)
    assert summary_path == tmp_path / "out" / "co" / "fixed-optimization-id" / "optimization_summary.json"
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved == summary
    assert summary["number_of_trials"] == 8
    assert summary["completed_trials"] == 7
    assert summary["failed_trials"] == 1
    assert summary["best_validation_mse"] == pytest.approx(0.2)
    assert summary["best_run_id"] == "run-2"
    assert summary["best_hyperparameters"] == {
        **training_calls[1][1],
        "conv_channels": list(training_calls[1][1]["conv_channels"]),
    }
    assert summary["trials"][3]["status"] == "FAILED"
    assert "synthetic training failure 4" in summary["trials"][3]["error"]
    assert "best_validation_loss" not in summary["trials"][3]


@pytest.mark.parametrize("invalid_score", [-0.01, float("nan"), float("inf"), "not-a-number", True])
def test_invalid_scores_fail_trials_and_are_never_written_as_scores(
    monkeypatch, tmp_path, invalid_score
):
    patch_synthetic_search(monkeypatch, tmp_path, [invalid_score] * 8)
    monkeypatch.setattr(cnn_optimize, "_new_optimization_id", lambda: "invalid-score-search")

    with pytest.raises(RuntimeError, match="All 8 optimization trials failed"):
        cnn_optimize.optimize_dataset("nox", optimization_seed=17, output_root=tmp_path / "out")

    path = tmp_path / "out" / "nox" / "invalid-score-search" / "optimization_summary.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["status"] == "FAILED"
    assert saved["completed_trials"] == 0
    assert saved["failed_trials"] == 8
    assert saved["best_run_id"] is None
    assert saved["best_validation_mse"] is None
    assert all("best_validation_loss" not in trial for trial in saved["trials"])
    assert all("error" in trial for trial in saved["trials"])


def test_all_training_failures_are_persisted_then_reported(monkeypatch, tmp_path):
    patch_synthetic_search(
        monkeypatch,
        tmp_path,
        [0.1] * 8,
        fail_trials=range(1, 9),
    )
    monkeypatch.setattr(cnn_optimize, "_new_optimization_id", lambda: "all-failed-search")

    with pytest.raises(RuntimeError, match="All 8 optimization trials failed"):
        cnn_optimize.optimize_dataset("so2", output_root=tmp_path / "out")

    path = tmp_path / "out" / "so2" / "all-failed-search" / "optimization_summary.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["status"] == "FAILED"
    assert saved["completed_trials"] == 0
    assert saved["failed_trials"] == 8
    assert all(trial["run_id"] is None and "error" in trial for trial in saved["trials"])


def test_summary_persistence_refuses_existing_optimization_directory(tmp_path):
    output_root = tmp_path / "results"
    existing = output_root / "o3" / "existing-id"
    existing.mkdir(parents=True)
    path = existing / "optimization_summary.json"
    path.write_text('{"existing": true}\n', encoding="utf-8")
    summary = {"optimization_id": "existing-id", "dataset_id": "o3"}

    with pytest.raises(FileExistsError):
        cnn_optimize._write_summary(summary, dataset_id="o3", output_root=output_root)

    assert path.read_text(encoding="utf-8") == '{"existing": true}\n'


def test_rejects_unsupported_dataset_before_preparation(monkeypatch):
    monkeypatch.setattr(
        cnn_optimize,
        "prepare_dataset",
        lambda *args, **kwargs: pytest.fail("Preparation must not run for an unsupported dataset."),
    )
    with pytest.raises(ValueError, match="Unsupported dataset"):
        cnn_optimize.optimize_dataset("co2")


def test_run_id_is_preserved_when_training_returns_a_run(tmp_path):
    summary_path = tmp_path / "training-summary.json"
    summary_path.write_text('{"best_validation_loss": 1.25}', encoding="utf-8")
    run = FakeTrainingRun("retained-run-id", summary_path)

    assert cnn_optimize._run_id(run) == "retained-run-id"
    assert cnn_optimize._read_validation_score(run) == pytest.approx(1.25)
    assert run.read_keys == ["training_summary"]
