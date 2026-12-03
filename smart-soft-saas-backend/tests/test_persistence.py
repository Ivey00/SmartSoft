"""Direct, synthetic-fixture tests for shared experiment persistence contracts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from utils._chart_data import chart_ready_data, segmented_groups
from utils.config import get_dataset_config
from utils.persistence import (
    ExperimentRun,
    create_experiment,
    discover_runs,
    export_experiment_index,
    list_available_datasets,
    read_history,
    read_predictions,
)
from utils.result_schema import (
    MODEL_DIRECTORIES,
    RUN_STATUSES,
    SCHEMA_VERSION,
    safe_artifact_path,
    safe_component,
    validate_history,
    validate_manifest,
    validate_predictions,
)


@pytest.fixture
def run(tmp_path):
    return create_experiment(
        "cnn", "co", root=tmp_path, run_id="unit-run",
        synthetic_demo=True, objective="Persistence unit fixture",
    )


def valid_manifest(**updates):
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": "unit-run",
        "model_id": "cnn",
        "dataset_id": "co",
        "created_at": "2026-01-01T00:00:00+00:00",
        "status": "CREATED",
        "random_seed": 7,
        "python_version": "3.12",
        "dependency_versions": {},
        "hardware": {},
        "git": {},
        "raw_dataset_hashes": {},
        "feature_names": ["temperature"],
        "target_name": "co_target",
        "target_unit": "mg/m3",
        "sampling_frequency": "1h",
        "window_size": 4,
        "prediction_horizon": 0,
        "split_boundaries": None,
        "preprocessing_configuration": None,
        "feature_configuration": None,
        "scaling_configuration": None,
        "model_hyperparameters": None,
        "training_configuration": None,
        "artifact_paths": {},
        "synthetic_demo": False,
        "objective": "Unit test",
    }
    manifest.update(updates)
    return manifest


def prediction_frame(dataset_id="co", model_id="cnn", target_unit="mg/m3", station=None):
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=2, freq="h"),
        "dataset_id": [dataset_id] * 2,
        "model_id": [model_id] * 2,
        "partition": ["validation"] * 2,
        "actual": [1.0, 2.0],
        "predicted": [0.8, 2.2],
        "target_unit": [target_unit] * 2,
        "sample_id": ["sample-1", "sample-2"],
    })
    if station is not None:
        frame["station"] = station
    return frame


def real_run_manifest(directory, *, run_id, dataset_id="co", model_id="cnn", status="COMPLETED"):
    directory.mkdir(parents=True)
    manifest = valid_manifest(
        run_id=run_id, dataset_id=dataset_id, model_id=model_id, status=status,
        target_name=get_dataset_config(dataset_id).target_column,
        target_unit=get_dataset_config(dataset_id).target_unit,
        synthetic_demo=False,
    )
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return ExperimentRun(directory)


@pytest.mark.parametrize("value", ["cnn", "run-01", "unit.model", "A_1"])
def test_safe_component_accepts_portable_components(value):
    assert safe_component(value) == value


@pytest.mark.parametrize(
    "value",
    ["", ".", "..", "../escape", "/absolute", r"C:\temp\run", "nested/path", "CON", "nul.txt", "ends."],
)
def test_safe_component_rejects_unsafe_or_reserved_values(value):
    with pytest.raises(ValueError):
        safe_component(value)


def test_safe_artifact_path_accepts_relative_portable_path(tmp_path):
    resolved = safe_artifact_path(tmp_path, "checkpoints/model.pt")
    assert resolved == (tmp_path / "checkpoints" / "model.pt").resolve()


@pytest.mark.parametrize("relative", ["/rooted/file", "../escape", "a/../../escape", r"..\escape", r"C:\temp\file"])
def test_safe_artifact_path_rejects_absolute_and_traversal_paths(tmp_path, relative):
    with pytest.raises(ValueError):
        safe_artifact_path(tmp_path, relative)


def test_safe_artifact_path_rejects_symlink_traversal(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    link = root / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"Directory symlinks are unavailable in this environment: {error}")
    with pytest.raises(ValueError, match="escapes"):
        safe_artifact_path(root, "linked/secret.json")


def test_validate_manifest_accepts_valid_manifest():
    manifest = valid_manifest()
    assert validate_manifest(manifest) is manifest


def test_validate_manifest_rejects_missing_required_field():
    manifest = valid_manifest()
    del manifest["objective"]
    with pytest.raises(ValueError, match="missing required"):
        validate_manifest(manifest)


@pytest.mark.parametrize(
    "updates",
    [
        {"schema_version": "99"},
        {"status": "PAUSED"},
        {"run_id": "../escape"},
        {"model_id": "unknown-model"},
        {"dataset_id": "unknown-dataset"},
        {"random_seed": -1},
        {"feature_names": ["temperature", "temperature"]},
        {"feature_names": ["co_target"]},
        {"window_size": 0},
        {"prediction_horizon": -1},
        {"artifact_paths": {"model": "../outside.pt"}},
    ],
)
def test_validate_manifest_rejects_invalid_contracts(updates):
    with pytest.raises((ValueError, TypeError)):
        validate_manifest(valid_manifest(**updates))


def test_validate_predictions_accepts_valid_frame_and_adds_derived_fields():
    validated = validate_predictions(prediction_frame(), valid_manifest())
    assert validated.station.isna().all()
    assert validated.residual.tolist() == pytest.approx([0.2, -0.2])
    assert validated.absolute_error.tolist() == pytest.approx([0.2, 0.2])
    assert validated.prediction_available.tolist() == [True, True]


@pytest.mark.parametrize(
    "mutate, error",
    [
        (lambda frame: frame.drop(columns="actual"), ValueError),
        (lambda frame: frame.assign(predicted=["bad", "bad"]), TypeError),
        (lambda frame: frame.assign(timestamp=[None, None]), ValueError),
        (lambda frame: frame.assign(partition=["validation", "unknown"]), ValueError),
        (lambda frame: frame.assign(sample_id=["duplicate", "duplicate"]), ValueError),
        (lambda frame: frame.assign(residual=[0.0, 0.0]), ValueError),
    ],
)
def test_validate_predictions_rejects_invalid_columns_or_values(mutate, error):
    with pytest.raises(error):
        validate_predictions(mutate(prediction_frame()))


@pytest.mark.parametrize(
    "manifest",
    [
        valid_manifest(dataset_id="nox"),
        valid_manifest(model_id="mlp"),
        valid_manifest(target_unit="ppb"),
    ],
    ids=["dataset-mismatch", "model-mismatch", "unit-mismatch"],
)
def test_validate_predictions_rejects_manifest_mismatch(manifest):
    with pytest.raises(ValueError, match="disagrees"):
        validate_predictions(prediction_frame(), manifest)


@pytest.mark.parametrize("dataset_id", ["so2", "o3"])
def test_validate_predictions_requires_station_for_prsa(dataset_id):
    manifest = valid_manifest(dataset_id=dataset_id)
    with pytest.raises(ValueError, match="require station"):
        validate_predictions(prediction_frame(dataset_id=dataset_id), manifest)
    frame = prediction_frame(dataset_id=dataset_id, station=["A", "A"])
    assert validate_predictions(frame, manifest).station.tolist() == ["A", "A"]


def test_validate_history_accepts_valid_history_and_optional_validation_loss():
    history = validate_history(pd.DataFrame({
        "epoch": [0, 1], "train_loss": [1.0, 0.5],
    }))
    assert history.validation_loss.isna().all()


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"epoch": [0], "other": [1.0]}),
        pd.DataFrame({"epoch": [0, 0], "train_loss": [1.0, 0.5]}),
        pd.DataFrame({"epoch": [1, 0], "train_loss": [1.0, 0.5]}),
        pd.DataFrame({"epoch": [0.5], "train_loss": [1.0]}),
        pd.DataFrame({"epoch": [0], "train_loss": [np.inf]}),
        pd.DataFrame({"epoch": [0], "train_loss": [1.0], "learning_rate": [-0.1]}),
        pd.DataFrame({"epoch": [0], "train_loss": [1.0], "is_best_epoch": [1]}),
    ],
)
def test_validate_history_rejects_invalid_values(frame):
    with pytest.raises((ValueError, TypeError)):
        validate_history(frame)


def test_experiment_run_create_json_prediction_history_metrics_and_report(run):
    assert run.manifest["status"] == "CREATED"
    assert json.loads((run.directory / "manifest.json").read_text(encoding="utf-8"))["run_id"] == "unit-run"
    config = run.read_artifact("configuration")
    assert json.loads(config.read_text(encoding="utf-8"))["model_hyperparameters"] is None

    predictions = prediction_frame(target_unit=run.manifest["target_unit"])
    run.save_predictions(predictions)
    read_back = read_predictions(run)
    assert read_back.sample_id.tolist() == ["sample-1", "sample-2"]
    assert read_back.residual.tolist() == pytest.approx([0.2, -0.2])

    history = pd.DataFrame({"epoch": [0, 1], "train_loss": [1.0, 0.5],
                            "validation_loss": [1.2, 0.6], "is_best_epoch": [False, True]})
    run.save_history(history)
    pd.testing.assert_frame_equal(read_history(run)[history.columns], history)

    metrics = {"validation": {
        "dataset_id": "co", "target_unit": run.manifest["target_unit"], "mae": 0.2,
    }}
    run.save_metrics(metrics)
    assert json.loads(run.read_artifact("metrics").read_text(encoding="utf-8")) == metrics

    report = run.generate_report()
    assert report.name == "report.md"
    assert "VALIDATION metrics" in report.read_text(encoding="utf-8")


def test_experiment_run_joblib_and_torch_checkpoint_round_trip(run):
    run.save_joblib({"weights": [1, 2]}, "checkpoints/model.joblib", key="joblib_model")
    assert run.load_joblib("joblib_model") == {"weights": [1, 2]}
    state = {"weight": torch.tensor([1.0, 2.0]), "bias": torch.tensor([0.5])}
    run.save_torch_checkpoint(state, architecture_configuration={"layers": 1})
    checkpoint = run.load_torch_checkpoint()
    assert torch.equal(checkpoint["state_dict"]["weight"], state["weight"])
    assert checkpoint["architecture_configuration"] == {"layers": 1}


def test_experiment_run_saves_preparation_artifacts(run):
    class PreparedFixture:
        dataset_id = "co"

        def save_artifacts(self, folder):
            folder.mkdir(parents=True)
            (folder / "scaler.json").write_text('{"method":"standard"}', encoding="utf-8")

    run.save_preparation(PreparedFixture())
    key = next(key for key in run.manifest["artifact_paths"] if key.startswith("preprocessing_"))
    assert json.loads(run.read_artifact(key).read_text(encoding="utf-8")) == {"method": "standard"}
    with pytest.raises(FileExistsError, match="already exist"):
        run.save_preparation(PreparedFixture())


def test_experiment_run_hash_verification_detects_modified_artifact(run):
    artifact = run.save_json("sample", "artifacts/sample.json", {"value": 1})
    artifact.write_text('{"value":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        run.read_artifact("sample")
    assert run.read_artifact("sample", verify_hash=False) == artifact


def test_experiment_run_rejects_missing_artifacts_and_unsafe_paths(run):
    with pytest.raises(FileNotFoundError):
        run.read_artifact("missing")
    with pytest.raises(ValueError):
        run.register_artifact("escape", "../escape.json")
    artifact = run.save_json("sample", "artifacts/sample.json", {"value": 1})
    artifact.unlink()
    with pytest.raises(FileNotFoundError):
        run.read_artifact("sample")


def test_experiment_run_status_transitions_and_terminal_lock(run):
    run.set_status("RUNNING")
    assert run.manifest["status"] == "RUNNING"
    run.set_status("COMPLETED")
    with pytest.raises(ValueError, match="cannot be reopened"):
        run.set_status("RUNNING")
    with pytest.raises(ValueError, match="Invalid run status"):
        run.set_status("UNKNOWN")


def test_experiment_run_rejects_tampered_unsafe_manifest_artifact_path(run):
    manifest_path = run.directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifact_paths"]["escape"] = "../outside.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        ExperimentRun(run.directory)


def test_create_experiment_rejects_model_or_dataset_mismatch(tmp_path):
    with pytest.raises(ValueError, match="Synthetic demonstrations require"):
        create_experiment("cnn", "co", root=None, synthetic_demo=True)
    with pytest.raises(ValueError, match="identity disagrees"):
        create_experiment(
            "cnn", "co", root=tmp_path, synthetic_demo=True,
            prepared=type("Prepared", (), {"dataset_id": "nox"})(),
        )


def test_discovery_readers_dataset_list_and_index_export(tmp_path):
    cnn_dir = tmp_path / MODEL_DIRECTORIES["cnn"] / "results" / "co" / "real-run"
    real = real_run_manifest(cnn_dir, run_id="real-run")
    real.save_predictions(prediction_frame(
        dataset_id="co", target_unit=real.manifest["target_unit"],
    ))
    real.save_history(pd.DataFrame({"epoch": [0], "train_loss": [1.0]}))

    synthetic = create_experiment(
        "cnn", "demo", root=tmp_path, run_id="demo-run", synthetic_demo=True,
    )
    default_runs = discover_runs(tmp_path)
    assert [item["run_id"] for item in default_runs] == ["real-run"]
    all_runs = discover_runs(tmp_path, include_synthetic=True)
    assert {item["run_id"] for item in all_runs} == {"real-run", "demo-run"}
    assert list_available_datasets(tmp_path) == ["co"]
    assert read_predictions(real).dataset_id.tolist() == ["co", "co"]
    assert read_history(real).train_loss.tolist() == [1.0]

    destination = tmp_path / "exports" / "index.json"
    exported = export_experiment_index(tmp_path, destination)
    index = json.loads(exported.read_text(encoding="utf-8"))
    assert [item["run_id"] for item in index["runs"]] == ["real-run"]
    with pytest.raises(FileExistsError, match="already exists"):
        export_experiment_index(tmp_path, destination)


def test_chart_data_serialization_and_segmentation_are_station_aware():
    frame = pd.concat([
        prediction_frame(station=["A", "A"]),
        prediction_frame(station=None).assign(
            timestamp=pd.date_range("2024-01-01 04:00", periods=2, freq="h"),
            sample_id=["sample-3", "sample-4"],
            station=["A", "A"],
        ),
    ], ignore_index=True)
    records = chart_ready_data(frame)
    assert len(records) == 4
    json.dumps(records)
    groups = segmented_groups(frame, ["actual", "predicted"])
    assert [len(group) for group in groups] == [2, 2]
