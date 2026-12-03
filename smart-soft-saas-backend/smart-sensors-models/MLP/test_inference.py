"""Exercise saved MLPs and sensor supervision with synthetic hourly streams."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from inference import MLPInference
from utils.fault_simulation import inject_fault
from utils.model_adapters import adapt_for_model
from utils.persistence import create_experiment
from utils.supervision import SupervisionConfig, evaluate_fault_events
from utils.time_series import IndexedSequenceDataset


FINAL_RUNS = {
    "co": "20261130T202442-980bf8e68ffb",
    "nox": "20261130T202450-2bf66cf5bbcf",
    "so2": "20261130T202516-0427a7455046",
    "o3": "20261130T202550-2e0ca6752884",
}
MLP_DIRECTORY = Path(__file__).resolve().parent
DEMO_SUPERVISION = SupervisionConfig(spike_threshold=10.0, persistence_observations=1)


def load_model(gas, **kwargs):
    return MLPInference(MLP_DIRECTORY / "results" / gas / FINAL_RUNS[gas], **kwargs)


def synthetic_stream(engine, hours=36):
    means = dict(zip(engine.feature_names, engine.scaler.feature_scaler_.mean_))
    predictors = {name: "N" if name in engine.dataset.categorical_columns else float(means[name])
                  for name in engine.dataset.feature_columns}
    stream = pd.DataFrame(predictors | {
        "timestamp": pd.date_range("2024-01-01", periods=hours, freq="h"),
        engine.dataset.target_column: 2.0 + np.sin(np.arange(hours)) / 10,
    })
    if engine.dataset.station_column:
        stream["station"] = "demo-a"
    return stream


def send(engine, row, *, received=True, confirmed=False):
    return engine.update(timestamp=row["timestamp"], station=row.get("station"),
                         measurements={name: row[name] for name in engine.dataset.feature_columns},
                         measured_value=row[engine.dataset.target_column], measurement_received=received,
                         confirmed_fault=confirmed)


@pytest.mark.parametrize("gas", FINAL_RUNS)
def test_online_matches_shared_adapter_for_all_gases(gas):
    engine = load_model(gas)
    stream = synthetic_stream(engine, hours=24)
    processed = engine.preprocessor.transform(stream)
    engineered = engine.feature_engineer.transform(processed)
    scaled = engine.scaler.transform(engineered.data)
    reference = IndexedSequenceDataset(scaled, list(engine.feature_names), engine.dataset.target_column, dataset_id=gas)
    batch = next(adapt_for_model(reference, "mlp").iter_batches(1))
    with torch.inference_mode():
        expected = engine.model(torch.from_numpy(batch.inputs)).item()

    before = engine.scaler.feature_scaler_.mean_.copy()
    for index, row in stream.iterrows():
        row[engine.dataset.target_column] = np.nan  # Labels are unnecessary online.
        output = send(engine, row)
        if index < 23:
            assert output["estimated_value"] is None
    assert output["estimated_value"] == pytest.approx(expected)
    assert output["output_source"] == "unavailable"  # Monitor-only is the default.
    np.testing.assert_array_equal(engine.scaler.feature_scaler_.mean_, before)
    with pytest.raises(ValueError, match="strictly increase"):
        send(engine, row)
    row["timestamp"] += pd.Timedelta(hours=2)
    assert send(engine, row)["window_observations"] == 1
    engine.reset()
    assert send(engine, stream.iloc[0])["window_observations"] == 1


def replay(scenario):
    engine = load_model("co", allow_fallback=True, supervision_config=DEMO_SUPERVISION)
    source = synthetic_stream(engine)
    truth = pd.Series(False, index=source.index)
    received = pd.Series(True, index=source.index)
    event = None
    start_index = 26
    if scenario != "normal":
        column = engine.dataset.feature_columns[0] if scenario == "missing_input" else engine.dataset.target_column
        kind = {"missing_target": "missing", "missing_input": "missing", "spike": "spike",
                "confirmed_failure": "disconnection"}[scenario]
        injection = inject_fault(source, column=column, fault_type=kind, start=source.timestamp.iloc[start_index],
                                 duration_hours=1 if kind == "spike" else 3, magnitude=25)
        source, truth, event = injection.modified, injection.fault_mask, injection.event
        received = injection.measurement_received
    records = [send(engine, row, received=bool(received.loc[index]),
                    confirmed=scenario == "confirmed_failure" and bool(truth.loc[index]))
               for index, row in source.iterrows()]
    first = records[start_index]
    assert records[23]["estimated_value"] is not None
    assert (first["sensor_status"], first["output_source"]) == {
        "normal": ("NORMAL", "physical"), "missing_target": ("UNAVAILABLE", "soft_sensor"),
        "missing_input": ("NORMAL", "physical"), "spike": ("SUSPECT", "physical"),
        "confirmed_failure": ("FAULT", "soft_sensor"),
    }[scenario]
    if scenario == "missing_input":
        assert first["missing_features"] and first["estimated_value"] is not None and not first["estimate_available"]
    if scenario == "spike":
        assert "spike_or_step_candidate" in first["fault_type"] and not first["confirmed_fault"]
    scores = evaluate_fault_events(source.timestamp, truth, [row["alarm"] for row in records],
                                   output_available=[row["output_available"] for row in records],
                                   soft_sensor_available=[row["estimate_available"] for row in records])
    return {"scenario": scenario, "event": event, "first_event_or_reference_output": first,
            "event_diagnostics": scores, "records": records}


@pytest.mark.parametrize("scenario", ["normal", "missing_target", "missing_input", "spike", "confirmed_failure"])
def test_supervision_replay(scenario):
    replay(scenario)


def test_negative_estimate_is_reported_but_never_published(monkeypatch):
    engine = load_model("co", allow_fallback=True)
    monkeypatch.setattr(engine.model, "forward", lambda inputs: torch.full((len(inputs),), -1.0))
    for index, row in synthetic_stream(engine, hours=24).iterrows():
        output = send(engine, row, confirmed=index == 23)
    assert output["estimated_value"] == -1 and output["estimate_nonnegative"] is False
    assert output["sensor_status"] == "FAULT" and output["output_source"] == "unavailable"
    with pytest.raises(ValueError, match="diagnostic only"):
        load_model("so2", allow_fallback=True)


def test_prsa_keeps_station_windows_separate():
    engine = load_model("o3")
    for _, row in synthetic_stream(engine, hours=24).iterrows():
        output = send(engine, row)
    other = row.copy()
    other["station"] = "demo-b"
    other["timestamp"] -= pd.Timedelta(hours=2)
    separate = send(engine, other)
    assert output["estimated_value"] is not None
    assert separate["window_observations"] == 1 and separate["estimated_value"] is None


def save_diagnostics():
    scenarios = [replay(name) for name in ("normal", "missing_target", "missing_input", "spike", "confirmed_failure")]
    run = create_experiment("mlp", "co", root=MLP_DIRECTORY / "outputs" / "supervision", synthetic_demo=True,
                            objective="Synthetic online supervision integration checks using the saved CO MLP")
    run.set_status("RUNNING")
    path = run.save_json("supervision_diagnostics", "supervision_diagnostics.json", {
        "synthetic_only": True, "thresholds_scientifically_validated": False,
        "source_evaluation_runs": FINAL_RUNS, "fault_replay_gas": "co", "fallback_enabled_for_demo": True,
        "supervision_configuration": asdict(DEMO_SUPERVISION), "scenarios": scenarios,
    })
    run.set_status("COMPLETED")
    print(path)


if __name__ == "__main__":
    save_diagnostics()
