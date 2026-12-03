"""Build, execute and export the scientific notebook from saved artifacts."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


folder = Path(__file__).resolve().parent / "notebooks"
cells = []


def section(title, prose, code=None):
    cells.append(nbformat.v4.new_markdown_cell(f"## {title}\n\n{prose}"))
    if code:
        cells.append(nbformat.v4.new_code_cell(code.strip()))


section("1. Introduction", """SmartSoft estimates a gas concentration at the **current** hour from independent sensors and their recent history. A physical instrument makes the reference measurement; a soft sensor computes an estimate. This MLP study covers four tasks from two sources. All figures and scores below are derived from saved runs or explicitly controlled validation experiments.""")
section("2. Environment and reproducibility", """The seed, chronological split and preprocessing settings are controlled by the shared benchmark. Notebook execution loads trained checkpoints and recorded results.""", '''
from pathlib import Path
import sys, json, platform
from importlib.metadata import version
from IPython.display import display, Image, Markdown

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "configs/shared_benchmark.json").is_file())
BACKEND = ROOT / "smart-soft-saas-backend"
MLP = BACKEND / "smart-sensors-models/MLP"
for path in (BACKEND, MLP):
    sys.path.insert(0, str(path))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils.config import get_dataset_config
from utils.data_loader import load_dataset
from utils.preprocessing import clean_dataset
from utils.persistence import ExperimentRun, read_predictions, read_history
from inference import MLPInference

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

benchmark = load_json(ROOT / "configs/shared_benchmark.json")
comparison = load_json(MLP / "results/comparison/summary.json")
summary = pd.DataFrame(comparison["rows"])
gases = benchmark["datasets"]
final = {row.gas: ExperimentRun(MLP / "results" / row.gas / row.test_run)
         for row in summary.query("partition == 'test'").itertuples()}
study = {row.gas: ExperimentRun(MLP / "results" / row.gas / row.study_run)
         for row in summary.query("partition == 'validation'").itertuples()}
display({"python": platform.python_version(), "dependencies": {k: version(k) for k in ("torch", "pandas", "numpy", "scikit-learn")},
         "hardware": load_json(study["co"].read_artifact("timing"))["single"]["hardware"],
         "model_directory": MLP.relative_to(ROOT).as_posix(), "benchmark": benchmark,
         "original_csv_hashes_verified": comparison["raw_files_verified"]})
''')
section("3. Dataset exploration", """AirQualityUCI supplies CO and NOx. Beijing PRSA supplies SO₂ and O₃. These descriptive observations contextualize the benchmark and were not used to tune the model. Pearson correlations are descriptive associations.""", '''
cleaned = {}
for gas in gases:
    spec = get_dataset_config(gas)
    raw = load_dataset(gas)
    data, _ = clean_dataset(raw, gas)
    cleaned[gas] = data
    label = spec.target_column
    display(Markdown(f"### {gas.upper()} | {spec.source_name} | {label} ({spec.target_unit})"))
    display({"shape": raw.shape, "first": data.timestamp.min().isoformat(), "last": data.timestamp.max().isoformat(),
             "numeric_and_categorical_predictors": spec.feature_columns})
    display(data[label].describe().to_frame("target distribution"))
    figure, axis = plt.subplots(figsize=(6, 3), layout="constrained")
    data[label].dropna().hist(ax=axis, bins=35)
    axis.set(xlabel=f"{label} ({spec.target_unit})", ylabel="Observations", title="Observed target distribution")
    display(figure)
    plt.close(figure)
    columns = [*spec.feature_columns, label]
    display(data[columns].isna().mean().rename("missing fraction").to_frame())
    display(data[columns].corr(numeric_only=True)[label].drop(label).rename("Pearson r with target").to_frame())
    display(data.groupby(data.timestamp.dt.hour)[label].mean().to_frame("mean target by hour").T)
    if spec.station_column:
        display(data.groupby("station")[label].agg(["size", "count", "mean", "std"]))
    display(Image(filename=str(ROOT / "datasets/reports/data_quality_review/figures" / f"{gas}_time_series.png"), width=780))
''')
section("4. Data quality and preprocessing", """The shared loader normalizes source-specific invalid markers. Independent inputs can be forward-filled for up to three consecutive hours within one station and partition. Missing targets remain unavailable. Three-sigma uses a fitted global mean and standard deviation. Global Hampel uses a fitted median and scaled median absolute deviation. Rolling Hampel builds its reference from prior observations only. Benchmark flags are diagnostic, and train-fitted statistics are never fitted on validation or test. At Dongsi, the shared audit found a 1,517-hour CO input outage, well beyond the fill limit.""", '''
for gas in gases:
    meta = load_json(final[gas].read_artifact("preprocessing_metadata"))
    print(gas, meta["preprocessing_configuration"])
    display(pd.DataFrame({p: v["exclusive_rejections"] for p, v in meta["partitions"].items()}))
    display(Image(filename=str(ROOT / "datasets/reports/preprocessing/figures" / f"{gas}_quality_diagnostics.png"), width=760))
''')
section("5. Feature engineering", """Sine/cosine pairs encode hour, weekday and month without discontinuities at period boundaries. PRSA also uses two components for wind direction. Optional causal lag and rolling features are disabled for the fixed comparison.""", '''
for gas in gases:
    names = final[gas].manifest["feature_names"]
    display(pd.DataFrame({"position": range(1, len(names)+1), f"{gas.upper()} predictor": names}).T)
''')
section("6. Time-series preparation", """The shared pipeline applies a chronological 70/15/15 split, scales with training-fitted statistics, and builds causal windows of 24 hourly rows with stride 1 and horizon 0. No window crosses a station or partition. The flattened input has 336 or 432 values. The study rechecked test sample identifiers and original target values against the prepared benchmark.""", '''
rows = []
for gas in gases:
    meta = load_json(final[gas].read_artifact("preprocessing_metadata"))
    for partition, info in meta["partitions"].items():
        boundary = meta["split"]["partitions"][partition]
        rows.append(dict(gas=gas, partition=partition, accepted=info["sequences"], observations=info["observations"],
                         start=boundary["interval_start_inclusive"], end_exclusive=boundary["interval_end_exclusive"],
                         shape=info["shape"]))
display(pd.DataFrame(rows))
''')
section("7. MLP theory", r"""
`24 hourly rows → ordered vector x → dense + ReLU → dense + ReLU → scalar concentration`

A dense layer maps inputs through weights and a bias. Forward propagation is

$$h_1=\max(0,W_1x+b_1),\quad h_2=\max(0,W_2h_1+b_2),\quad \hat y=W_3h_2+b_3.$$

The mean squared error is $L=n^{-1}\sum_i (y_i-\hat y_i)^2$. Backpropagation applies the chain rule to compute gradients, and Adam uses them to update the weights. A dense network can learn nonlinear sensor relationships but has no temporal weight sharing and its linear output permits negative values.
""")
section("8. Implemented architecture and configuration", """The baseline uses 64 and 32 hidden neurons. The selected widths vary by task. The implementation uses ReLU, a linear scalar output, MSELoss and Adam, without dropout or explicit weight decay.""", '''
for gas in gases:
    print(gas, final[gas].manifest["model_hyperparameters"],
          final[gas].manifest["training_configuration"], "trainable parameters:",
          load_json(study[gas].read_artifact("timing"))["parameters"])
''')
section("9. Training and optimization", """Validation MSE alone determines the checkpoint and configuration. Existing runs were reused. Timings below include training and validation loops and exclude preparation. Learning rates in the curves are the recorded constant run settings.""", '''
for gas in gases:
    source = next((MLP / "results" / gas).glob("*/optimization_summary.json"))
    report = load_json(source)
    display(pd.DataFrame(report["trials"])[["configuration_id", "best_epoch", "epochs_completed", "early_stopping_epoch",
                                           "best_validation_loss", "improvement_percent", "training_and_validation_seconds"]])
    display(Image(filename=str(study[gas].read_artifact("figures_training_png")), width=780))
''')
notes = {
    "co": "Test R² is high for the accepted CO windows, with a small overestimation bias.",
    "nox": "The positive mean residual indicates systematic underestimation on the test period.",
    "so2": "A negative test R² indicates higher squared error than the test-mean reference. The model remains diagnostic only.",
    "o3": "The global test R² is high, although performance varies across the 12 stations and some estimates are negative.",
}
for number, gas in enumerate(("co", "nox", "so2", "o3"), 10):
    section(f"{number}. {gas.upper()} evaluation", notes[gas], f'''
gas = {gas!r}
display(summary.query("gas == @gas").drop(columns=["study_run", "test_run", "selected_run"]))
display(Image(filename=str(final[gas].read_artifact("test_regression_figure")), width=880))
if gas in ("so2", "o3"):
    for run, key in ((study[gas], "validation_station_metrics"), (final[gas], "test_station_metrics")):
        detail = load_json(run.read_artifact(key))
        stations = pd.DataFrame({{name: value["metrics"] | {{"coverage": value["valid_pair_coverage"]}}
                                 for name, value in detail["per_station"].items()}}).T.sort_values("rmse")
        display(stations)
        print("Best / worst station by RMSE:", stations.index[0], stations.index[-1])
        display(pd.Series(detail["macro_average_station_metrics"], name="station macro-average").to_frame())
    display(Image(filename=str(final[gas].read_artifact("test_station_figure")), width=760))
    display(Image(filename=str(study[gas].read_artifact("figures_station_example_png")), width=800))
''')
section("14. Cross-task comparison", """Raw MAE and RMSE use task-specific units. Dimensionless R², Pearson r and NRMSE can be displayed side by side. NRMSE uses each partition's own observed range. CPU latency measures prebuilt tensors and excludes preprocessing and transport.""", '''
display(summary[["gas", "partition", "samples", "coverage", "nrmse", "r2", "pearson_r", "training_seconds",
                 "single_ms", "batch_ms", "inference_seconds", "samples_per_second", "parameters", "checkpoint_bytes"]])
display(Image(filename=str(MLP / "results/comparison/normalized_comparison.png"), width=850))
''')
section("15. Interactive animations", """Open the links beside the notebook or HTML export. Timeline subsampling is only for display. PRSA animations each show one station.""", '''
for gas in gases:
    links = []
    for run, key, label in ((final[gas], "test_predictions_animation", "Predictions"),
                            (final[gas], "test_residuals_animation", "Residuals"),
                            (study[gas], "animations_training_html", "Training progression"),
                            (study[gas], "fault_disconnection_html", "Supervision")):
        relative = "../" + run.read_artifact(key).relative_to(MLP).as_posix()
        links.append(f"[{label}]({relative})")
    display(Markdown(f"**{gas.upper()}** · " + " · ".join(links)))
''')
section("16. Sensor supervision experiments", """Faults are injected into copies of real validation measurements. CUSUM uses training residual mean and scale, with explicitly illustrative k=0.5 and h=5. The residual threshold is a validation quantile. Fault annotations are used for scoring, not supplied as external confirmation. Statistical evidence may lead to suspicion. SO₂ estimates are withheld from fallback. An event may remain undetected if independent inputs fail health checks. The experiments do not establish real sensor-failure performance.""", '''
rows = []
for gas in gases:
    result = load_json(study[gas].read_artifact("supervision"))
    for kind, entry in result["experiments"].items():
        values = entry["diagnostics"]
        rows.append({"gas": gas, "station": result["station"], "fault": kind,
                     **{key: values[key] for key in ("precision", "recall", "f1", "false_positive_alarm_events",
                         "mean_detection_delay_hours", "recovery_delays_hours", "soft_sensor_availability")},
                     "published_sources": entry["source_counts"]})
    display(Image(filename=str(study[gas].read_artifact("fault_disconnection_png")), width=770))
display(pd.DataFrame(rows))
''')
section("17. Inference demonstration", """The endpoint's physical concentration is withheld from inference. It is read afterward to compute the residual for this validation example.""", '''
gas = "co"
engine = MLPInference(final[gas].directory)
spec = engine.dataset
validation = read_predictions(study[gas])
raw = cleaned[gas].set_index("timestamp")
for row in validation.itertuples():
    hours = pd.date_range(end=row.timestamp, periods=24, freq="h")
    packet_values = raw.reindex(hours)[list(spec.feature_columns)]
    if packet_values.notna().all().all():
        break
result = engine.update_many({"timestamp": moment, "measurements": values.to_dict()}
                            for moment, values in packet_values.iterrows())[-1]
assert result["prediction_available"]
display(dict(timestamp=result["timestamp"], input_shape=(1, engine.model.input_dim), actual=row.actual,
             predicted=result["estimated_value"], residual=row.actual-result["estimated_value"], unit=result["target_unit"]))
''')
section("18. Conclusion and limitations", """The MLP runs on CPU and loads its four fitted artifacts without training. CO and O₃ were stronger on their test periods; NOx has a substantial positive residual bias and SO₂ has negative global R². Accepted-window coverage excludes incomplete or unsupported raw observations. Negative predictions are reported and barred from fallback. The fault study uses a single bounded validation interval per task, with no independent physical outage validation. DHT11 temperature and humidity alone cannot supply the complete feature schema. Future integration needs validated sensor units, clock alignment, a deployment-specific recovery policy and independent validation.""")
notebook = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
folder.mkdir(exist_ok=True)
executed = NotebookClient(notebook, timeout=300, resources={"metadata": {"path": str(folder)}}).execute()
path = folder / "MLP_Complete_Analysis.ipynb"
nbformat.write(executed, path)
body, _ = HTMLExporter().from_notebook_node(executed)
path.with_suffix(".html").write_text(body, encoding="utf-8")
print(path, path.with_suffix(".html"))
