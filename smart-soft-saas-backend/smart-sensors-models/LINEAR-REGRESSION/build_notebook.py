"""Execute the scientific notebook and export it to standalone HTML."""

from pathlib import Path

from nbclient import NotebookClient
from nbconvert import HTMLExporter
import nbformat
from nbformat.v4 import new_code_cell as code, new_markdown_cell as markdown, new_notebook


def build():
    cells = [
        markdown(r"""# SmartSoft · Linear Regression
## 1. Introduction
A physical analyzer directly measures a gas. A soft sensor estimates that measurement from independent sensor observations. SmartSoft combines such estimates with a supervision policy that tracks physical measurement availability. This study estimates the concentration at hour $t$ from independent observations at hours $t-23$ through $t$. CO and NOx use AirQualityUCI; SO₂ and O₃ use Beijing PRSA."""),
        markdown("## 2. Environment and reproducibility"),
        code("""%matplotlib inline
from pathlib import Path
import json, sys, platform
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'configs/shared_benchmark.json').is_file())
backend = root / 'smart-soft-saas-backend'
model_dir = backend / 'smart-sensors-models/LINEAR-REGRESSION'
sys.path.extend([str(backend), str(model_dir)])
from inference import LinearSensor
from utils.config import get_dataset_config
from utils.data_loader import load_dataset
from utils.persistence import ExperimentRun, read_predictions
from utils.preprocessing import clean_dataset

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def show_png(path):
    display(Image(filename=str(path), width=900))

config = load(root / 'configs/shared_benchmark.json')
ids = dict(co='20261130T220312-47153d6a26b3', nox='20261130T220326-0dcc2fa24450',
           so2='20261130T220419-bf2a37c1fc2b', o3='20261130T220739-bece8c8740e6')
runs = {}
for gas, run_id in ids.items():
    base = model_dir / 'results' / gas
    selected = base / run_id
    if not (selected / 'manifest.json').exists():
        selected = next(path.parent for path in sorted(base.glob('*/manifest.json'), reverse=True)
                        if 'benchmark_replay' in load(path)['artifact_paths'])
    runs[gas] = ExperimentRun(selected)
reports = {gas: load(run.read_artifact('benchmark_replay')) for gas, run in runs.items()}
display(dict(python=platform.python_version(), hardware=runs['co'].manifest['hardware'],
             dependencies={name: version(name) for name in ('numpy','pandas','scikit-learn','scipy','plotly')},
             project='repository root selected by configs/shared_benchmark.json'))
display(config['time_series'])"""),
        markdown("## 3. Dataset exploration\nEach task selects an independent predictor schema and one analyzer target. Beijing PRSA has 12 monitoring stations. Distributions below use observed labels after the shared missing-marker normalization."),
        code("""reports_dir = root / 'datasets/reports'
inspections = {gas: load(reports_dir / f'{gas}_inspection.json') for gas in runs}
display(pd.DataFrame({gas: {k: record[k] for k in ('source','shape','target','target_unit','timestamp_range',
                                                    'missing_target_count','number_of_stations')}
                      for gas, record in inspections.items()}).T)
fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout='constrained')
for gas, ax in zip(runs, axes.flat):
    data, _ = clean_dataset(load_dataset(gas), gas)
    info = inspections[gas]
    target = info['target']
    ax.hist(data[target].dropna(), bins=45)
    ax.set(title=gas.upper(), xlabel=info['target_unit'], ylabel='Observations')
    display(gas.upper(), info['target_descriptive_statistics'], info['missing_values'])
    display(data.groupby(data.timestamp.dt.month)[target].agg(['median','std']).T)
    task = get_dataset_config(gas)
    numerical = [name for name in task.feature_columns if name not in task.categorical_columns]
    training = data.loc[data.timestamp.lt(pd.Timestamp(runs[gas].manifest['split_boundaries']['validation_start']))]
    target_corr = training[numerical + [target]].corr()[target].drop(target)
    display(target_corr.reindex(target_corr.abs().sort_values(ascending=False).index).to_frame('Training Pearson r'))
    if 'station' in data:
        display(data.groupby('station')[target].agg(['size','count','median','std']))
plt.show()
show_png(runs['so2'].read_artifact('so2_train_correlation'))"""),
        markdown("## 4. Data quality and preprocessing\nAirQualityUCI uses −200 for invalid observations and PRSA has missing entries. Shared preprocessing normalizes markers, forward-fills independent inputs for at most three hours within each station and partition, and keeps unavailable labels out of scored windows. The 3-Sigma method uses a mean and standard deviation. Global Hampel uses a median and median absolute deviation. Causal rolling Hampel uses past samples only. The anomaly flags leave measurements in place. References that require fitting use training data. The long Dongsi CO outage cannot be bridged with the three-hour rule."),
        code("""quality = {gas: load(reports_dir / f'preprocessing/{gas}_preprocessing.json') for gas in runs}
for gas, item in quality.items():
    display(gas.upper(), item['causal_fill_diagnostic'])
    show_png(reports_dir / f'preprocessing/figures/{gas}_quality_diagnostics.png')
review = load(reports_dir / 'data_quality_review/so2_review.json')
display(review['reference_policy'], review['methods'])
show_png(reports_dir / 'data_quality_review/figures/so2_station_missing_rates.png')"""),
        markdown("## 5. Feature engineering\nSine and cosine represent cyclic calendar quantities and PRSA wind direction. Optional causal lags and rolling features are disabled in this benchmark."),
        code("""for gas, run in runs.items():
    display(gas.upper(), run.manifest['feature_names'])"""),
        markdown("## 6. Time-series preparation\nThe global split is chronological (70/15/15). Within a partition, each window is isolated to one station. The StandardScaler learns from training inputs only. The final hour supplies the same-hour target. Flattening preserves time order and the canonical feature order."),
        code("""display(pd.DataFrame([dict(gas=gas, partition=name, shape=part['input_shape'],
                           rejection_counts=part['window_rejections'],
                           start=runs[gas].manifest['split_boundaries']['partitions'][name]['interval_start_inclusive'],
                           end=runs[gas].manifest['split_boundaries']['partitions'][name]['interval_end_exclusive'])
                      for gas, report in reports.items() for name, part in report['partitions'].items()]))
display(Markdown('`24 × F hourly matrix` → `ordered flattened vector` → `intercept + weighted sum` → `one concentration`'))"""),
        markdown(r"""## 7. Linear regression theory
$$\widehat y_t=b+\sum_{h=0}^{23}\sum_{j=1}^{F}w_{h,j}x_{t-h,j}.$$
The estimator minimizes the sum of squared training residuals with an intercept. The fitted conditional mean is additive and linear in the standardized inputs. Independent, homoscedastic errors are common assumptions for classical uncertainty estimates. These time series can have serial dependence and changing variance. Collinear lag columns make individual weights unstable, and the estimates are unconstrained."""),
        markdown("## 8. Implemented architecture and configuration"),
        code("""display(pd.DataFrame([dict(gas=gas, inputs=report['fit']['coefficients'], outputs=1,
                           intercept=report['intercept'], rank=report['fit']['matrix_rank'],
                           configuration=runs[gas].manifest['model_hyperparameters'])
                      for gas, report in reports.items()]))
show_png(runs['so2'].read_artifact('coefficient_figure'))"""),
        markdown("## 9. Fitting and optimization\nThe four saved baselines were fitted once by ordinary least squares. This notebook replays them. Hyperparameter optimization and epoch histories are inapplicable to the configured fit."),
        code("""display(pd.DataFrame([dict(gas=gas, train_rmse=report['partitions']['train']['evaluation']['metrics']['rmse'],
                           validation_rmse=report['partitions']['validation']['evaluation']['metrics']['rmse'],
                           fit_seconds=report['fit']['timing']['total_duration_seconds'],
                           checkpoint_bytes=report['fit']['checkpoint_bytes'])
                      for gas, report in reports.items()]))"""),
    ]
    notes = {
        "co": "CO retained positive test R² with positive mean residual, indicating average underestimation.",
        "nox": "NOx retained positive test R². Its ppb errors apply only to this pollutant and unit.",
        "so2": "SO₂ test R² was negative. The test mean declined relative to training, while predictions averaged 19.72 µg/m³ versus 10.62 µg/m³ measured. Prediction spread also increased relative to the measured spread.",
        "o3": "O₃ retained positive test R² despite a decline from validation. Station-level results are shown separately.",
    }
    for section, (gas, note) in enumerate(notes.items(), 10):
        cells.extend([
            markdown(f"## {section}. {gas.upper()} evaluation\n{note}"),
            code(f"""gas = {gas!r}
run = runs[gas]
display(pd.DataFrame(load(run.read_artifact('verified_metrics_summary'))))
timing = reports[gas]['timing']
display(pd.DataFrame({{key: {{'latency_ms': value['average_call_latency_seconds'] * 1000,
                             'samples_per_second': value['samples_per_second']}}
                      for key, value in timing.items() if isinstance(value, dict)}}).T)
show_png(run.read_artifact('test_regression_figure'))
if 'station_metrics' in run.manifest['artifact_paths']:
    stations = load(run.read_artifact('station_metrics'))['test']
    display(pd.DataFrame({{name: {{'RMSE': item['metrics']['rmse'], 'R²': item['metrics']['r2'],
                                  'Coverage': item['valid_pair_coverage']}}
                          for name, item in stations['per_station'].items()}}).T)
    display(reports[gas]['station_rmse_extremes'])
    show_png(run.read_artifact('test_station_errors'))
    show_png(run.read_artifact('validation_station_example'))"""),
        ])
    cells.extend([
        markdown("## 14. Cross-task comparison\nRange-normalized RMSE uses a task- and partition-specific measured range. R² and Pearson correlation answer different questions about calibration and co-movement. Timing is local CPU timing."),
        code("""comparison = model_dir / 'results/comparison'
table = pd.read_csv(comparison / 'metrics.csv')
table['fit_seconds'] = table.dataset_id.map({k: v['fit']['timing']['total_duration_seconds'] for k,v in reports.items()})
table['single_latency_ms'] = table.dataset_id.map({k: v['timing']['single_estimator_call']['average_call_latency_seconds']*1000 for k,v in reports.items()})
display(table[['dataset_id','partition','sample_count','coverage','nrmse','r2','pearson_r','fit_seconds','single_latency_ms']])
show_png(comparison / 'comparison.png')"""),
        markdown("## 15. Interactive animations\nThese offline HTML files use limited chronological display intervals. Official metrics use every eligible evaluation sample."),
        code("""for gas, run in runs.items():
    keys = ['test_animation_measured_predicted','test_animation_residuals','supervision_disconnection_animation',
            'supervision_disconnection_gif']
    links = [f"[{key}](../{run.read_artifact(key).relative_to(model_dir).as_posix()})" for key in keys]
    display(Markdown(f"**{gas.upper()}** · " + " · ".join(links)))"""),
        markdown(r"""## 16. Sensor supervision experiments
The shared two-sided CUSUM standardizes residuals against an earlier validation calibration interval, $z=(r-\mu)/\sigma$. One accumulated statistic tracks positive changes and another tracks negative changes. All 24 fault injections affect copies of validation analyzer readings. The original predictions come from the four trained estimators. Episode metrics measure simulated faults. Statistical suspicion alone leaves the physical reading in place. A missing analyzer can fall back to an available, nonnegative model estimate. These replays do not establish field performance."""),
        code("""fault_rows = []
for gas, run in runs.items():
    study = load(run.read_artifact('fault_experiments'))
    for kind, item in study['faults'].items():
        event = item['evaluation']
        fault_rows.append(dict(gas=gas, fault=kind, precision=event['precision'], recall=event['recall'],
                               f1=event['f1'], false_alarms=event['false_positive_alarm_events'],
                               delay_hours=event['mean_detection_delay_hours'], recovery_hours=event['recovery_delays_hours'],
                               soft_availability=event['soft_sensor_availability'],
                               fault_hours_with_soft_output=item['fault_hours_with_soft_output']))
display(pd.DataFrame(fault_rows))
show_png(runs['so2'].read_artifact('supervision_disconnection_plot'))"""),
        markdown("## 17. Inference demonstration\nReplay an official CO test endpoint with only independent raw inputs. The reference is displayed for comparison after inference."),
        code("""run = runs['co']
sensor = LinearSensor(run.directory)
row = read_predictions(run).query("partition == 'test'").iloc[0]
lower = pd.Timestamp(run.manifest['split_boundaries']['test_start'])
raw = load_dataset('co')
history = raw.loc[raw.timestamp.between(max(lower, row.timestamp - pd.Timedelta(hours=26)), row.timestamp)]
inputs = history.drop(columns=sensor.dataset.target_column)
estimate = sensor.predict_batch([inputs])[0]
assert estimate['prediction_available']
np.testing.assert_allclose(estimate['predicted'], row.predicted, atol=1e-8)
display(dict(timestamp=estimate['timestamp'], input_dimensions=(1,sensor.model.n_features_in_),
             actual=row.actual, predicted=estimate['predicted'], residual=row.actual-estimate['predicted'],
             unit=estimate['target_unit']))"""),
        markdown("## 18. Conclusion and limitations\nThe model is a reproducible benchmark with portable fitted preprocessing. CO, NOx and O₃ had positive test R², while SO₂ had negative test R². Missing inputs and labels restrict eligible coverage, and a finite output can still be physically implausible. PRSA fitting needs a full dense input matrix, while prediction can be batched. The supervision study covers selected simulated validation scenarios. A DHT11 measures temperature and humidity alone and cannot supply the complete trained feature schema."),
    ])
    directory = Path(__file__).resolve().parent / "notebooks"
    directory.mkdir(exist_ok=True)
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })
    executed = NotebookClient(notebook, timeout=300, resources={"metadata": {"path": str(directory)}}).execute()
    stem = "Linear_Regression_Complete_Analysis"
    nbformat.write(executed, directory / f"{stem}.ipynb")
    html, _ = HTMLExporter().from_notebook_node(executed)
    (directory / f"{stem}.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
