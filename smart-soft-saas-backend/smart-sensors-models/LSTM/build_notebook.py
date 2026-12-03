"""Generate the scientific notebook structure; execution is a separate explicit stage."""
from config import HERE, TASKS
import nbformat as nbf

def build():
    cells=[]
    def md(text): cells.append(nbf.v4.new_markdown_cell(text))
    def code(text): cells.append(nbf.v4.new_code_cell(text))
    md(r'''# SmartSoft: complete LSTM soft-sensor study

## 1. Introduction

An intelligent sensor combines measurement, processing and health assessment. A physical sensor measures a quantity directly. A soft sensor estimates it using independent measured inputs and a fitted model. It can provide diagnostic redundancy when a target sensor is unavailable, provided its required inputs remain healthy.

Four regression tasks arise from **two original sources**: AirQualityUCI supplies CO and NOx; Beijing PRSA supplies SO2 and O3 across 12 stations. These are separate regressors with separate physical units, not a joint classification problem.

The same-hour objective is
\[
\hat y_{s,t}=f_\theta(X_{s,t-23:t}),\qquad
\theta^*=\arg\min_\theta \frac1N\sum_{(s,t)\in\mathcal T}(y_{s,t}-f_\theta(X_{s,t-23:t}))^2.
\]
The input includes current independent readings; the target gas is excluded from its own inputs. Horizon zero estimates the current hour, rather than forecasting a future hour. LSTMs learn a temporal representation of the 24-hour context. Their suitability must be assessed using held-out results, not assumed from architecture alone.

This notebook loads saved results by default. It never fabricates a missing checkpoint or retrains implicitly.''')
    md('## 2. Environment and reproducibility\n\nThe existing project virtual environment is used. Seed 42, deterministic PyTorch algorithms, deterministic cuDNN and independent window states are recorded. Results may still differ across hardware, library versions and platforms.')
    code('''from pathlib import Path
import sys, os, platform, json
location = Path.cwd().resolve()
LSTM = next((p for p in (location, *location.parents) if (p / 'notebook_support.py').is_file()), None)
if LSTM is None:
    root = next(p for p in (location, *location.parents) if (p / 'configs/shared_benchmark.json').is_file())
    LSTM = root / 'smart-soft-saas-backend/smart-sensors-models/LSTM'
sys.path.insert(0, str(LSTM))
import config
from config import ROOT, TASKS, TrainingConfig, benchmark, setup
setup(TrainingConfig())
import torch, numpy as np, pandas as pd
from IPython.display import display, Markdown, Image, IFrame
from dataclasses import asdict
from notebook_support import selected_runs, comparison, exploration, show_evaluation, diagrams
runs = selected_runs()
display(pd.DataFrame([dict(python=platform.python_version(), torch=torch.__version__, cpu=os.cpu_count(), cuda=torch.cuda.is_available(), seed=42, root=str(ROOT), lstm=str(LSTM))]))
display(pd.DataFrame([asdict(benchmark())]))
display(pd.DataFrame([dict(dataset=t, status=r.manifest['status'], run=r.directory.name) for t,r in runs.items()]))
RUN_TRAINING = False  # Explicit opt-in; default presentation never retrains.
if RUN_TRAINING:
    from train import train
    for task in TASKS:
        train(task, TrainingConfig())
''')
    md('''## 3. Dataset exploration

The following exploration uses the training partition for distributions, correlations, station summaries and temporal patterns. Source dimensions and first raw rows are descriptive context. Each dataset's target unit and input schema come from the shared configuration. Correlation is descriptive and does not establish causal sensor relationships.

**AirQualityUCI feature descriptions:** PT08.S1 through PT08.S5 are sensor response channels with nominal CO, NMHC, NOx, NO2 and O3 labels; they are distinct from the ground-truth gas targets. T, RH and AH describe temperature, relative humidity and absolute humidity. The CO ground-truth target is expressed in mg/m³ and the NOx target in ppb according to the shared task definitions.

**PRSA feature descriptions:** PM2.5 and PM10 describe particulate matter. SO2, NO2, CO and O3 are concurrent gas measurements, with the current task's target excluded from the independent inputs. TEMP, PRES, DEWP and RAIN describe temperature, pressure, dew point and rainfall; wd and WSPM describe wind direction and wind speed. Both PRSA target tasks use µg/m³. The station is retained as metadata and does not enter the default numerical input schema. Cyclical calendar and wind features are explained in Section 5.''')
    code('''contexts = {}
for task in TASKS:
    if task in runs:
        contexts[task] = exploration(task, runs[task])
    else:
        display(Markdown(f'**{task}: completed training unavailable.**'))''')
    md('''## 4. Data quality and preprocessing

AirQuality's −200 and PRSA's NA markers become missing values through the shared cleaner. Missing targets are never imputed. Bounded causal forward filling repairs input gaps for at most three hours, resetting at station, time-gap and partition boundaries. Unresolved input histories reject a sequence. Original missing/repaired/anomaly masks remain separate.

Three-sigma uses training mean and standard deviation. Global Hampel uses a training median and robust MAD scale. Causal rolling Hampel uses only past local history. All are statistical flags; none automatically replaces an observation. High PRSA flag rates can reflect nonstationarity, skew, seasonality and low local MAD, and cannot by themselves establish sensor failure.

The documented Dongsi CO outage lasts 1,517 hours. CO is an independent input for both PRSA targets. A three-hour fill cannot bridge that outage: invalid context rejects affected windows. Below are **previously generated full-source descriptive diagnostics**, not evidence used to select this LSTM. Their global sigma/Hampel references use the first 30 days per station, as documented by the shared quality review; this diagnostic reference is separate from the LSTM's training-only preprocessing fit. Flag percentages use each method's eligible-observation denominator. Training-only before/after missingness summaries above describe the model's actual fitting scope.''')
    code('''quality = ROOT / 'datasets/reports/data_quality_review'
for task in TASKS:
    report = quality / f'{task}_review.json'
    if report.exists():
        data = json.loads(report.read_text(encoding='utf-8'))
        display(Markdown(f'**{task}: source quality report (descriptive, full dataset)**'))
        display(pd.DataFrame([{'source_rows':data.get('rows'), 'station_count':data.get('station_count')}]))
    figure = quality / 'figures' / f'{task}_missing_intervals.png'
    if figure.exists(): display(Image(filename=str(figure), width=850))
    flags_path = quality / 'tables' / f'{task}_anomaly_counts.csv'
    if flags_path.exists():
        flags = pd.read_csv(flags_path)
        display(Markdown('Shared descriptive detector comparison: percentage flagged among eligible observations; flags do not confirm sensor failure.'))
        display(flags.pivot(index='feature',columns='method',values='flagged_pct_of_eligible'))
# Verify original raw-file integrity against the pre-training inventory.
import hashlib
before = json.loads((LSTM/'results/integrity/before.json').read_text())
assert len(before) == 13
assert all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest for path,digest in before.items())
print('All 13 original source CSV hashes match the initial inventory.')''')
    md(r'''## 5. Feature engineering

The final ordered schemas above contain 14 features for CO/NOx and 18 for SO2/O3. The shared engineer adds hour, day-of-week and month cycles; PRSA wind direction becomes numerical sine/cosine components. For period \(P\):
\[
x_{\sin}=\sin(2\pi k/P),\qquad x_{\cos}=\cos(2\pi k/P).
\]
This preserves circular proximity, such as 23:00 to 00:00. Optional lags, rolling statistics, differences and missingness indicators are disabled for the common benchmark. The LSTM already observes 24 hourly inputs; independently adding lags would alter the common input-information contract.''')
    code('''for task,run in runs.items():
    schema = json.loads((run.directory/'preprocessing/feature_schema.json').read_text())
    assert len(schema['feature_names']) == (14 if task in ('co','nox') else 18)
    display(pd.DataFrame({'dataset':task,'position':range(len(schema['feature_names'])),'feature':schema['feature_names']}))''')
    md(r'''## 6. Time-series preparation

Chronological split boundaries are computed on the unique source timestamp axis before filtering targets: 70% train, 15% validation, 15% test. Standardization uses eligible training inputs only:
\(z_j=(x_j-\mu_{j,\mathrm{train}})/\sigma_{j,\mathrm{train}}\).
There is no default target scaling. The target of a 24-hour sequence is its final hour. Windows never cross partitions, stations or hourly gaps.

The preceding tables contain actual boundaries, accepted/rejected sequence counts, lazy-array memory estimates and per-station counts. Input tensors have shape `(batch,24,F)`. Only training batches are shuffled, after chronological splitting. Validation and test preserve canonical ordering and sample IDs. Overlapping histories can be correlated; chronological holdouts reduce leakage but do not prove out-of-distribution generalization.''')
    code('''for task,context in contexts.items():
    sample = context['sample']
    display(pd.DataFrame([dict(dataset=task,input_shape=sample.inputs.shape,endpoint=str(sample.endpoint_timestamp),station=sample.station,actual=sample.original_target,sample_id=sample.sample_id)]))
    display(pd.DataFrame(sample.inputs[:3],columns=context['feature_names']))''')
    md(r'''## 7. LSTM theory

Traditional RNN gradients may vanish or explode across repeated state transitions. The LSTM's gated additive cell-state path helps retain useful dependencies, while its gates control forgetting, writing and output:
\[
f_t=\sigma(W_f[h_{t-1},x_t]+b_f),\quad
i_t=\sigma(W_i[h_{t-1},x_t]+b_i),\quad
g_t=\tanh(W_g[h_{t-1},x_t]+b_g),
\]
\[
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\quad
o_t=\sigma(W_o[h_{t-1},x_t]+b_o),\quad
h_t=o_t\odot\tanh(c_t).
\]
Sigmoid gates lie between zero and one; tanh supplies signed bounded candidate/state activations. These internal nonlinearities do not imply a bounded regression output. The final dense output is linear, with one physical concentration estimate. Negative predictions remain visible rather than being silently clipped.''')
    code('diagrams()')
    md('''## 8. Implemented architecture and configuration

Separate unidirectional LSTM modules implement hidden sizes 64 and 32. Dropout 0.2 lies between modules; a final-time dense layer has 16 ReLU units, then one linear output. Hidden states are reset per independent window. Adam minimizes sample-weighted MSE. Gradient clipping at norm 1 limits large updates; ReduceLROnPlateau reduces learning rate after validation stalls. Early stopping has patience 10 and saves the minimum validation loss, never a test-selected epoch.

The initial configuration is a baseline, not a demonstrated hyperparameter optimum. No scientifically justified acceptance thresholds are configured.''')
    code('''from model import LSTMRegressor, ModelConfig
for task,run in runs.items():
    model = LSTMRegressor(ModelConfig(**run.manifest['model_hyperparameters']))
    print(task, model, '\\nTrainable parameters:', model.parameter_count())
    display(pd.DataFrame([run.manifest['training_configuration']]))''')
    md('''## 9. Training and optimization results

These are actual recorded epochs. A falling training loss with a rising validation loss is consistent with overfitting on this split; a plateau alone does not identify its cause. Baseline training takes priority over expensive CPU search. The optimizer supports a bounded validation-only random search, but unexecuted trials must remain unreported. Test results must never influence later selection within this study.''')
    code('''for task,run in runs.items():
    history = pd.read_csv(run.read_artifact('history'))
    summary = json.loads(run.read_artifact('training_summary').read_text())
    display(Markdown(f"**{task}:** best epoch {summary['best_epoch']}; {len(history)} recorded epochs; early stop={summary['early_stopped']}; duration={summary['training_seconds']:.1f}s."))
    display(history.tail(5))
    best = history.loc[history.validation_loss.idxmin()]
    if history.train_loss.iloc[-1] < best.train_loss and history.validation_loss.iloc[-1] > best.validation_loss:
        display(Markdown('Training improved after the best validation epoch while validation worsened: consistent with overfitting on this split.'))
    if 'optimization' in run.manifest['artifact_paths']:
        display(pd.DataFrame(json.loads(run.read_artifact('optimization').read_text())['trials']))
    else: display(Markdown('Hyperparameter search was not executed for this baseline.'))''')
    for number,task in enumerate(TASKS,10):
        md(f'''## {number}. {task.upper()} evaluation

Metrics below use **all accepted evaluation windows** in original physical units. Validation and test are separate. NRMSE follows the shared range definition, Pearson is correlation, and residual/bias is actual minus predicted. Plots show the first 240 accepted endpoints of one station, labeled by filename; display subsets do not define scores. Gaps are segmented by the shared plotter.''')
        code(f"if '{task}' in runs: show_evaluation('{task}',runs['{task}'])")
    md('''## 14. Cross-task comparison

Raw RMSE has different physical units across targets and must not be used as a cross-target ranking. R² and range-normalized RMSE are dimensionless but still depend on target variability and evaluation range. Dataset size, rejected windows, temporal shifts and station heterogeneity limit comparability. No other architecture is ranked without verified compatible artifacts and identical sample identities.''')
    code("table = comparison()\ndisplay(table)\nif (LSTM/'results/comparison/comparison.png').exists(): display(Image(filename=str(LSTM/'results/comparison/comparison.png'), width=900))")
    md('''## 15. Interactive animations

Playable Plotly HTML files use real saved predictions or training history. Prediction animations are bounded to representative intervals; they do not bridge missing hours or station boundaries. Static figures remain readable if the notebook frontend cannot embed local HTML. Links are relative to the notebook.''')
    code('''for task,run in runs.items():
    for relative in ['evaluation_final/predictions.html','evaluation_final/training.html','evaluation_final/residuals.html','supervision/offset.html']:
        path = run.directory/relative
        if path.exists():
            link = Path(os.path.relpath(path, LSTM/'notebooks')).as_posix()
            display(Markdown(f'[{task}: {path.stem}]({link})'))
            if task == 'co': display(IFrame(src=link,width='100%',height=460))''')
    md('''## 16. Sensor supervision experiments

Controlled validation experiments inject an isolated spike, persistent offset, gradual drift, frozen measurement, missing interval and disconnection into copies of the physical target signal. Estimates come from the trained LSTM and unchanged independent input windows. Training residuals calibrate CUSUM mean/std; a validation residual quantile sets the residual threshold. CUSUM k=0.5 and h=5 are illustrative detector settings, not validated real-world thresholds.

Statistical alarms indicate suspicion. They do not confirm a physical fault. Fallback uses a valid independent-input estimate only; a separate required-input failure fixture demonstrates unavailability. Fault precision/recall, false alarms and event delays describe injected events, not real sensor-failure validation. A target missingness experiment does not test the model's robustness to an input outage.''')
    code('''for task,run in runs.items():
    path=run.directory/'supervision/results.json'
    if path.exists():
        supervision=json.loads(path.read_text())
        display(Markdown(f'**{task}: simulated fault evaluation**'))
        display(pd.DataFrame({k:v['evaluation'] for k,v in supervision['faults'].items()}).T)
        display(pd.DataFrame([supervision['independent_input_failure']]))
        display(Image(filename=str(run.directory/'supervision/offset.png'),width=900))
    else: display(Markdown(f'**{task}: supervision artifacts unavailable.**'))''')
    md('''## 17. Inference demonstration

The reusable inference interface restores trusted state dictionaries, fitted preparation/scaler and ordered schemas. A raw historical sequence requires consecutive hourly readings from one station and all named independent input sensors. It rejects incompatible schemas/shapes and returns explicit unavailability when required inputs fail. Target readings are ignored during raw inference.''')
    code('''from inference import LSTMPredictor
for task,run in runs.items():
    predictor = LSTMPredictor(run.directory)
    context=contexts[task]; sample=context['sample']
    estimate=float(predictor.predict_scaled(sample.inputs[None],feature_names=context['feature_names'])[0])
    display(pd.DataFrame([dict(dataset=task, input_shape=sample.inputs[None].shape, timestamp=str(sample.endpoint_timestamp), actual=sample.original_target,predicted=estimate,residual=sample.original_target-estimate,unit=run.manifest['target_unit'])]))
    display(pd.DataFrame([predictor.predict_history(context['raw_history'])]))''')
    md('''## 18. Conclusion and limitations

The comparison table reports actual held-out performance for each gas. Best validation checkpoints were selected before final testing. Negative R², if present, means worse squared error than a test-mean reference; high correlation alone does not establish low bias or deployment reliability.

Results apply to eligible complete-input windows and the observed stations/time periods. Missing target hours are unscored, long independent-input outages remove coverage, and future temporal or device shifts may change performance. Simulation does not establish fault-detection reliability in field hardware. CPU training costs and deterministic-mode overhead should be recorded when comparing architectures.

These environmental gas models **cannot be deployed using only DHT11 temperature and humidity**. A future ESP32 prototype must supply the model's compatible independent measurements or use a separately trained model. Backend/frontend, MQTT and ESP32 transport remain future integration work. No scientific acceptance claim is made while thresholds remain NOT_CONFIGURED.''')
    document=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
    folder=HERE/'notebooks'; folder.mkdir(exist_ok=True)
    nbf.write(document,folder/'LSTM_Complete_Analysis.ipynb')

if __name__=='__main__': build()
