# SmartSoft MLP · Manal

The MLP estimates the gas concentration at the current hour from independent sensor inputs. SmartSoft uses AirQualityUCI for CO and NOx, and Beijing PRSA for SO₂ and O₃. The assigned branch is `MLP-By-Manal`.

## Architecture and inputs

For a flattened window $x$, the network computes $h_1=\mathrm{ReLU}(W_1x+b_1)$, $h_2=\mathrm{ReLU}(W_2h_1+b_2)$ and $\hat y=W_3h_2+b_3$. The output is one scalar per window. The baseline uses dense widths 64 and 32, with no dropout or explicit weight decay. Adam minimizes mean squared error. The model can express nonlinear sensor relationships, while flattening gives each position its own weights and provides no temporal weight sharing.

The [shared benchmark](../../../configs/shared_benchmark.json) fixes the chronological 70/15/15 split, 24 hourly observations, stride 1, horizon 0 and seed 42. Each window respects station and partition boundaries. StandardScaler is fitted on training data. The shared pipeline fills input gaps of at most three hours, flags anomalies for diagnosis and keeps missing targets unavailable. Targets remain in physical units.

| Tasks | Source | Features per hour | Flattened width |
|---|---|---:|---:|
| CO, NOx | AirQualityUCI | 14 | 336 |
| SO₂, O₃ | Beijing PRSA | 18 | 432 |

AirQualityUCI supplies five sensor responses, temperature and relative and absolute humidity. PRSA uses independent pollutant and meteorological channels and two wind-direction components. Both share cyclic hour, weekday and month features. The exact order is in each run's `preprocessing/feature_schema.json`.

## Training and selection

`train.py` uses `prepare_dataset` and `adapt_for_model`; it shuffles training windows within the training partition. Early stopping saves the checkpoint with minimum validation MSE. `optimize.py` completed two CPU trials per gas, compared with the initial reference. Only training and validation were used for selection.

| Setting | Hidden widths | Learning rate | Batch | Epoch cap | Patience |
|---|---:|---:|---:|---:|---:|
| Initial | 64 / 32 | 0.001 | 64 | 5 | 2 |
| A | 64 / 32 | 0.002 | 256 | 10 | 3 |
| B | 96 / 48 | 0.003 | 512 | 8 | 2 |

| Gas | Selected | Validation MSE | Reduction vs. initial |
|---|---|---:|---:|
| CO | B | 0.599563 | 2.99% |
| NOx | A | 16,109.206083 | 2.01% |
| SO₂ | Initial | 144.719430 | 0.00% |
| O₃ | A | 419.827183 | 2.84% |

## Final evaluation and supplemental study

| Gas | Test windows | Unit | MAE | RMSE | R² | Original final run |
|---|---:|---|---:|---:|---:|---|
| CO | 1,257 | mg/m³ | 0.349 | 0.485 | 0.852 | `20261130T202442-980bf8e68ffb` |
| NOx | 1,253 | ppb | 106.304 | 138.699 | 0.385 | `20261130T202450-2bf66cf5bbcf` |
| SO₂ | 57,601 | µg/m³ | 9.155 | 15.347 | −0.208 | `20261130T202516-0427a7455046` |
| O₃ | 57,296 | µg/m³ | 12.908 | 19.373 | 0.817 | `20261130T202550-2e0ca6752884` |

The original test runs contain the predictions, metrics, checkpoints, histories, preprocessing and Plotly animations. Coverage is 100% of accepted test windows. `scientific_study.py` reads those runs, verifies benchmark sample IDs and physical targets, and stores validation metrics, CPU timing, training figures and validation fault results under separate run IDs. It creates the comparison CSV, JSON, figure and report under `results/comparison/`. The original test artifacts are preserved. Cross-task plots use dimensionless metrics, while NRMSE uses the observed range separately for each partition.

Faults are injected into validation copies with trained MLP estimates. The six scenarios per task are spike, offset, drift, frozen reading, missing readings and disconnection. Residual mean and scale come from training; the residual threshold is a validation quantile. CUSUM settings are illustrative. Fault annotations score detection and do not confirm failures during replay.

## Integration

`MLPInference(run_directory)` verifies the manifest and fitted artifacts. Use `update(**packet)` for one hour or `update_many(packets)` for an ordered replay. Each packet contains `timestamp`, the raw predictor dictionary `measurements`, a PRSA `station`, and optional `measured_value` and flags. The response includes model and gas IDs, timestamp, station, physical unit, diagnostic estimate, availability, and the supervised output source. Callers supply hourly benchmark-clock timestamps without a timezone and serialize calls to the instance. A gap resets the station window. After a process restart the service must replay recent measurements. Scaling and model weights remain fixed.

Fallback is disabled by default. SO₂ remains diagnostic-only and negative estimates cannot replace a physical measurement. When fallback is explicitly enabled for another gas, it requires complete and trusted independent inputs. In diagnostic mode, after an externally confirmed fault, an explicit reset is needed after externally confirmed repair to clear recovery state. `reset()` clears all stations in that instance.

## Windows PowerShell

Run from the SmartSoft repository root. Change the interpreter path to match your environment.

```powershell
$python = 'C:\Users\Admin\Desktop\SMARTPROJET\.venv\Scripts\python.exe'
$mlp = 'smart-soft-saas-backend/smart-sensors-models/MLP'
$env:PYTHONPATH = "$(Join-Path (Get-Location).Path 'smart-soft-saas-backend');$(Join-Path (Get-Location).Path $mlp)"

# Verify saved runs and model behavior
& $python -B -m pytest -o addopts= -p no:cacheprovider -q $mlp
& $python -B "$mlp/scientific_study.py"
& $python -B "$mlp/build_notebook.py"

# Optional reproduction commands, which create new run directories
& $python -B "$mlp/train.py" --dataset co --epochs 5 --batch-size 64 --learning-rate 0.001 --patience 2
& $python -B "$mlp/optimize.py" --dataset co nox so2 o3
& $python -B "$mlp/evaluate.py" --dataset co nox so2 o3
```

The [executed notebook](notebooks/MLP_Complete_Analysis.ipynb), its [HTML export](notebooks/MLP_Complete_Analysis.html) and the [completion report](COMPLETION_REPORT.md) provide the scientific results and verification details. The scientific study and notebook need the saved optimization, checkpoint and final evaluation runs. The integration ZIP prepared earlier contains the four final runs. Re-executing the notebook also requires the supplemental and optimization run directories. Use trusted Joblib files only. When reproducing training runs from scratch, update the explicit `INITIAL_RUNS` and `SELECTION_RUNS` references to the newly generated runs before selecting or evaluating a new checkpoint.

## Limitations

NOx underestimates concentration on its test period. SO₂ has negative test R² and remains diagnostic-only. Some SO₂ and O₃ outputs are negative; the published test metrics retain them. A nonnegative output or target transform could be tested on training and validation in a new study. Real fault performance has not been established by controlled replays. A DHT11 supplies temperature and humidity only, so it cannot provide the complete feature schema. Hardware conversion, clock alignment, process recovery and transport integration remain deployment tasks.
