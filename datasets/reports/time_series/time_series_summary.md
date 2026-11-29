# Shared time-series preparation

Real source data; no model architectures, training, predictions, or model performance. Default 70/15/15 shared timestamps, 24-hour windows, stride=1, horizon=0, StandardScaler, no target scaling. Fitting uses training only. Every partition resets context.

| Task | Validation starts | Test starts | Train sequences | Validation sequences | Test sequences | Features |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| co | 2004-12-08T15:00:00 | 2005-02-05T03:00:00 | 4,834 | 993 | 1,257 | 14 |
| nox | 2004-12-08T15:00:00 | 2005-02-05T03:00:00 | 4,876 | 1,018 | 1,253 | 14 |
| so2 | 2015-12-18T16:00:00 | 2016-07-24T20:00:00 | 256,433 | 59,087 | 57,601 | 18 |
| o3 | 2015-12-18T16:00:00 | 2016-07-24T20:00:00 | 257,197 | 58,794 | 57,296 | 18 |

## CO

[Full counts, memory, rejection reasons and shapes](co_sequences.json)

![co preparation](figures/co_sequences.png)

![co preparation](figures/co_stations.png)

[co_sliding_window.html](figures/co_sliding_window.html)


## NOX

[Full counts, memory, rejection reasons and shapes](nox_sequences.json)

![nox preparation](figures/nox_sequences.png)

![nox preparation](figures/nox_stations.png)

[nox_sliding_window.html](figures/nox_sliding_window.html)


## SO2

[Full counts, memory, rejection reasons and shapes](so2_sequences.json)

![so2 preparation](figures/so2_sequences.png)

![so2 preparation](figures/so2_stations.png)

[so2_sliding_window.html](figures/so2_sliding_window.html)


## O3

[Full counts, memory, rejection reasons and shapes](o3_sequences.json)

![o3 preparation](figures/o3_sequences.png)

![o3 preparation](figures/o3_stations.png)

[o3_sliding_window.html](figures/o3_sliding_window.html)

## Policies

Input scalers fit complete-input training rows, including context rows without labels. Optional target scaling fits available training labels independently. Intermediate missing labels do not invalidate windows. Target and raw categorical metadata never enter model inputs. Exclusive rejections use the recorded priority; overlapping diagnostics must not be summed as unique rejected sequences.

Lazy arrays use float32 inputs and float64 model/original targets; timestamps retain nanoseconds. Memory estimates cover stored numeric arrays and potential materialization payloads, excluding retained pandas preprocessing/engineered frames, source caches, and Python/runtime overhead. The 256 MiB materialization guard can be explicitly overridden; samples are never truncated. All adapters share indices and chronological ordering; static models flatten oldest-time-first, features-within-time.

Trusted fitted artifacts are under `artifacts/<dataset>/`; no window arrays or model checkpoints are saved. HTMLs reuse a local Plotly JavaScript bundle for offline operation. Preparing test inputs and reporting completeness is not test model evaluation. No window choice was made from test performance.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.time_series_reports
.\.venv\Scripts\python.exe -m pytest -q
```
