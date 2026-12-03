# SmartSoft MLP completion report

## Scope and initial audit

The active branch is `MLP-By-Manal`. GitHub reported `b352be1` for the published branch, `cedad3c` for main and `78b8584` for master. Both shared branches are ancestors of the MLP branch, and the benchmark configuration and utility files match main. The LSTM notebook, supervision study and verification code were inspected from `origin/LSTM-By-Firdaous` at `10126ef` without switching branches. The LSTM prediction CSVs were unavailable in that branch tree. Sample counts were compared with its study, and MLP identifiers and original targets were compared directly with the common benchmark.

The four trained models, executed two-trial optimization, final test artifacts and basic online inference were already present. The original final test runs and integration archive were preserved. All 68 files matched that archive byte for byte. This completion added the supplemental validation and fault study, computational timing, ordered packet replay, gradient checks, a comparison bundle and an executable study notebook. No model was retrained or reselected.

## Benchmark and architecture

The benchmark uses the two original sources for four tasks. It applies 70/15/15 chronological splitting, 24 hourly inputs, stride 1, same-hour prediction, seed 42, bounded three-hour input fill, training-only standardization and flag-only anomaly detection. Missing targets are excluded. The study uses the shared data pipeline, MLP adapter, metric and timing routines, visualization, animations, supervision, fault injection and persistence.

The network is a flattened window followed by two dense ReLU layers and one linear scalar output. The input width is 336 for CO and NOx and 432 for SO₂ and O₃. Adam minimizes MSE. Dropout and explicit weight decay are absent.

| Gas | Training windows | Validation windows | Test windows | Selected configuration | Initial → selected validation MSE |
|---|---:|---:|---:|---|---:|
| CO | 4,834 | 993 | 1,257 | B, 96/48, LR 0.003, batch 512 | 0.618021 → 0.599563 |
| NOx | 4,876 | 1,018 | 1,253 | A, 64/32, LR 0.002, batch 256 | 16439.497667 → 16109.206083 |
| SO₂ | 256,433 | 59,087 | 57,601 | Initial, 64/32, LR 0.001, batch 64 | 144.719430 → 144.719430 |
| O₃ | 257,197 | 58,794 | 57,296 | A, 64/32, LR 0.002, batch 256 | 432.118534 → 419.827183 |

## Results and artifact navigation

[Comparison report](results/comparison/report.md) · [CSV](results/comparison/metrics.csv) · [JSON](results/comparison/summary.json) · [Normalized comparison figure](results/comparison/normalized_comparison.png)

The comparison bundle records all nine shared regression metrics, accepted-window coverage, the checkpoint path via its selected run, training time, elapsed forward-pass time, single-window and batch latency, throughput, checkpoint size and parameter count. Timing uses CPU forward passes over prebuilt validation tensors. It excludes preprocessing, I/O and online supervision. The physical error units differ across tasks.

The original test runs have the published prediction and residual animations and scientific figures. The supplemental runs contain validation predictions and figures, training/validation loss curves, constant learning-rate traces, best-epoch and early-stop markers, training animation, and fault CSV, PNG and HTML artifacts. PRSA runs include metrics for all 12 stations, station macro-averages, coverage, a station comparison figure and example. See the notebook for station rankings and the 24 scenario rows. A CO GIF preview is provided in its supplemental run.

## Verification and reproduction

All 13 source CSV files matched the recorded SHA-256 values. The complete suite and the targeted rerun verified 218 unique cases, with no skipped cases. The first invocation had one shared loader failure caused by a temporary fixture outside the repository. That case passed with an in-repository temporary path. The two new gradient cases also passed. The saved test metrics were recalculated from the predictions and checked against the common sample IDs and targets.

Run the commands in the [MLP README](README.MD) from the repository root. The [executed notebook](notebooks/MLP_Complete_Analysis.ipynb) uses the existing checkpoints and the [HTML export](notebooks/MLP_Complete_Analysis.html) can be opened directly. The README documents artifact provisioning for a fresh clone. No supplemental changes were committed or pushed.

## Integration limits

`MLPInference` loads the fitted schema, scaler and checkpoint. It accepts ordered packets and returns current-hour estimates in physical units, with model identity, station and availability. Supervision defaults to diagnostic mode. SO₂ remains diagnostic-only and negative estimates cannot replace the physical sensor. The fault studies use contiguous validation segments, independently verified input health and a validation residual threshold. These are controlled simulations with real estimates and synthetic faults. The existing physical recovery policy still requires explicit reset after confirmed repair in diagnostic mode.

NOx has substantial underestimation bias. SO₂ has negative test R². Coverage applies to accepted windows, and a DHT11 cannot supply all trained input channels. Field calibration and transport integration remain separate tasks.

## Detailed measurements

| Gas | Split | MAE | RMSE | NRMSE | R? | Pearson r | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| CO | validation | 0.5625 | 0.7743 | 0.0790 | 0.7623 | 0.8737 | 100% |
| CO | test | 0.3487 | 0.4848 | 0.0655 | 0.8518 | 0.9244 | 100% |
| NOX | validation | 96.2734 | 126.9220 | 0.0868 | 0.7256 | 0.8636 | 100% |
| NOX | test | 106.3038 | 138.6986 | 0.1485 | 0.3845 | 0.7869 | 100% |
| SO2 | validation | 8.0056 | 12.0299 | 0.0242 | 0.3940 | 0.7837 | 100% |
| SO2 | test | 9.1551 | 15.3469 | 0.0513 | -0.2082 | 0.7202 | 100% |
| O3 | validation | 14.0732 | 20.4897 | 0.0411 | 0.8748 | 0.9354 | 100% |
| O3 | test | 12.9078 | 19.3732 | 0.0388 | 0.8168 | 0.9061 | 100% |

| Gas | Parameters | Checkpoint bytes | Training + validation (s) | Single forward (ms) | Batch 256 (ms) | Validation forward total (s) | Validation windows/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| CO | 37,057 | 151,125 | 1.379 | 0.0536 | 0.3735 | 0.0012 | 802943 |
| NOX | 23,681 | 97,621 | 1.520 | 0.0606 | 0.2424 | 0.0025 | 414901 |
| SO2 | 29,825 | 122,197 | 65.079 | 0.0955 | 0.4251 | 0.1324 | 446290 |
| O3 | 29,825 | 122,197 | 46.347 | 0.1016 | 0.3730 | 0.0882 | 666819 |

## PRSA station extrema by RMSE

| Gas | Split | Lowest RMSE | Highest RMSE | Macro-average RMSE |
|---|---|---|---|---:|
| SO2 | validation | Huairou (9.596) | Gucheng (13.952) | 11.969 |
| SO2 | test | Dingling (11.441) | Tiantan (19.361) | 15.217 |
| O3 | validation | Changping (17.126) | Huairou (25.233) | 20.386 |
| O3 | test | Wanliu (15.167) | Huairou (24.628) | 19.169 |

## Controlled fault results

| Gas | Station | Fault | Recall | Precision | F1 | False alarms | Detection delay (h) | Recovery delays (h) | Soft-sensor availability |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| CO | single series | spike | 0 | undefined | 0 | 0 | undefined | undefined | 0 |
| CO | single series | offset | 0 | undefined | 0 | 0 | undefined | undefined | 0 |
| CO | single series | drift | 0 | undefined | 0 | 0 | undefined | undefined | 0 |
| CO | single series | frozen | 1 | 1 | 1 | 0 | 2 | 0 | 0 |
| CO | single series | missing | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| CO | single series | disconnection | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| NOX | single series | spike | 0 | undefined | 0 | 0 | undefined | undefined | 0 |
| NOX | single series | offset | 0 | undefined | 0 | 0 | undefined | undefined | 0 |
| NOX | single series | drift | 0 | undefined | 0 | 0 | undefined | undefined | 0 |
| NOX | single series | frozen | 1 | 1 | 1 | 0 | 3 | 0 | 0 |
| NOX | single series | missing | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| NOX | single series | disconnection | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| SO2 | Guanyuan | spike | 0 | 0 | 0 | 1 | undefined | undefined | 0 |
| SO2 | Guanyuan | offset | 0 | undefined | 0 | 0 | undefined | undefined | 0 |
| SO2 | Guanyuan | drift | 0 | undefined | 0 | 0 | undefined | undefined | 0 |
| SO2 | Guanyuan | frozen | 1 | 1 | 1 | 0 | 3 | 0 | 0 |
| SO2 | Guanyuan | missing | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| SO2 | Guanyuan | disconnection | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| O3 | Guanyuan | spike | 0 | 0 | 0 | 5 | undefined | undefined | 0 |
| O3 | Guanyuan | offset | 1 | 0.2 | 0.333 | 4 | 6 | 1 | 0 |
| O3 | Guanyuan | drift | 0 | 0 | 0 | 4 | undefined | undefined | 0 |
| O3 | Guanyuan | frozen | 1 | 0.25 | 0.4 | 3 | 3 | 7 | 0 |
| O3 | Guanyuan | missing | 1 | 0.2 | 0.333 | 4 | 0 | 0 | 0 |
| O3 | Guanyuan | disconnection | 1 | 0.2 | 0.333 | 4 | 0 | 0 | 0 |

The alarm overlapped 13 of 24 injected intervals. Each case contains one annotated event. Undefined scores indicate that the metric had no applicable denominator or recovery observation.

## Run directories

- CO ? [selected weights](results/co/20261130T201606-a8141675101b/checkpoints/model.pt) ? [test report](results/co/20261130T202442-980bf8e68ffb/report.md) ? [validation report](results/co/20261202T095556-f195b90132f1/report.md) ? [fault report](results/co/20261202T095556-f195b90132f1/supervision/summary.json)
- NOX ? [selected weights](results/nox/20261130T201609-4f86b1033535/checkpoints/model.pt) ? [test report](results/nox/20261130T202450-2bf66cf5bbcf/report.md) ? [validation report](results/nox/20261202T100020-c81da51319b2/report.md) ? [fault report](results/nox/20261202T100020-c81da51319b2/supervision/summary.json)
- SO2 ? [selected weights](results/so2/20261130T200009-feb2eef2c05a/checkpoints/model.pt) ? [test report](results/so2/20261130T202516-0427a7455046/report.md) ? [validation report](results/so2/20261202T100112-bf026f5a53ff/report.md) ? [fault report](results/so2/20261202T100112-bf026f5a53ff/supervision/summary.json)
- O3 ? [selected weights](results/o3/20261130T201904-eba91f470ff4/checkpoints/model.pt) ? [test report](results/o3/20261130T202550-2e0ca6752884/report.md) ? [validation report](results/o3/20261202T100220-adcfcaf0e270/report.md) ? [fault report](results/o3/20261202T100220-adcfcaf0e270/supervision/summary.json)
