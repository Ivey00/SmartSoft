# Complete thermal soft sensor pipeline ? implementation and verification

The end-to-end thermal workflow is implemented. The [central notebook](../../notebooks/Thermal_Complete_Analysis.ipynb) has **14/14 code cells executed with retained outputs and zero error outputs**. Four models are trained and reloadable, six fixed fault scenarios are evaluated, replay/live inference is integrated, and Thermal Monitoring is available as an additional dashboard view. No raw recording, gas/CO2 model weight, Git branch, dependency version, commit or push was changed by this task.

**Research use only:** one six-hour session, unrecorded placement, target-range censoring and substantial supervision false alarms prevent a validated industrial deployment claim. Live independent-hardware inference during MQTT dropout was verified; live physical temperature handover/recovery still requires reconnecting the broker and publisher.

## Repository reuse and changes

| Existing functionality | Reuse / minimal thermal adaptation |
| --- | --- |
| DatasetConfig and strict data_loader | Register thermal and preserve acquisition metadata; existing gas/CO2 dispatch unchanged |
| clean_dataset | Validate/sort a copy and preserve source; acceptance flags mask supervised targets without filling them |
| split_chronologically | Existing 70/15/15 global timestamp split, before target filtering |
| FeatureEngineer | Original input-only lag/rolling/difference implementation; thermal continuity allows 1?3 second observed intervals; add small hardware-only past trend |
| IndexedSequenceDataset | Existing canonical sample identities, missing-window rejection and partition reset; two-second cadence and explicit inference mode without requiring labels |
| GasMLP, GasCNN, LSTMRegressor | Import original team classes unchanged; adapt widths/input dimensions for thermal |
| LinearRegression | Existing sklearn estimator family; flattened common sequence inputs |
| evaluate_regression | All physical-unit metrics, bias convention, coverage and alignment hashes |
| ExperimentRun | Collision-safe model/scaler/metadata artifacts, trusted reload and SHA-256 verification; bounded Windows transient manifest-lock retry |
| SensorSupervisor / fault evaluation | Existing detection evidence, seconds-based timing options, recovery/event metrics |
| inject_fault | Same six names/semantics; optional second-based duration, copies only |
| Existing web Handler and UI | Thermal endpoints plus a dedicated route using Panel, PageGrid, Chart, DataTable and existing Industrial styling |

New production files: `pipeline.py`, `runtime.py`, `service.py`; one central notebook and thermal tests. Frontend additions are `ThermalMonitoring.tsx`, `/thermal` navigation/route, scoped styles and a browser test. The shared hourly defaults remain unchanged. Production inference stays outside the notebook. Artifacts and reports are local; no gas/CO2 artifact is overwritten.

## Acquisition and scientific review

- Raw session: `datasets\thermal_monitoring\raw\thermal_20261205T161934_f945ae5f2553.csv`. Metadata says COMPLETE, 21,600-second plan, 2-second nominal cadence.
- **10,796 records / 10,800 theoretical**, **10,731 valid temperature labels**, **65 excluded labels**.
- Fifty excluded readings are above the unchanged 50 C acquisition acceptance bound (the raw audit includes 50.1, 50.2 C and other above-range observations); fifteen are duplicate observations. These are preserved raw evidence, not confirmed sensor failures. No target is interpolated or invented.
- Two large timing gaps imply approximately four absent nominal positions. Metadata records five skipped scheduling deadlines: under phase alignment a scheduling counter is not identical to the theoretical-row deficit. Both statistics remain reported rather than inventing missing records or timestamps.
- Independent feature missing counts: `{'cpu_usage_pct': 0, 'cpu_temperature_c': 2, 'cpu_package_power_w': 2, 'cpu_cores_power_w': 2, 'cpu_platform_power_w': 2, 'cpu_frequency_mhz': 0, 'cpu_voltage_v': 2, 'gpu_usage_pct': 3, 'ram_usage_pct': 0, 'storage_temperature_c': 2}`. Missing hardware rejects affected input histories; no full-dataset median imputer or learned repair is used.
- The actual measured target is the local DHT11 temperature, **not CPU temperature**. Humidity, target histories, validation/status fields, timestamps, uptime and audit IDs are excluded from model inputs.
- Peaks are retained. Original range-invalid targets remain censored from training, so predictions beyond the observed accepted range are unsupported.
- EDA includes distributions, missingness, target and hardware evolution, Pearson/Spearman correlations, scatter plots, constant/redundant feature inspection, and training-only causal lag analysis. Full-session EDA is descriptive and does not drive tuning. Workload was not a controlled experimental protocol.
- Placement metadata is still ?Not recorded.? Record distance/orientation/mounting, exhaust position and ambient conditions in future sessions. A chronological holdout cannot establish generalization to new days, computers, positions or environments.

## Preprocessing, windows and split

No target filling, clipping, smoothing, automatic anomaly removal or global fitted imputation occurs. The scaler and target scaler are fitted only on training observations. Feature generation and inference use the same function and ordering; gaps and each partition reset history. The ten independent hardware candidates produce 70 causal features (original inputs, lags, rolling mean/std, differences and trends).

The 15/30/60/150-observation historical probes use **common validation timestamps**. Selected aggregate history is **60 observations / 120 seconds**. Every final family sees the same **15-observation sequence** of those features, with maximum raw hardware reach approximately 148 seconds. There is no blind reuse of hourly 24-hour windows.

| Partition | Raw rows | Accepted model windows | First timestamp | Last timestamp |
| --- | --- | --- | --- | --- |
| train | 7557 | 7271 | 2026-12-05T15:19:37.338000+00:00 | 2026-12-05T19:31:39.964000+00:00 |
| validation | 1619 | 1545 | 2026-12-05T19:31:41.961000+00:00 | 2026-12-05T20:25:37.955000+00:00 |
| test | 1620 | 1541 | 2026-12-05T20:25:39.954000+00:00 | 2026-12-05T21:19:37.240000+00:00 |

Canonical sample-ID and actual-target hashes match across all four test evaluations. No input window crosses a partition boundary. Excluded counts and reasons are retained in [preparation_summary.json](preparation_summary.json); input gaps/label exclusions are not silently filtered from acquisition evidence.

## Actual model results

CPU training uses seed 42, chronological batches, at most 25 epochs and validation early stopping with patience five. Hidden widths are smaller than the gas defaults, using the original architectures. Full hyperparameters, feature ordering, scaler objects, split boundaries, source hash, timing and histories are saved. Each saved model independently reproduced its predictions on reload. Inference timings below are warm **model-only** single-window latency, excluding HTTP, feature construction and startup history.

| Model | Validation RMSE C | Test MAE C | Test MSE C? | Test RMSE C | Test R? | Bias actual?predicted C | Training s | Model inference ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LINEAR | 1.0467 | 0.8295 | 1.1354 | 1.0655 | 0.9427 | -0.1888 | 2.53 | 0.806 |
| MLP | 1.2028 | 1.1536 | 2.1362 | 1.4616 | 0.8923 | -0.1775 | 12.95 | 0.756 |
| CNN | 0.8689 | 1.5090 | 4.3624 | 2.0886 | 0.7800 | -1.0087 | 21.92 | 1.554 |
| LSTM | 1.4201 | 1.9383 | 6.3607 | 2.5220 | 0.6792 | -1.1867 | 39.66 | 4.802 |

Training-mean baseline: test RMSE **5.9811 C**, MAE **5.3444 C**, R? **-0.8042**.

**CNN remains the validation-selected candidate.** Linear Regression has the better final test error; the deployed selection was deliberately not changed using that test ranking. This validation/test reversal and the supervisor false alarms are warnings about within-session distribution shift and limited generalization, not a reason to retune against this held-out segment.

Figures and tables: [model_comparison.csv](model_comparison.csv), [prediction time series](prediction_timeseries.png), [actual/predicted scatter and residual distributions](scatter_residuals.png), [residual evolution](residual_evolution.png), [learning curves](learning_curves.png), and the executed notebook. Neural training losses are MSE on standardized targets; evaluation errors above are in original physical units.

### Saved runs

- **LINEAR**: `C:\Users\pc dell\Documents\MTI\Smart Sensors\Project-smart-sensors\SmartSoft\smart-soft-saas-backend\thermal_monitoring\artifacts\LINEAR-REGRESSION\results\thermal\20261205T222659-2b0f04122133`
- **MLP**: `C:\Users\pc dell\Documents\MTI\Smart Sensors\Project-smart-sensors\SmartSoft\smart-soft-saas-backend\thermal_monitoring\artifacts\MLP\results\thermal\20261205T222701-0806550b60ee`
- **CNN**: `C:\Users\pc dell\Documents\MTI\Smart Sensors\Project-smart-sensors\SmartSoft\smart-soft-saas-backend\thermal_monitoring\artifacts\CNN\results\thermal\20261205T222704-8c793ac49852`
- **LSTM**: `C:\Users\pc dell\Documents\MTI\Smart Sensors\Project-smart-sensors\SmartSoft\smart-soft-saas-backend\thermal_monitoring\artifacts\LSTM\results\thermal\20261205T222707-923ea2a23d7c`

`artifacts/deployment.json` selects the four final runs and active candidate. Each run follows the existing ExperimentRun layout, with model checkpoint/joblib, preparation/scalers, ordered features/history configuration, metrics, actual prediction records, architecture parameters and training history. The selected run also registers supervision and deployment-selection configuration. Failed earlier adapter/debug attempts remain marked FAILED and are not selected. Debug reruns fixed persistence/rendering issues using the same model settings and seed; test results were not used to retune the models or switch the selected family.

## Six fixed fault scenarios and recovery

The six names and semantics are unchanged: spike, offset, drift, frozen, missing, disconnection. Each is independently applied to a held-out copy with fixed magnitude 8 C where relevant and a 600-second interval (spike affects one chosen observation). The original accepted physical values are reconstruction ground truth; no raw dataset is corrupted. Residual threshold **2.7273 C** is derived from validation residuals with a 2 C minimum; persistence is two observations. Recovery requires three healthy residual observations. Statistical candidates remain unconfirmed.

| Scenario | Event precision | Event recall | Healthy-observation false-alarm rate | Mean event delay s | Fault-window reconstruction RMSE C | Physical-mode recovery s |
| --- | --- | --- | --- | --- | --- | --- |
| spike | 0.0 | 0.0 | 0.217 | None | 8.0000 | 6.036 |
| offset | 0.375 | 1.0 | 0.269 | 1.9736666666666667 | 0.5956 | 5.996 |
| drift | 0.25 | 0.6666666666666666 | 0.269 | 56.004 | 0.8399 | 5.996 |
| frozen | 0.2857142857142857 | 0.6666666666666666 | 0.269 | 69.0265 | 0.9293 | 5.996 |
| missing | 0.375 | 1.0 | 0.268 | 0.0 | 0.3788 | 4.001 |
| disconnection | 0.375 | 1.0 | 0.268 | 0.0 | 0.3788 | 4.001 |

Event evaluation respects discontinuities, so one injected time interval may contain several observable episodes. A missing delay is a missed/right-censored event, not zero. Physical-mode recovery is separately measured from the last injected observation plus two seconds to the next physical output. Statistical identification is limited to candidate evidence; this is **not** a trained or validated six-class fault classifier.

**Known failure:** the isolated spike has no alarm overlapping its one-point truth interval under the two-observation persistence rule, so recall is zero and its uncorrected reconstruction error is 8 C. False-alarm observation rates are also substantial (roughly 22?27%) on the held-out trajectory. These results are explicitly retained. Do not treat the current supervisor as reliable autonomous fault confirmation. Improve policy/calibration only using training/validation or new independent annotated sessions, not this final test.

All six [fault_results.json](fault_results.json) records, full `fault_<type>.csv` traces and six PNG figures are retained. A selected model reconstructs target dropout from independent hardware without target/humidity predictors. If required hardware/history is missing, output is explicitly unavailable rather than an invented estimate.

## Runtime, replay and dashboard

`ThermalRuntime` uses the same causal features/scalers/model as offline analysis. Physical temperature remains primary; unavailable measurements or persistent candidate alarms trigger a labelled estimate. Three healthy residual observations restore physical mode. Hardware input health is independent from physical sensor health. Warmup, invalid/stale/duplicate messages, disconnection, missing hardware and model loading failures have explicit states. No future DHT11 labels, humidity history or silent interpolation is used.

`live_loop` polls hardware on independent monotonic two-second deadlines. It never waits for an MQTT temperature message to schedule inference. Replay batches feature construction through the same shared sequence utility with `require_target=False`; labels stay missing rather than being replaced with dummy training targets. Replay is labelled OFFLINE_REPLAY and fault copies are labelled SIMULATED.

The existing dashboard adds **Thermal Monitoring** at `/thermal` with physical/estimated/output temperature, optional valid humidity, ten hardware features, sensor/transport states, model identity, actual-versus-estimated chart, candidate fault history, source/timestamp labels and four-model comparison. Gas/CO2 views and their native inference remain available. Live inference is opt-in through start/stop controls and does not start a six-hour acquisition. Fault history in the live view is bounded to the last 900 observations.

### Actual live dropout verification

The broker TCP preflight was refused while LibreHardwareMonitor was reachable. This allowed direct verification of the important no-MQTT path:

- Requested 165-second bounded live inference, **83 real hardware ticks**; actual duration including initialization/cleanup **167.288 s**.
- MQTT disconnected for every observation; **zero physical temperature messages**.
- All ten candidate hardware features were present on every tick; HTTP status valid on all 83 rows.
- After the required history warmup, **9 real model estimates** were produced from hardware alone, labelled LIVE_HARDWARE and estimated mode.
- This verifies actual independent scheduling and dropout inference, **not live prediction accuracy**: no physical ground truth was available.
- **Pending external validation:** reconnect Mosquitto and the ESP32 publisher, then verify physical handover/recovery with live labels. Offline recovery and dropout were tested successfully. See [live_validation.json](live_validation.json) for actual telemetry and statuses.

## Tests, errors and remaining limitations

- Shared suite: **240 passed**. Acquisition/thermal suite: **70 passed**, including all 51 acquisition checks. Additionally all **33 legacy data-loader tests** passed on the final loader adaptation (103 combined). No skips in these final executed checks.
- Browser suite: **7 passed**, including the new thermal view, all six replay scenarios, gas navigation/native inference, both real CO2 profiles and the opt-in 16 gas model/task selections. No skips in the final browser run.
- Frontend TypeScript + Vite production build succeeded with `--configLoader runner`. `pip check` and compilation/whitespace checks are reported separately in the verification summary.
- The notebook has **14 executed code cells, zero error outputs**, measured model/fault results and reload assertions. Source CSV SHA-256 before and after is **7b19fb584b02b86b542d7c4e467ff79a522d080ca0ec8cee46cbb83f330eb9d1**.
- Encountered/resolved issues: shared persistence expects RUNNING rather than TRAINING; Windows transient manifest access required bounded atomic-replace retries; categorical string timestamps in fault plots were replaced by true datetime axes; inference CPU threads were bounded; Vite's bundled-config ancestor access was denied in the restricted workspace, resolved with the runner loader.
- Initial legacy browser runs failed on optional remote Google Fonts requests denied by the environment. Tests now explicitly stub that optional external stylesheet, while keeping real app/API/model requests and console-error assertions. Application typography/CSS fallbacks are unchanged.
- The physical publisher/broker is still disconnected. Physical live accuracy and real handover/recovery remain pending. Other limitations are one-session generalization, unknown placement/calibration/ambient conditions, target censoring above 50 C, serial dependence and the observed supervision failures. No metrics or live values were fabricated.

## Run it

From SmartSoft root, open the executed notebook:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab smart-soft-saas-backend\thermal_monitoring\notebooks\Thermal_Complete_Analysis.ipynb
```

Start/restart the backend and open the thermal route:

```powershell
.\.venv\Scripts\python.exe smart-soft-saas-backend\web_api.py
```

Open `http://127.0.0.1:8765/thermal`. If an old server is already on 8765, stop it with Ctrl+C and restart so it loads the new endpoints. The agent's verification instance is available at `http://127.0.0.1:8766/thermal` while running. Select Replay for historical data, or reconnect the broker/publisher and select Live hardware followed by Start live inference. Stop the worker with the page control; stop the backend with Ctrl+C. No new six-hour acquisition was launched.
