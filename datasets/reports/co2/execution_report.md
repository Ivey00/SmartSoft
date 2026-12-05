# CO2 fifth-task integration: complete execution report

Generated: 2026-12-04T11:27:44.641779+00:00

Overall verification: **PASS**. Eight new CO2 model/profile combinations are trained, reloaded and available in the existing UI. Sixteen original models were reverified without retraining.

## Dataset audit and size

Four official CSVs: 311,692 readings total; selected 2024: 100,325 rows, 4,314,063 bytes. Processed copy: 8,784 rows, 810,879 bytes. All official MD5 values verified. Raw files are unchanged.

Publisher: Pozza (2026), Zenodo DOI 10.5281/zenodo.20098783, CC BY 4.0, MODERATE GA 101069834. Primary-source links and full statistics are in [the dataset audit](dataset_audit.md). Manufacturer documentation describes measured CO2 with calibration; exact optical design and traceable field calibration for this unit remain independently unverified.

One room/year is modelled. Hourly [t-1h,t) means are labeled at the end and require at least nine observations/channel. Ambiguous civil-clock rows (22) are excluded without inventing DST folds; 122 unavailable hourly rows remain missing. No input or target filling, no removal of genuine pollution peaks, no unrelated occupancy or emissions data. Physical-range validation and every per-file schema, interval, duplicate, missingness and correlation count are in dataset_audit.json.

## Features, splitting and training

A / Full-feature: Temperature, Humidity, Noise, Pressure; 42 engineered inputs per hour. B / ESP32-compatible: Temperature and Humidity only; 24 engineered inputs per hour. Both use source-calendar cycles, input lags 1/3/6 h, past-only rolling mean/std over 3/6 h and one-hour differences. No current, historical or future CO2 enters either feature schema.

Chronological 70/15/15 splits; seed 42; 24-hour windows; horizon 0. Validation starts 2024-09-13T05:00:00; test starts 2024-11-07T03:00:00. Identical accepted endpoints across both profiles: 4,859 train, 1,007 validation, 1,104 test. Feature and target standardization fit training only. Complete raw-history inference needs 30 hourly observations including six feature-context hours.

Original architectures/trainers preserved: OLS; CNN channels 32/64; MLP widths 64/32; LSTM recurrent 64/32, dense 16. Neural Adam/MSE, epochs capped at 40, batch 64, learning rate .001, patience 8. Settings fixed before training; early stopping and model choice use validation only. Neural losses are standardized-target MSE; all following errors are inverse-transformed ppm.

## All eight actual experiments

| Configuration | Model | Validation RMSE | Test MAE | Test MSE | Test RMSE | Test R-squared | Training seconds | Raw-history inference ms | Artifact path |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | linear | 220.483 | 311.009 | 186412.883 | 431.756 | 0.159560 | 0.555 | 43.612 | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\co2\20261204T002745-29cfb2172799 |
| A | mlp | 214.680 | 293.026 | 144172.007 | 379.700 | 0.350002 | 2.300 | 1465.713 | smart-soft-saas-backend\smart-sensors-models\MLP\results\co2\20261204T002434-ca6e55d7acf3 |
| A | cnn | 236.507 | 283.419 | 150557.340 | 388.017 | 0.321214 | 6.601 | 1337.362 | smart-soft-saas-backend\smart-sensors-models\CNN\results\co2\20261204T002804-ada8beebd4df |
| A | lstm | 239.751 | 251.867 | 107636.667 | 328.080 | 0.514721 | 16.460 | 70.732 | smart-soft-saas-backend\smart-sensors-models\LSTM\results\co2\20261204T002828-8196cf8df6c6 |
| B | linear | 230.120 | 299.623 | 174075.624 | 417.224 | 0.215182 | 0.472 | 34.701 | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\co2_esp32\20261204T002859-e685c8b72c43 |
| B | mlp | 237.178 | 270.028 | 124588.225 | 352.971 | 0.438295 | 2.273 | 1055.185 | smart-soft-saas-backend\smart-sensors-models\MLP\results\co2_esp32\20261204T002917-f4f3be063ef2 |
| B | cnn | 248.210 | 268.456 | 129900.775 | 360.418 | 0.414344 | 5.961 | 1036.352 | smart-soft-saas-backend\smart-sensors-models\CNN\results\co2_esp32\20261204T002938-77552622b050 |
| B | lstm | 250.690 | 286.373 | 130265.660 | 360.923 | 0.412699 | 16.921 | 58.129 | smart-soft-saas-backend\smart-sensors-models\LSTM\results\co2_esp32\20261204T003003-1713ad4a4bfe |

MAE/RMSE are ppm; MSE is ppm squared; R-squared is dimensionless. Recorded timing is machine/workload-specific. Inference timing includes saved transformations and raw-history validation, with warm-up excluded; it is not the same as a pure neural forward call.

## Validation-selected models and baselines

- co2: select **mlp** by validation RMSE 214.680 ppm; untouched test RMSE 379.700 ppm and R-squared 0.350002. Training-mean baseline test RMSE 671.749 ppm; causal measured-persistence reference 213.560 ppm.
- co2_esp32: select **linear** by validation RMSE 230.120 ppm; untouched test RMSE 417.224 ppm and R-squared 0.215182. Training-mean baseline test RMSE 671.749 ppm; causal measured-persistence reference 213.560 ppm.

The selected A model is MLP; selected B is Linear Regression. Other models may have lower test error; the selection is not changed after test inspection. Both selected models improve on the train-mean baseline but underperform measured persistence. Persistence requires previous physical CO2 and therefore cannot be treated as a target-free, deployable input. Temperature/humidity schema compatibility does not guarantee CO2 accuracy or DHT11 transfer.

## Controlled sensor supervision

Training residual calibration is saved for all eight models. The validation-selected model per profile replays all six faults on copied validation readings, for 12 controlled scenarios. Residual thresholds use a training-only absolute-error quantile with a documented 100 ppm sensor-precision floor. CUSUM and duration settings remain illustrative, not validated safety thresholds. Chart residuals and trust-gated supervision residuals are separate. No physical FAULT is confirmed; reconstruction requires an explicitly trusted estimate and valid independent inputs. No health-related concentration alert is configured.

| Profile | Model | Injected fault | Event precision | Event recall | Event F1 | Mean detection delay (h) |
|---|---|---|---:|---:|---:|---:|
| co2 | mlp | spike | 0.083 | 1.000 | 0.154 | 0.000 |
| co2 | mlp | offset | 0.091 | 1.000 | 0.167 | 0.000 |
| co2 | mlp | drift | 0.077 | 1.000 | 0.143 | 0.000 |
| co2 | mlp | frozen | 0.100 | 1.000 | 0.182 | 0.000 |
| co2 | mlp | missing | 0.091 | 1.000 | 0.167 | 0.000 |
| co2 | mlp | disconnection | 0.091 | 1.000 | 0.167 | 0.000 |
| co2_esp32 | linear | spike | 0.083 | 1.000 | 0.154 | 0.000 |
| co2_esp32 | linear | offset | 0.071 | 1.000 | 0.133 | 1.000 |
| co2_esp32 | linear | drift | 0.067 | 1.000 | 0.125 | 0.000 |
| co2_esp32 | linear | frozen | 0.091 | 1.000 | 0.167 | 1.000 |
| co2_esp32 | linear | missing | 0.083 | 1.000 | 0.154 | 0.000 |
| co2_esp32 | linear | disconnection | 0.083 | 1.000 | 0.154 | 0.000 |

## Artifacts, notebook and integration

Each listed run contains its checkpoint, training-only fitted feature and target scalers, ordered schema, feature/window configurations, validation/test metrics, timestamp-aligned prediction CSV, recorded neural history where applicable, calibration, timings, scientific PNGs and offline Plotly animations. OLS has no fabricated epoch curve. Figures and cross-profile comparisons: figures/. Full partition metrics: results.csv. All eight run paths and proofs: <family>_<profile>.json.

Executed notebook: notebooks/CO2_Complete_Analysis.ipynb (7 executed code cells, 0 error outputs), plus notebooks/CO2_Complete_Analysis.html. It reloads saved results and never retrains by default. A project-local .venv kernel and encrypted local transport were used.

Backend: one fifth pollutant with two explicit profile IDs, existing catalog/explore/quality/comparison/artifact/inference endpoints reused. Frontend: fifth card and selector, A/B configuration choice, real ppm plots/metrics, validation-selected model/baseline comparison, data exploration and supervision artifacts; industrial design preserved. ESP32/MQTT remain disconnected and historical mode remains visible.

## Verification

- 239 backend tests passed, 0 failures/errors, 0 skipped (backend_tests.xml).
- 6 browser scenarios passed, 0 failures, 0 skipped (browser_tests.json).
- Native HTTP inference verified for 24 combinations: 8 CO2 and 16 original models. Twelve exact four-model task/split comparison checks passed (http_verification.json).
- All 20 original manifests, including four smoke runs, remain byte-identical; original full-model weights and data sources remain preserved. All 13 original raw CSV hashes, all four Bolzano source files and the processed copy passed integrity checks.
- Production TypeScript/Vite build passed. No model architecture or original trainer changed. Nothing was committed or pushed.

## Created and modified implementation files

Created: utils/bolzano.py; co2_experiments.py; co2_analysis.py; verify_co2_integration.py; configs/co2_benchmark.json; tests/test_co2.py; frontend/tests/co2.spec.ts; docs/co2.md; datasets/reports/co2/ outputs and the separate processed CSV.

Modified shared integration: utils/config.py, data_loader.py, data_pipeline.py, result_schema.py, persistence.py; model_bridge.py and local_training.py context handling; web_api.py; CNN/inference.py benchmark recognition; MLP/inference.py benchmark recognition, causal temporal context and optional target inverse scaling; shared_benchmark.json additional task group. Frontend App/contracts/pages/styles/modelPanels/comparison and browser configuration/tests were extended. README and .gitignore document attribution/workflow and exclude downloaded raw data. Original model.py and train.py files are unchanged.

## Limitations and recovered execution issues

- Exact device calibration, source timezone, field uncertainty, occupancy and ventilation truth are unavailable. Below-400 ppm readings and quantized channels are documented; peaks are not labeled confirmed failures. One room/year and seasonal shift limit transfer. Hourly averaging smooths instantaneous peaks.
- The first baseline export used an unsupported invalid_policy value; corrected to the existing report mode and resumed from the already saved model, without retraining. Intermediate report/notebook import errors were corrected without refitting any model.
- A browser check correctly found an incomplete December input history and received UNAVAILABLE. The final test checks both this negative case and a valid input-complete validation endpoint, without filling missing values.
- The supervision exporter initially mixed chart residuals with trust-gated monitor residuals; separate fields now satisfy the shared scientific chart schema. Incomplete unregistered simulation outputs were regenerated; trained checkpoints and valid registered artifacts were not overwritten.
- Windows notebook event-loop and unencrypted-kernel warnings were resolved through an explicit selector policy and supported encrypted CurveZMQ transport, rather than suppressed.
- No outstanding execution blocker. Predictive accuracy and DHT11 deployment feasibility remain limited; no safety-sensor replacement or live integration is claimed.

## Exact reproduction and startup commands

See [docs/co2.md](../../../docs/co2.md) for environment activation, audit regeneration, sequential training/reuse, analysis and notebook execution, test commands, API verification, backend startup and frontend development. The app is served at http://127.0.0.1:8765 after restarting the backend; verification used isolated port 8767 to leave the user's running service untouched.

## Environment

Python 3.13.18; PyTorch 2.15.0+cpu; scikit-learn 1.9.1; NumPy 2.5.5; pandas 3.1.1. CPU execution, CUDA unavailable. Existing dependencies reused without upgrades. pip check: No broken requirements found.. Full resource/version record: environment.json.

Final availability regression: 39 targeted CO2/API tests passed (integration_tests.xml), including a missing-CO2-data guard that keeps the original four tasks usable on checkouts where the new data have not yet been installed. This overlaps the full 239-test regression run and adds one availability case.
