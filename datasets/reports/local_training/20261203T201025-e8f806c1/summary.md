# Local team-model execution

Recorded: 2026-12-03T20:43:48.144507+00:00

All predictions/metrics come from original trainers and real source data. Existing valid checkpoints are reused.

| Model | Pollutant | Status | RMSE | R² | Artifact path |
|---|---|---|---:|---:|---|
| mlp | co | VERIFIED | 0.48475389939138386 | 0.8518461183350949 | smart-soft-saas-backend\smart-sensors-models\MLP\results\co\20261203T200803-6c52184583b6 |
| mlp | nox | VERIFIED | 138.69862009514935 | 0.38454605089555494 | smart-soft-saas-backend\smart-sensors-models\MLP\results\nox\20261203T201042-bf8950dd800b |
| mlp | so2 | VERIFIED | 14.944601258809882 | -0.14569417151473996 | smart-soft-saas-backend\smart-sensors-models\MLP\results\so2\20261203T201121-6b99fdcaf386 |
| mlp | o3 | VERIFIED | 19.41671532826748 | 0.816017581756892 | smart-soft-saas-backend\smart-sensors-models\MLP\results\o3\20261203T201302-72906ca79fd1 |
| linear | co | VERIFIED | 0.6504219395467754 | 0.7332768102080098 | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\co\20261203T201428-66e1405dd2b4 |
| linear | nox | VERIFIED | 84.40640048669454 | 0.7720697103509969 | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\nox\20261203T201445-d08960bbe6af |
| linear | so2 | VERIFIED | 20.504962950970352 | -1.156840438901571 | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\so2\20261203T201524-f395013db422 |
| linear | o3 | VERIFIED | 31.167367198574148 | 0.5259490389019248 | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\o3\20261203T201659-351e76535a8b |
| cnn | co | VERIFIED | 0.4854794362398387 | 0.8514022991430468 | smart-soft-saas-backend\smart-sensors-models\CNN\results\co\20261203T202056-e2fb48020315 |
| cnn | nox | VERIFIED | 141.39733867547278 | 0.36036274195208484 | smart-soft-saas-backend\smart-sensors-models\CNN\results\nox\20261203T202116-81bdc3c682e4 |
| cnn | so2 | VERIFIED | 14.6955132680613 | -0.1078209100098022 | smart-soft-saas-backend\smart-sensors-models\CNN\results\so2\20261203T202223-e2c4ad51781f |
| cnn | o3 | VERIFIED | 18.53135298084837 | 0.8324134914711873 | smart-soft-saas-backend\smart-sensors-models\CNN\results\o3\20261203T202804-47cdc69055c7 |
| lstm | co | VERIFIED | 0.4599214845263686 | 0.8666362474753911 | smart-soft-saas-backend\smart-sensors-models\LSTM\results\co\20261201T161106-b7153127f70e |
| lstm | nox | VERIFIED | 151.44494957933617 | 0.266228445221237 | smart-soft-saas-backend\smart-sensors-models\LSTM\results\nox\20261201T161118-7e2d6810dd95 |
| lstm | so2 | VERIFIED | 17.813281489988587 | -0.6277507394325519 | smart-soft-saas-backend\smart-sensors-models\LSTM\results\so2\20261201T161209-3fa401ac1817 |
| lstm | o3 | VERIFIED | 18.402059275438408 | 0.8347438439304634 | smart-soft-saas-backend\smart-sensors-models\LSTM\results\o3\20261201T165728-327dbd49029e |

## Environment

Python: 3.13.18 (main, Nov 11 2026, 00:19:14) [MSC v.1944 64 bit (AMD64)]. PyTorch: 2.15.0+cpu. Device: CPU; CUDA: False.

Exact framework versions, RAM/disk, raw SHA-256 inventory, logs and per-task verification JSON accompany this report.

## Reproduction

See docs/local_training.md for PowerShell commands and the configuration provenance recorded with every new run.

## Failures

None recorded.

## Interpretation

Scores are separate per pollutant and physical unit. Final test scores are diagnostic only; they are not used to revise hyperparameters. Execution wall time includes preparation/export/verification. Epoch training durations and available inference latency are recorded in each model run. Existing LSTM experiments are preserved. Hardware remains historical/offline.
