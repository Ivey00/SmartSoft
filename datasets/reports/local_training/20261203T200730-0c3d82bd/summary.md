# Local team-model execution

Recorded: 2026-12-03T20:08:18.267469+00:00

All predictions/metrics come from original trainers and real source data. Existing valid checkpoints are reused.

| Model | Pollutant | Status | RMSE | R² | Artifact path |
|---|---|---|---:|---:|---|
| mlp | co | VERIFIED | 0.48475389939138386 | 0.8518461183350949 | smart-soft-saas-backend\smart-sensors-models\MLP\results\co\20261203T200803-6c52184583b6 |

## Environment

Python: 3.13.18 (main, Nov 11 2026, 00:19:14) [MSC v.1944 64 bit (AMD64)]. PyTorch: 2.15.0+cpu. Device: CPU; CUDA: False.

Exact framework versions, RAM/disk, raw SHA-256 inventory, logs and per-task verification JSON accompany this report.

## Reproduction

See docs/local_training.md for PowerShell commands and the configuration provenance recorded with every new run.

## Failures

None recorded.

## Interpretation

Scores are separate per pollutant and physical unit. Final test scores are diagnostic only; they are not used to revise hyperparameters. Execution wall time includes preparation/export/verification. Epoch training durations and available inference latency are recorded in each model run. Existing LSTM experiments are preserved. Hardware remains historical/offline.
