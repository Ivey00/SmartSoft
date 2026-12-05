# Original team models: local execution

Run from SmartSoft in PowerShell. The existing `.venv` supplies Python, PyTorch and scikit-learn; no new framework or package upgrade is required.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip check

# Representative end-to-end case
python -u smart-soft-saas-backend\local_training.py --model mlp --dataset co

# Sequential campaign: preserve and verify existing valid runs, train missing ones
python -u smart-soft-saas-backend\local_training.py

# Restrict execution/recovery to selected combinations if needed
python -u smart-soft-saas-backend\local_training.py --model cnn --dataset so2 o3
```

The controller starts one worker at a time. Each worker imports that team's original trainer; architectures, optimizers, loss functions, early stopping and train-only preparation remain unchanged. Runs are never selected by final-test scores. Existing real, completed checkpoints with valid fitted preparation are reused. Existing metrics/checkpoints are never overwritten. Re-running the command verifies complete runs and completes missing exports from usable checkpoints without retraining. CNN/MLP do not implement mid-epoch checkpoint resume: interrupted incomplete training is preserved and a fresh run is required. Existing LSTM resume remains available through its original `train.py`/`run_all.py` interface; valid LSTM runs do not retrain.

## Configuration provenance

- CNN: each task's `optimization_results/<task>/<id>/optimization_summary.json`, `best_hyperparameters`, selected previously by validation MSE. CO/NOx/SO₂: channels 32/64, epochs 20, batch 32, learning rate 0.002, patience 5. O₃: channels 32/64, epochs 20, batch 64, learning rate 0.002, patience 7.
- MLP: the original validation selection table in `MLP/README.MD` and executable configurations in `optimize.TRIALS`. CO uses B (96/48, learning rate .003, batch 512, epochs 8, patience 2). NOx/O₃ use A (64/32, .002, batch 256, epochs 10, patience 3). SO₂ uses Initial (64/32, .001, batch 64, epochs 5, patience 2). No optimization search is repeated.
- Linear Regression: the original `train_dataset`, ordinary least squares, 4 BLAS threads and full float64 fitting matrix.
- LSTM: existing full benchmark runs are preserved. Their saved architecture, training settings and fitted preparation are authoritative.

The shared benchmark retains chronological 70/15/15 splitting, station and partition boundaries, 24 hourly inputs, horizon zero, seed 42, bounded forward filling of at most 3 hours, anomaly flagging without deletion, and training-fitted standard scaling. Shuffling only changes the order of already-built training windows inside the training partition.

## Compatibility adapter

The team's MLP evaluation CLI contains hardcoded author-machine selection run IDs. The local adapter calls its original `predict_partition` helper with the newly trained, validation-selected checkpoint instead. CNN test evaluation uses the original `predict_test` helper. CNN validation export uses the same original architecture and shared canonical batches/metrics. No trainer or model source is edited. Physical targets and saved prediction values are exported as float64, preserving the original float32 neural-network outputs without shortening their CSV representation.

Metrics, prediction CSVs, fitted objects, hashes, native history, training plots, regression/station plots and offline Plotly animations are registered in the standard manifest. OLS has no artificial epoch history. Reused LSTM artifact files are untouched. Newly measured CPU latency is distinguished from preparation/export/verification wall time. All source file hashes are checked before and after execution.

## Reports and verification

Each invocation creates `datasets/reports/local_training/<execution_id>/` with environment information, source hashes, exact subprocess argument arrays, per-task logs, per-task verification JSON, progress, and Markdown/CSV summaries. Failed jobs keep their real traceback and successful runs remain available. The controller exits nonzero if any requested job fails.

Verification reloads all registered artifacts, compares complete validation/test sample IDs, timestamps and targets to the canonical preparation, recalculates saved metrics in physical units, and runs native raw-history inference on fixed early validation examples. No test score changes the training configuration or endpoint selection.

With the API running, verify all 16 combinations without training:

```powershell
python smart-soft-saas-backend\verify_local_integration.py datasets\reports\local_training\20261203T201025-e8f806c1
```

The HTTP check writes `http_verification.json`, `final_results.csv` and `final_report.md`. It checks native inference and metrics downloads for every combination, and aligned four-model comparisons on both validation and test splits for all four pollutants.

For browser verification of the installed results:

```powershell
$env:SMARTSOFT_VERIFY_MODELS = 'mlp,linear,cnn,lstm'
$env:SMARTSOFT_VERIFY_TASKS = 'co,nox,so2,o3'
npm.cmd --prefix smart-soft-saas-frontend test
```

The trained-model browser scenario is opt-in and requires genuine local artifacts. It checks that missing-artifact warnings disappear and saved prediction charts are populated for all 16 combinations.

For a genuinely interrupted LSTM training run only, use its original resume interface and the same original training settings:

```powershell
$lstm = 'smart-soft-saas-backend\smart-sensors-models\LSTM'
$env:PYTHONPATH = (Join-Path (Get-Location) 'smart-soft-saas-backend')
python "$lstm\run_all.py" train --dataset co --resume "$lstm\results\co\<interrupted_run_id>\checkpoints\resume.pt"
```

Do not resume or retrain the already valid four LSTM checkpoints just to reproduce the UI.

## Start the application

```powershell
# Build the existing frontend; npm.cmd ci is needed only on a fresh installation
npm.cmd --prefix smart-soft-saas-frontend run build
python smart-soft-saas-backend\web_api.py
```

Open `http://127.0.0.1:8765` and use **Refresh** after artifacts are installed. The API discovers each run automatically; the UI keeps its industrial design and historical-data indicator.

For live frontend development, keep the API running and use a second PowerShell window:

```powershell
cd smart-soft-saas-frontend
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. Vite proxies API calls to port 8765. ESP32/MQTT remain pending; no hardware telemetry is fabricated.
