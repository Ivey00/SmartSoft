# SmartSoft experiment schema 1.0

All four model implementations use `utils.result_schema` and `utils.persistence`. No actual model implementations or trained model results are included in this foundation.

## Directory and manifest

Default root: `smart-soft-saas-backend/smart-sensors-models`. Model folders are `LINEAR-REGRESSION`, `MLP`, `LSTM`, and `CNN`. Runtime structure is `<model>/results/<dataset>/<run_id>/`. UUID-suffixed UTC run identifiers prevent collisions; an existing run directory is never silently overwritten. Generated results/checkpoints, prediction CSVs, and large HTML/JavaScript outputs are ignored by Git. Source/schema/documentation/configuration files are retained.

`manifest.json` records schema version, run/model/dataset identifiers, objective, timezone-aware creation timestamp, CREATED/RUNNING/COMPLETED/FAILED status, random seed, Python/dependency versions, hardware/device, Git commit and dirty flag, source hashes, ordered feature names, target/unit, sampling frequency, window/horizon, chronological intervals, preprocessing/feature/scaling settings, hyperparameters, training configuration, and portable artifact paths/hashes. Unknown configurations are null and absent results have no artifact, rather than invented values. Synthetic runs carry `synthetic_demo=true`, are explicitly labeled, use a separate root, and are hidden by ordinary discovery.

Applicable files may include `config.json`, `metrics.json`, `history.csv`, `predictions.csv`, `report.md`, checkpoints, fitted preprocessing/scalers/schema, figures, and animations. A non-iterative model can omit history. A nonexistent model has no checkpoint. Timing/supervision reports can be registered only when measured/provided. Validation and final test metric dictionaries have separate explicit keys.

## Prediction rows

Required fields: timestamp, dataset_id, model_id, partition (`train`, `validation`, `test`), actual, predicted, residual (`actual-predicted`), and target_unit. Station is mandatory for PRSA; AirQuality may have no station identity. Optional fields include sample_id, absolute_error, anomaly_flag, sensor_status, and prediction_available. Original physical units are required; scaled predictions must be inverse-transformed first.

Rows must be chronological within station/model/partition and temporal keys unique. Model comparisons require identical sample IDs, order, actuals, and units. Failed predictions are preserved explicitly as unavailable with coverage; they are not silently removed. Stable IDs from Step 05 identify dataset, partition, station, input endpoint, target timestamp, context window, horizon, and feature-schema digest. IDs are saved/read as strings, preserving leading zeros when supplied by callers.

## History rows

Required: unique increasing nonnegative integer epoch and recorded train_loss. Validation loss may be unavailable (NaN); learning_rate, epoch_duration_seconds, is_best_epoch, and extra recorded metrics are optional. Infinity, reversed epochs, and duplicate epochs are rejected. No intermediate or non-iterative epochs are fabricated. Synthetic demonstration loss records are labeled as fixtures, not actual training.

## Compatibility and secure paths

Before inference, call `validate_inference_compatibility` with the expected dataset, exact ordered feature schema, window/horizon, preprocessing configuration, and batch input shape. `DatasetScaler.load` also validates its named dimensions. LSTM expects `(N,W,F)`, CNN `(N,F,W)`, and static models `(N,W*F)`.

Artifact paths are portable relative paths. Absolute paths, traversal, reserved Windows components, and symlink escapes are rejected. Artifact hashes are verified when reading. Artifact saves reject existing files by default. Manifest updates are explicit and atomic; terminal runs cannot be silently reopened. Joblib uses pickle and is trusted-input-only. PyTorch checkpoints store named tensor state dictionaries, optional architecture metadata/optimizer state, and load with `weights_only=True` and explicit map location. No complete model object is serialized.

## Minimal future usage (no model training performed here)

```python
from utils.persistence import create_experiment, discover_runs
from utils.result_schema import validate_inference_compatibility

# prepared = prepare_dataset("co")
# run = create_experiment("lstm", "co", prepared=prepared,
#     objective="Same-hour CO soft sensing", model_hyperparameters=actual_config,
#     training_configuration=actual_training_config)
# run.set_status("RUNNING")
# run.save_preparation(prepared)
# Save actual available history/predictions/metrics/checkpoint after model work.
# run.set_status("COMPLETED")
# run.generate_report()
available_runs = discover_runs()
```

`read_predictions`, `read_history`, `read_artifact`, and `export_experiment_index` support future chart/front-end discovery without hardcoded experiment paths. No frontend or API server is implemented. Model rankings remain per-dataset with complete matched coverage; no scientifically validated acceptance threshold is invented. Unconfigured criteria return NOT_CONFIGURED.
