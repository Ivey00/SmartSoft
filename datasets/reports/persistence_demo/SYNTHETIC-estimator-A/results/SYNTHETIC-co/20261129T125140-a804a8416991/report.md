# Experiment 20261129T125140-a804a8416991

**SYNTHETIC DEMONSTRATION — no trained SmartSoft model**

Status: COMPLETED. Objective: Synthetic shared schema/persistence demonstration only; no trained model

Target: synthetic_target (synthetic units). Window: None; horizon: None.

## Data preparation and configuration

```json
{
  "feature_names": [],
  "split_boundaries": null,
  "preprocessing_configuration": null,
  "feature_configuration": null,
  "scaling_configuration": null,
  "model_hyperparameters": null,
  "training_configuration": {
    "synthetic_fixture": true,
    "model_trained": false,
    "device": "cpu"
  }
}
```

## VALIDATION metrics

Coverage: 1.0; unit: synthetic units

```json
{
  "dataset_id": "SYNTHETIC-co",
  "target_unit": "synthetic units",
  "status": "COMPLETE",
  "total_samples": 96,
  "valid_pairs": 96,
  "excluded_samples": 0,
  "prediction_coverage": 1.0,
  "valid_pair_coverage": 1.0,
  "invalid_prediction_indices": [],
  "invalid_actual_indices": [],
  "metrics": {
    "mae": 0.1256006712319942,
    "mse": 0.02343686616266524,
    "rmse": 0.15309103880588582,
    "nrmse": 0.0255151731343143,
    "r2": 0.9947918075194078,
    "pearson_r": 0.9973963796552757,
    "mean_bias_error": 0.004586062249569293,
    "median_absolute_error": 0.10445519146248916,
    "maximum_absolute_error": 0.428329520174092
  },
  "undefined": {},
  "residual_definition": "actual - predicted; positive mean bias means underprediction",
  "normalization": {
    "method": "all_finite_actual_target_range",
    "denominator": 6.0,
    "unit": "synthetic units",
    "nrmse_is_percentage": false
  },
  "sample_alignment_sha256": "c66cbd58fcd369c2b7c4ef4055ba424b2e4cbcbb032bbb1c3b0457b9f3bb054d",
  "actual_values_sha256": "3bf18b25657a7af0e220e0d550e0839e03de7e19c5c3da488685909ff3c90dc9"
}
```

## Available artifacts

- [configuration](config.json)
- [predictions](predictions.csv)
- [history](history.csv)
- [metrics](metrics.json)

## Assumptions and limitations

Validation and test results are separate. Missing artifacts are unavailable, not zero-valued results. Timing and supervision are included only when supplied as registered artifacts. Synthetic fixtures are never real benchmark performance. Only trusted joblib files may be loaded.

## Reproduction

Use configs/shared_benchmark.json and the saved configuration/schema. See root README.md for Windows PowerShell commands.
