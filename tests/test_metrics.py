import json
import numpy as np
import pandas as pd
import pytest
from utils.metrics import evaluate_regression, evaluate_by_station, compare_models, evaluate_acceptance, measure_execution


def test_known_metrics_and_residual_sign():
    result = evaluate_regression([1, 2, 3], [0, 2, 4], target_unit="mg/m³")
    assert result["metrics"]["mae"] == pytest.approx(2/3)
    assert result["metrics"]["mse"] == pytest.approx(2/3)
    assert result["metrics"]["mean_bias_error"] == 0
    assert result["metrics"]["nrmse"] == pytest.approx(np.sqrt(2/3)/2)
    assert evaluate_regression([1, 2], [0, 0], target_unit="u")["metrics"]["r2"] < 0
    assert evaluate_regression([1, 2], [0, 1], target_unit="u")["metrics"]["mean_bias_error"] == 1
    perfect = evaluate_regression([1, 2], [1, 2], target_unit="u")
    assert perfect["metrics"]["r2"] == 1
    assert perfect["metrics"]["rmse"] == 0


def test_undefined_constant_and_missing_predictions():
    constant = evaluate_regression([2, 2], [2, 2], target_unit="u")
    assert constant["metrics"]["r2"] is None
    assert constant["metrics"]["nrmse"] is None
    assert constant["metrics"]["pearson_r"] is None
    partial = evaluate_regression([1, 2, 3], [1, np.nan, np.inf], target_unit="u")
    assert partial["status"] == "PARTIAL"
    assert partial["excluded_samples"] == 2
    assert partial["prediction_coverage"] == pytest.approx(1/3)
    json.dumps(partial, allow_nan=False)
    with pytest.raises(ValueError):
        evaluate_regression([1, 2], [1, np.nan], target_unit="u", invalid_policy="raise")


def test_alignment_dimensions_and_rankings():
    with pytest.raises(ValueError):
        evaluate_regression([1, 2], [1], target_unit="u")
    with pytest.raises(ValueError):
        evaluate_regression(pd.Series([1,2],index=[0,1]),pd.Series([1,2],index=[1,0]),target_unit="u")
    a = evaluate_regression([1,2],[1,2],target_unit="u",dataset_id="co", sample_ids=["a","b"])
    b = evaluate_regression([1,2],[0,1],target_unit="u",dataset_id="co", sample_ids=["a","b"])
    assert compare_models({"a":a,"b":b})[0]["model_id"] == "a"
    b["target_unit"] = "different"
    with pytest.raises(ValueError):
        compare_models({"a":a,"b":b})
    assert evaluate_acceptance(a)["status"] == "NOT_CONFIGURED"
    assert evaluate_acceptance(a,{"rmse":{"operator":"<=","threshold":1}})["status"] == "PASS"


def test_station_metrics_scaling_and_timing(make_frame):
    from utils.scaling import DatasetScaler
    train=make_frame()
    scaler=DatasetScaler("co").fit(train,scale_target=True)
    scaled=scaler.transform_target(train)
    result=evaluate_regression(train["CO(GT)"],scaled,target_unit="mg/m³",predictions_scaled=True,target_scaler=scaler)
    assert result["metrics"]["rmse"] == pytest.approx(0, abs=1e-12)
    grouped=evaluate_by_station([0,0,10],[0,2,8],["A","A","B"],target_unit="u")
    assert grouped["global"]["valid_pairs"] == 3
    assert grouped["per_station"]["B"]["metrics"]["r2"] is None
    timing=measure_execution(lambda:np.arange(10).sum(),n_samples=10,warmup=1,repeats=2)
    assert timing["total_duration_seconds"] >= 0
    assert len(timing["batch_call_durations_seconds"]) == 2
