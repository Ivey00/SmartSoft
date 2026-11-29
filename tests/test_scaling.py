"""Synthetic training/validation fixtures for named and serialized scalers."""

from copy import deepcopy
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest

from utils.config import get_dataset_config
from utils.scaling import DatasetScaler


@pytest.mark.parametrize("method", ["standard", "minmax", "robust"])
def test_scaling_methods_fit_only_training_and_never_refit(make_frame, method: str) -> None:
    train = make_frame(n=10)
    val = make_frame(n=4, start="2021-01-01")
    columns = list(get_dataset_config("co").feature_columns)
    val[columns] += 1000
    scaler = DatasetScaler("co", method=method).fit(train)
    parameters = deepcopy(scaler.feature_scaler_.__dict__)
    transformed_train = scaler.transform(train)
    transformed_val = scaler.transform(val)
    if method == "standard":
        np.testing.assert_allclose(transformed_train[columns].mean(), 0, atol=1e-12)
        np.testing.assert_allclose(transformed_train[columns].std(ddof=0), 1)
    elif method == "minmax":
        assert transformed_train[columns].min().eq(0).all()
        np.testing.assert_allclose(transformed_train[columns].max(), 1)
        assert transformed_val[columns].min().gt(1).all()
    else:
        np.testing.assert_allclose(transformed_train[columns].median(), 0, atol=1e-12)
    for name, before in parameters.items():
        after = scaler.feature_scaler_.__dict__[name]
        if isinstance(before, np.ndarray):
            np.testing.assert_array_equal(before, after)
        else:
            assert before == after
    pd.testing.assert_series_equal(train["CO(GT)"], transformed_train["CO(GT)"])
    assert list(transformed_val.columns) == list(val.columns)


@pytest.mark.parametrize("method", ["standard", "minmax", "robust"])
def test_optional_independent_target_scaling_and_inverse(make_frame, method: str) -> None:
    train = make_frame()
    train.loc[0, "CO(GT)"] = np.nan
    scaler = DatasetScaler("co", method=method).fit(train, scale_target=True)
    transformed = scaler.transform(train)
    assert pd.isna(transformed.loc[0, "CO(GT)"])
    restored = scaler.inverse_transform_target(transformed["CO(GT)"])
    np.testing.assert_allclose(restored, train["CO(GT)"], equal_nan=True)
    restored_2d = scaler.inverse_transform_target(transformed[["CO(GT)"]])
    assert restored_2d.shape == (len(train), 1)
    np.testing.assert_allclose(restored_2d.ravel(), train["CO(GT)"], equal_nan=True)
    assert scaler.target_scaler_ is not scaler.feature_scaler_


def test_metadata_categorical_values_and_missing_values_preserved(make_frame) -> None:
    train = make_frame("so2")
    validation = train.copy()
    validation.loc[0, "TEMP"] = np.nan
    validation.loc[0, "wd"] = None
    scaler = DatasetScaler("so2").fit(train)
    result = scaler.transform(validation)
    assert pd.isna(result.loc[0, "TEMP"])
    for col in ("timestamp", "station", "wd", "SO2"):
        pd.testing.assert_series_equal(validation[col], result[col])
    assert "wd" not in scaler.feature_names_
    assert list(scaler.transform_features(validation).columns) == scaler.feature_names_


def test_serialization_and_loading_round_trip(make_frame, tmp_path) -> None:
    train = make_frame()
    validation = make_frame(start="2021-01-01")
    scaler = DatasetScaler("co").fit(train, scale_target=True)
    path = tmp_path / "scalers" / "co.joblib"
    scaler.save(path)
    loaded = DatasetScaler.load(path)
    pd.testing.assert_frame_equal(scaler.transform(validation), loaded.transform(validation))
    np.testing.assert_array_equal(loaded.feature_scaler_.feature_names_in_, scaler.feature_names_)
    bad_path = tmp_path / "wrong.joblib"
    joblib.dump({"not": "a scaler"}, bad_path)
    with pytest.raises(TypeError):
        DatasetScaler.load(bad_path)


def test_feature_order_dimensions_and_types_validated(make_frame) -> None:
    train = make_frame()
    scaler = DatasetScaler("co").fit(train)
    swapped = list(train.columns)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    with pytest.raises(ValueError, match="order mismatch"):
        scaler.transform(train[swapped])
    with pytest.raises(ValueError, match="dimensions/order"):
        scaler.transform(train.drop(columns="T"))
    invalid = train.copy()
    invalid["T"] = "bad"
    with pytest.raises(TypeError):
        scaler.transform(invalid)
    with pytest.raises(TypeError):
        scaler.transform_features(train.to_numpy())
    invalid = train.copy()
    invalid.loc[0, "T"] = np.inf
    with pytest.raises(ValueError, match="Infinite"):
        scaler.transform(invalid)


def test_no_feature_fit_can_use_the_target(make_frame) -> None:
    train = make_frame()
    changed = train.copy()
    changed["CO(GT)"] = 1e15
    before = DatasetScaler("co").fit(train)
    after = DatasetScaler("co").fit(changed)
    np.testing.assert_array_equal(before.feature_scaler_.mean_, after.feature_scaler_.mean_)


def test_empty_training_missing_training_features_and_fit_requirements(make_frame) -> None:
    train = make_frame()
    scaler = DatasetScaler("co")
    with pytest.raises(RuntimeError):
        scaler.transform(train)
    with pytest.raises(RuntimeError):
        scaler.inverse_transform_target([1, 2])
    with pytest.raises(ValueError):
        scaler.fit(train.iloc[:0])
    train["T"] = np.nan
    with pytest.raises(ValueError, match="finite training"):
        scaler.fit(train)
    train["CO(GT)"] = np.nan
    with pytest.raises(ValueError, match="No available training targets"):
        scaler.fit_target(train)


def test_target_prediction_dimensions_are_validated(make_frame) -> None:
    scaler = DatasetScaler("co").fit(make_frame(), scale_target=True)
    with pytest.raises(ValueError, match="shape"):
        scaler.inverse_transform_target(np.ones((2, 2)))
    with pytest.raises(ValueError, match="infinities"):
        scaler.inverse_transform_target([np.inf])


def test_serialized_scaler_can_resolve_paths_after_repository_move(make_frame, tmp_path, monkeypatch) -> None:
    import utils.scaling as scaling_module

    scaler = DatasetScaler("co").fit(make_frame())
    path = tmp_path / "portable.joblib"
    scaler.save(path)
    relocated = replace(scaler.config, source_path=tmp_path / "relocated" / "AirQualityUCI.csv")
    monkeypatch.setattr(scaling_module, "get_dataset_config", lambda dataset_id: relocated)
    loaded = DatasetScaler.load(path)
    assert loaded.config.source_path == relocated.source_path
    pd.testing.assert_frame_equal(scaler.transform(make_frame()), loaded.transform(make_frame()))


def test_explicit_engineered_schema_is_scaled_and_serialized(make_frame, tmp_path):
    from utils.feature_engineering import FeatureEngineer
    features = FeatureEngineer("co").transform(make_frame()).features
    scaler = DatasetScaler("co", feature_names=list(features)).fit_features(features)
    assert scaler.feature_scaler_.n_features_in_ == 14
    scaler.save(tmp_path / "engineered.joblib")
    loaded = DatasetScaler.load(tmp_path / "engineered.joblib")
    pd.testing.assert_frame_equal(scaler.transform_features(features), loaded.transform_features(features))
    with pytest.raises(ValueError):
        loaded.transform_features(features.iloc[:, ::-1])
