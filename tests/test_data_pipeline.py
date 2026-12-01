from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from utils.config import TimeSeriesConfig
from utils.data_pipeline import load_preparation_artifacts, prepare_dataset
from utils.feature_engineering import FeatureEngineer
from utils.model_adapters import adapt_for_model


def test_training_only_scaling_resets_and_saved_artifacts(make_frame, tmp_path):
    raw = make_frame(n=200)
    raw.loc[140, "T"] = np.nan
    prepared = prepare_dataset("co", dataframe=raw, window_size=6, artifact_dir=tmp_path)
    assert len(prepared.feature_names) == 14
    assert pd.isna(prepared.validation.engineered.data.loc[0, "T"])
    train = prepared.train.engineered.features
    expected = train.loc[np.isfinite(train).all(axis=1)].mean().to_numpy()
    np.testing.assert_allclose(prepared.scaler.feature_scaler_.mean_, expected)
    assert prepared.train.sequences.target_array.dtype == np.float64
    loaded = load_preparation_artifacts(tmp_path)
    assert loaded["scaler"].feature_names_ == list(prepared.feature_names)
    assert loaded["preprocessor"]._last_result is None
    assert not any(path.suffix == ".npy" for path in tmp_path.iterdir())
    json.dumps(prepared.metadata, allow_nan=False)


def test_leakage_changes_to_validation_and_test_do_not_change_training(make_frame):
    raw = make_frame(n=200)
    first = prepare_dataset("co", dataframe=raw, window_size=6, training_median_fallback=True)
    changed = raw.copy()
    changed.loc[140:, ["T", "RH", "AH"]] = 9999
    changed.loc[140:, "CO(GT)"] = -999
    second = prepare_dataset("co", dataframe=changed, window_size=6, training_median_fallback=True)
    np.testing.assert_array_equal(first.scaler.feature_scaler_.mean_, second.scaler.feature_scaler_.mean_)
    pd.testing.assert_series_equal(first.preprocessor.medians_["single_series"], second.preprocessor.medians_["single_series"])
    np.testing.assert_array_equal(first.train.sequences.materialize().inputs, second.train.sequences.materialize().inputs)


def test_causality_with_fixed_fitted_parameters(make_frame):
    raw = make_frame(n=200)
    prepared = prepare_dataset("co", dataframe=raw, window_size=6)
    original = prepared.validation.preprocessing.data
    changed = original.copy()
    changed.loc[20:, "T"] = 1e5
    before = prepared.preprocessor.transform(original)
    after = prepared.preprocessor.transform(changed)
    engineer = FeatureEngineer("co")
    a = prepared.scaler.transform(engineer.transform(before).data)
    b = prepared.scaler.transform(engineer.transform(after).data)
    np.testing.assert_allclose(a[list(prepared.feature_names)].iloc[:20], b[list(prepared.feature_names)].iloc[:20], equal_nan=True)
    from utils.time_series import IndexedSequenceDataset
    left=IndexedSequenceDataset(a,prepared.feature_names,prepared.target_column,dataset_id='co',window_size=6)
    right=IndexedSequenceDataset(b,prepared.feature_names,prepared.target_column,dataset_id='co',window_size=6)
    boundary=a.timestamp.iloc[20].to_datetime64()
    li=np.flatnonzero(left.endpoint_timestamps<boundary)
    ri=np.flatnonzero(right.endpoint_timestamps<boundary)
    np.testing.assert_array_equal(left.get_batch(li).inputs,right.get_batch(ri).inputs)
    np.testing.assert_array_equal(left.get_batch(li).sample_ids,right.get_batch(ri).sample_ids)


def test_optional_target_scaling_and_missing_targets(make_frame):
    raw = make_frame(n=200)
    raw.loc[1, "CO(GT)"] = np.nan
    prepared = prepare_dataset("co", dataframe=raw, window_size=6, scale_target=True)
    sample = prepared.train.sequences[0]
    restored = prepared.scaler.inverse_transform_target([sample.target])[0]
    assert restored == pytest.approx(sample.original_target)
    assert prepared.metadata["target_scaler_fit_rows"] == 139


@pytest.mark.smoke
@pytest.mark.parametrize("dataset_id", ["co", "nox", "so2", "o3"])
def test_real_pipeline_and_adapter_alignment(dataset_id):
    from utils.preprocessing_reports import _source_hashes
    before = _source_hashes()
    prepared = prepare_dataset(dataset_id)
    for partition in prepared.partitions.values():
        assert len(partition) > 0
        sample = partition.sequences[0]
        assert np.isfinite(sample.inputs).all()
        for model in ("lstm", "cnn", "mlp", "linear"):
            adapted = adapt_for_model(partition, model)[0]
            assert adapted.target == sample.target
            assert adapted.station == sample.station
            assert adapted.endpoint_timestamp == sample.endpoint_timestamp
        assert sum(partition.sequences.rejection_counts.values()) + len(partition) == partition.sequences.candidate_count
    assert prepared.train.sequences.endpoint_timestamps.max() < prepared.validation.sequences.endpoint_timestamps.min()
    assert prepared.validation.sequences.endpoint_timestamps.max() < prepared.test.sequences.endpoint_timestamps.min()
    if dataset_id in {"so2", "o3"}:
        train = prepared.train.sequences
        assert not np.any((train.stations == "Dongsi") & (train.endpoint_timestamps >= np.datetime64("2013-06-14")) & (train.endpoint_timestamps <= np.datetime64("2013-08-13T16:00")))
    assert _source_hashes() == before
