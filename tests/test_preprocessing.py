"""Stateless quality checks, causal input repair, and leakage-resistant state."""

from copy import deepcopy
import hashlib

import numpy as np
import pandas as pd
import pytest

from utils.config import DATASETS_DIR, get_dataset_config
from utils.data_loader import load_dataset
from utils.preprocessing import (
    ConflictingTimestampError, DatasetPreprocessor, clean_dataset, forward_fill_features,
    repair_confirmed_inputs,
)


def test_invalid_values_and_valid_negative_temperature(make_frame) -> None:
    raw = make_frame()
    raw.loc[0, "T"] = -5
    raw.loc[1, "T"] = -200
    raw.loc[2, "RH"] = np.inf
    raw.loc[3, "CO(GT)"] = -np.inf
    raw.loc[4, "AH"] = np.nan
    original = raw.copy(deep=True)
    clean, report = clean_dataset(raw, "co")
    assert clean.loc[0, "T"] == -5
    assert clean.loc[[1], "T"].isna().all()
    assert clean.loc[2, "RH"] != np.inf
    assert pd.isna(clean.loc[3, "CO(GT)"])
    assert report["invalid_marker_counts"]["T"] == 1
    assert report["infinite_value_counts"]["RH"] == 1
    assert report["missing_target_count"] == 1
    pd.testing.assert_frame_equal(raw, original)


def test_prsa_markers_and_negative_values(make_frame) -> None:
    raw = make_frame("so2")
    raw["CO"] = raw.CO.astype(object)
    raw.loc[1, "CO"] = "NA"
    raw.loc[0, "TEMP"] = -12
    raw.loc[2, "wd"] = ""
    clean, report = clean_dataset(raw, "so2")
    assert clean.loc[0, "TEMP"] == -12
    assert pd.isna(clean.loc[1, "CO"])
    assert pd.isna(clean.loc[2, "wd"])
    assert report["invalid_marker_counts"]["CO"] == 1


def test_exact_duplicates_and_conflict_resolution(make_frame) -> None:
    raw = make_frame(n=3)
    duplicate = pd.concat([raw, raw.iloc[[1]]], ignore_index=True)
    clean, report = clean_dataset(duplicate, "co")
    assert len(clean) == 3
    assert report["exact_duplicates_removed"] == 1
    conflict = raw.iloc[[1]].copy()
    conflict["T"] = 999.0
    conflict["CO(GT)"] = 777.0
    conflicting = pd.concat([duplicate, conflict], ignore_index=True)
    with pytest.raises(ConflictingTimestampError) as error:
        clean_dataset(conflicting, "co")
    assert error.value.report["conflicting_timestamps"] == 1
    assert error.value.report["exact_duplicates_removed"] == 1
    first, _ = clean_dataset(conflicting, "co", duplicate_policy="keep_first")
    last, last_report = clean_dataset(conflicting, "co", duplicate_policy="keep_last")
    assert first.loc[1, "CO(GT)"] == 11
    assert last.loc[1, "CO(GT)"] == 777
    assert last_report["conflict_rows_removed"] == 1


@pytest.mark.parametrize("bad", ["timestamp", "station", "numeric", "missing_column"])
def test_malformed_observations_are_explicit(make_frame, bad: str) -> None:
    raw = make_frame("so2")
    if bad == "timestamp":
        raw.loc[0, "timestamp"] = pd.NaT
    elif bad == "station":
        raw.loc[0, "station"] = None
    elif bad == "numeric":
        raw["TEMP"] = "bad"
    else:
        raw = raw.drop(columns="TEMP")
    with pytest.raises((ValueError, TypeError)):
        clean_dataset(raw, "so2")


def test_sorting_and_temporal_gaps(make_frame) -> None:
    raw = make_frame(n=5).drop(index=2).iloc[::-1]
    clean, report = clean_dataset(raw, "co")
    assert clean.timestamp.is_monotonic_increasing
    assert report["temporal_gaps"]["count"] == 1
    assert report["temporal_gaps"]["intervals"][0]["missing_hourly_observations"] == 1


def test_bounded_fill_does_not_use_future_or_fill_target(make_frame) -> None:
    raw = make_frame(n=8)
    raw.loc[1:5, "T"] = np.nan
    raw.loc[0, "RH"] = np.nan
    raw.loc[0:4, "CO(GT)"] = np.nan
    clean, _ = clean_dataset(raw, "co")
    filled, mask = forward_fill_features(clean, "co")
    assert filled.loc[1:3, "T"].eq(clean.loc[0, "T"]).all()
    assert filled.loc[4:5, "T"].isna().all()
    assert pd.isna(filled.loc[0, "RH"])
    assert filled.loc[0:4, "CO(GT)"].isna().all()
    assert mask["T"].sum() == 3
    unchanged, no_repairs = forward_fill_features(clean, "co", limit=0)
    pd.testing.assert_frame_equal(unchanged, clean)
    assert not no_repairs.any().any()


def test_fill_never_crosses_stations_or_gaps(make_frame) -> None:
    first = make_frame("so2", n=3, station="A")
    second = make_frame("so2", n=3, station="B")
    first.loc[1, "TEMP"] = np.nan
    second.loc[0, "TEMP"] = np.nan
    first.loc[2, "timestamp"] += pd.Timedelta(hours=3)
    first.loc[2, "TEMP"] = np.nan
    clean, _ = clean_dataset(pd.concat([second, first], ignore_index=True), "so2")
    filled, _ = forward_fill_features(clean, "so2")
    station_a = filled.loc[filled.station.eq("A")].reset_index(drop=True)
    station_b = filled.loc[filled.station.eq("B")].reset_index(drop=True)
    assert station_a.loc[1, "TEMP"] == station_a.loc[0, "TEMP"]
    assert pd.isna(station_a.loc[2, "TEMP"])
    assert pd.isna(station_b.loc[0, "TEMP"])


def test_confirmed_input_repair_is_opt_in_and_excludes_target(make_frame) -> None:
    raw = make_frame()
    raw.loc[3, "T"] = 99999
    clean, _ = clean_dataset(raw, "co")
    columns = list(get_dataset_config("co").feature_columns)
    mask = pd.DataFrame(False, index=clean.index, columns=columns)
    mask.loc[3, "T"] = True
    repaired, report = repair_confirmed_inputs(clean, "co", mask)
    assert clean.loc[3, "T"] == 99999
    assert repaired.loc[3, "T"] == clean.loc[2, "T"]
    pd.testing.assert_series_equal(clean["CO(GT)"], repaired["CO(GT)"])
    assert report["confirmed_invalid_counts"]["T"] == 1
    with pytest.raises(ValueError, match="numeric feature order"):
        repair_confirmed_inputs(clean, "co", mask.assign(**{"CO(GT)": True}))


def test_training_medians_fixed_and_targets_retained(make_frame) -> None:
    train = make_frame(n=5)
    validation = make_frame(n=4, start="2021-01-01")
    validation.loc[:, "T"] = np.nan
    validation.loc[0, "CO(GT)"] = np.nan
    processor = DatasetPreprocessor("co", median_fallback=True, outlier_method="sigma").fit(train)
    medians = deepcopy(processor.medians_)
    parameters = deepcopy(processor.detector_.parameters_)
    result = processor.transform(validation)
    assert result.data["T"].eq(train["T"].median()).all()
    assert not result.target_available.iloc[0]
    assert pd.isna(result.data.loc[0, "CO(GT)"])
    assert result.missing_mask["T"].all()
    assert result.repaired_mask["T"].all()
    pd.testing.assert_series_equal(processor.medians_["single_series"], medians["single_series"])
    pd.testing.assert_series_equal(processor.detector_.parameters_["single_series"]["center"], parameters["single_series"]["center"])


def test_station_medians_never_fall_back_to_another_station(make_frame) -> None:
    train = make_frame("so2", station="A")
    val = make_frame("so2", station="B", start="2021-01-01")
    val["TEMP"] = np.nan
    processor = DatasetPreprocessor("so2", median_fallback=True, outlier_method="none").fit(train)
    assert processor.transform(val).data.TEMP.isna().all()


@pytest.mark.parametrize("method", ["none", "sigma", "hampel", "rolling_hampel"])
def test_fixed_parameters_future_changes_do_not_change_past(make_frame, method: str) -> None:
    train = make_frame(n=30, start="2019-01-01")
    raw = make_frame(n=40)
    raw.loc[7:11, "T"] = np.nan
    processor = DatasetPreprocessor("co", median_fallback=True, outlier_method=method).fit(train)
    first = processor.transform(raw)
    changed = raw.copy()
    changed.loc[20:, list(get_dataset_config("co").feature_columns)] = 1e6
    changed.loc[20:, "CO(GT)"] = np.nan
    second = processor.transform(changed)
    pd.testing.assert_frame_equal(first.data.iloc[:20], second.data.iloc[:20])
    pd.testing.assert_frame_equal(first.anomaly_mask.iloc[:20], second.anomaly_mask.iloc[:20])
    assert len(second.data) == len(raw)


@pytest.mark.parametrize("dataset_id", ["co", "so2"])
def test_stream_chunks_match_batch_and_reset_history(make_frame, dataset_id: str) -> None:
    train = make_frame(dataset_id, n=30, start="2019-01-01")
    raw = make_frame(dataset_id, n=60)
    column = get_dataset_config(dataset_id).feature_columns[0]
    raw.loc[24:29, column] = np.nan
    processor = DatasetPreprocessor(dataset_id).fit(train)
    batch = processor.transform(raw)
    chunks = [processor.transform(raw.iloc[:25], carry_history=True), processor.transform(raw.iloc[25:28], carry_history=True), processor.transform(raw.iloc[28:], carry_history=True)]
    pd.testing.assert_frame_equal(batch.data, pd.concat([chunk.data for chunk in chunks], ignore_index=True))
    pd.testing.assert_frame_equal(batch.anomaly_mask, pd.concat([chunk.anomaly_mask for chunk in chunks], ignore_index=True))
    with pytest.raises(ValueError, match="overlap"):
        processor.transform(raw.iloc[55:], carry_history=True)
    processor.reset_history()
    independent = processor.transform(raw.iloc[25:], carry_history=True)
    assert pd.isna(independent.data.loc[0, column])


def test_fit_does_not_seed_history_and_masks_are_defensive(make_frame) -> None:
    raw = make_frame()
    raw.loc[0, "T"] = np.nan
    processor = DatasetPreprocessor("co").fit(make_frame(start="2019-01-01"))
    result = processor.transform(raw)
    assert pd.isna(result.data.loc[0, "T"])
    mask = processor.get_anomaly_masks()
    mask.iloc[:, :] = True
    assert not processor.get_anomaly_masks().equals(mask)
    stats = processor.get_statistics()
    stats["repaired_input_counts"]["T"] = 9999
    assert processor.get_statistics()["repaired_input_counts"]["T"] != 9999


def test_transform_requires_fit(make_frame) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        DatasetPreprocessor("co").transform(make_frame())


def test_online_observations_can_omit_target_labels(make_frame) -> None:
    processor = DatasetPreprocessor("co").fit(make_frame(start="2019-01-01"))
    packet = make_frame().drop(columns="CO(GT)")
    result = processor.transform(packet, carry_history=True)
    assert result.data["CO(GT)"].isna().all()
    assert not result.target_available.any()
    assert "CO(GT)" not in packet


def test_interleaved_station_streams_match_batch(make_frame) -> None:
    train = pd.concat([make_frame("so2", station="A", start="2019-01-01"), make_frame("so2", station="B", start="2019-01-01")], ignore_index=True)
    first = make_frame("so2", n=40, station="A")
    second = make_frame("so2", n=40, station="B")
    first.loc[18:22, "TEMP"] = np.nan
    second.loc[19:21, "wd"] = None
    raw = pd.concat([first, second], ignore_index=True)
    processor = DatasetPreprocessor("so2").fit(train)
    batch = processor.transform(raw)
    chunk_one = pd.concat([second.iloc[:20], first.iloc[:20]], ignore_index=True)
    chunk_two = pd.concat([second.iloc[20:], first.iloc[20:]], ignore_index=True)
    output_one = processor.transform(chunk_one, carry_history=True)
    output_two = processor.transform(chunk_two, carry_history=True)
    combined = pd.concat([output_one.data, output_two.data], ignore_index=True).sort_values(["station", "timestamp"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(batch.data, combined)


def test_empty_station_identifiers_are_malformed(make_frame) -> None:
    raw = make_frame("so2")
    raw.loc[0, "station"] = " "
    with pytest.raises(ValueError, match="non-empty"):
        clean_dataset(raw, "so2")


@pytest.mark.parametrize("kwargs", [{"forward_fill_limit": -1}, {"threshold": 0}, {"window_hours": 0}, {"min_history": 0}, {"outlier_method": "invalid"}])
def test_invalid_preprocessor_options(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        DatasetPreprocessor("co", **kwargs)


@pytest.mark.smoke
@pytest.mark.parametrize("dataset_id", ["co", "nox", "so2", "o3"])
def test_actual_cleaning_and_causal_diagnostic_preserve_sources(dataset_id: str) -> None:
    from utils.outlier_detection import causal_rolling_hampel

    paths = [DATASETS_DIR / "AirQualityUCI.csv", *sorted(DATASETS_DIR.rglob("PRSA_Data_*.csv"))]

    def hashes() -> list[str]:
        result = []
        for path in paths:
            with path.open("rb") as stream:
                result.append(hashlib.file_digest(stream, "sha256").hexdigest())
        return result

    before = hashes()
    raw = load_dataset(dataset_id)
    clean, report = clean_dataset(raw, dataset_id)
    filled, _ = forward_fill_features(clean, dataset_id)
    detection = causal_rolling_hampel(clean, dataset_id)
    target = get_dataset_config(dataset_id).target_column
    assert len(raw) == len(clean) == len(filled) == len(detection.mask)
    assert filled[target].isna().sum() == clean[target].isna().sum()
    assert report["exact_duplicates_removed"] == report["conflicting_timestamps"] == 0
    assert detection.mask.dtypes.eq(bool).all()
    assert hashes() == before
