"""Calendar geometry, causal input histories, masks, and training-only vocabulary."""

from dataclasses import replace
import hashlib

import numpy as np
import pandas as pd
import pytest

from utils.config import DATASETS_DIR, FeatureEngineeringConfig, get_dataset_config
from utils.feature_engineering import COMPASS_DIRECTIONS, WIND_ANGLES_DEGREES, FeatureEngineer
from utils.preprocessing import DatasetPreprocessor, clean_dataset, forward_fill_features
from utils.data_loader import load_dataset


@pytest.mark.parametrize("dataset_id,count", [("co", 14), ("nox", 14), ("so2", 18), ("o3", 18)])
def test_default_schema_and_metadata(make_frame, dataset_id: str, count: int) -> None:
    frame = make_frame(dataset_id)
    engineer = FeatureEngineer(dataset_id)
    result = engineer.transform(frame)
    assert len(result.feature_names) == count
    assert engineer.get_feature_names() == list(result.feature_names)
    assert result.feature_names[:len(engineer.numeric_columns)] == engineer.numeric_columns
    assert result.target_column not in result.feature_names
    assert "timestamp" not in result.feature_names
    assert "station" not in result.feature_names
    assert "wd" not in result.feature_names
    pd.testing.assert_frame_equal(frame, result.data[list(frame.columns)])
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in result.features.dtypes)
    assert not any("lag" in name or "rolling" in name or "delta" in name for name in result.feature_names)
    if dataset_id in {"so2", "o3"}:
        assert result.metadata_columns == ("timestamp", "station", "wd")
    else:
        assert result.metadata_columns == ("timestamp",)


def test_calendar_cycles_and_midnight_continuity(make_frame) -> None:
    data = make_frame(n=3)
    data["timestamp"] = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 23:00", "2024-01-02 00:00"])
    out = FeatureEngineer("co").transform(data).data
    assert out.loc[0, "hour_sin"] == pytest.approx(0)
    assert out.loc[0, "hour_cos"] == pytest.approx(1)
    assert out.loc[0, "day_of_week_sin"] == pytest.approx(0)  # Monday
    assert out.loc[0, "day_of_week_cos"] == pytest.approx(1)
    assert out.loc[2, "day_of_week_sin"] == pytest.approx(np.sin(2 * np.pi / 7))
    assert out.loc[0, "month_sin"] == pytest.approx(0)
    distance = np.linalg.norm(out.loc[1, ["hour_sin", "hour_cos"]].to_numpy(dtype=float) - out.loc[2, ["hour_sin", "hour_cos"]].to_numpy(dtype=float))
    assert distance == pytest.approx(2 * np.sin(np.pi / 24))


def test_month_zero_based_positions_and_december_january_adjacency(make_frame) -> None:
    data = make_frame(n=12)
    data["timestamp"] = pd.date_range("2024-01-01", periods=12, freq="MS")
    out = FeatureEngineer("co").transform(data).data
    np.testing.assert_allclose(out.month_sin, np.sin(2 * np.pi * np.arange(12) / 12))
    np.testing.assert_allclose(out.month_cos, np.cos(2 * np.pi * np.arange(12) / 12))
    assert out.loc[11, "month_sin"] == pytest.approx(-.5)


def test_all_compass_bearings(make_frame) -> None:
    data = make_frame("so2", n=16)
    data["wd"] = list(COMPASS_DIRECTIONS)
    out = FeatureEngineer("so2").transform(data).data
    np.testing.assert_allclose(out.wind_dir_sin, np.sin(np.deg2rad(np.arange(16) * 22.5)))
    np.testing.assert_allclose(out.wind_dir_cos, np.cos(np.deg2rad(np.arange(16) * 22.5)))
    assert WIND_ANGLES_DEGREES["N"] == 0
    assert WIND_ANGLES_DEGREES["E"] == 90
    assert WIND_ANGLES_DEGREES["S"] == 180
    assert WIND_ANGLES_DEGREES["W"] == 270


def test_unknown_and_missing_wind_are_explicit(make_frame) -> None:
    data = make_frame("so2", n=4)
    data["wd"] = [None, "unknown", " n ", "E"]
    with pytest.raises(ValueError, match="Unknown wind"):
        FeatureEngineer("so2").transform(data)
    result = FeatureEngineer("so2", FeatureEngineeringConfig(unknown_wind="nan")).transform(data)
    assert result.data.loc[:1, ["wind_dir_sin", "wind_dir_cos"]].isna().all().all()
    assert result.data.loc[2, "wind_dir_cos"] == pytest.approx(1)
    assert result.statistics["unknown_wind_counts"] == {"UNKNOWN": 1}
    pd.testing.assert_series_equal(result.data.wd, data.wd)


def test_lags_rolling_statistics_and_differences(make_frame) -> None:
    data = make_frame(n=8)
    data["T"] = np.arange(8, dtype=float)
    config = FeatureEngineeringConfig(
        lag_features=True, lag_columns=("T",), lags=(3, 1),
        rolling_statistics=True, rolling_columns=("T",), rolling_windows=(3,), rolling_min_periods=2,
        rate_of_change=True, difference_columns=("T",),
    )
    engineer = FeatureEngineer("co", config)
    out = engineer.transform(data).data
    assert pd.isna(out.loc[0, "T_lag_1"])
    assert out.loc[4, "T_lag_3"] == 1
    assert out.loc[4, "T_lag_1"] == 3
    assert pd.isna(out.loc[1, "T_rolling_mean_3"])
    assert out.loc[3, "T_rolling_mean_3"] == 1  # Past 0,1,2, excludes current 3.
    assert out.loc[3, "T_rolling_std_3"] == 1
    assert out.loc[3, "T_rolling_min_3"] == 0
    assert out.loc[3, "T_rolling_max_3"] == 2
    assert pd.isna(out.loc[0, "T_delta_1"])
    assert out.loc[1:, "T_delta_1"].eq(1).all()
    assert engineer.get_feature_names().index("T_lag_1") < engineer.get_feature_names().index("T_lag_3")


def test_population_std_and_missing_historical_values(make_frame) -> None:
    data = make_frame(n=6)
    data["T"] = [0., 2., np.nan, 6., 8., 10.]
    config = FeatureEngineeringConfig(rolling_statistics=True, rolling_columns=("T",), rolling_windows=(3,), rolling_std_ddof=0, rolling_min_periods=2)
    out = FeatureEngineer("co", config).transform(data).data
    assert out.loc[3, "T_rolling_mean_3"] == 1
    assert out.loc[3, "T_rolling_std_3"] == 1
    assert pd.isna(out.loc[2, "T"])


def test_station_and_time_gap_boundaries(make_frame) -> None:
    first, second = make_frame("so2", n=6, station="A"), make_frame("so2", n=6, station="B")
    first.loc[3:, "timestamp"] += pd.Timedelta(hours=2)
    second["TEMP"] += 1000
    data = pd.concat([first, second], ignore_index=True)
    config = FeatureEngineeringConfig(lag_features=True, lag_columns=("TEMP",), lags=(1, 3), rolling_statistics=True, rolling_columns=("TEMP",), rolling_windows=(3,), rate_of_change=True, difference_columns=("TEMP",))
    out = FeatureEngineer("so2", config).transform(data).data
    names = ["TEMP_lag_1", "TEMP_lag_3", "TEMP_rolling_mean_3", "TEMP_delta_1"]
    assert out.loc[[0, 3, 6], names].isna().all().all()
    assert out.loc[4, "TEMP_lag_1"] == first.loc[3, "TEMP"]
    assert pd.isna(out.loc[4, "TEMP_lag_3"])
    assert out.loc[7, "TEMP_lag_1"] == second.loc[0, "TEMP"]


def test_long_measurement_outage_is_not_filled_by_features(make_frame) -> None:
    data = make_frame("so2", n=100)
    data.loc[10:90, "CO"] = np.nan
    config = FeatureEngineeringConfig(lag_features=True, lag_columns=("CO",), rolling_statistics=True, rolling_columns=("CO",), rate_of_change=True, difference_columns=("CO",))
    result = FeatureEngineer("so2", config).transform(data)
    names = [name for name in result.feature_names if name.startswith("CO_")]
    assert result.data.loc[40:90, names].isna().all().all()
    assert result.data.loc[10:90, "CO"].isna().all()


@pytest.mark.parametrize("selector", ["lag_columns", "rolling_columns", "difference_columns"])
def test_target_and_category_selectors_are_rejected(selector: str) -> None:
    for column in ("SO2", "wd", "timestamp", "station"):
        with pytest.raises(ValueError, match="never targets"):
            FeatureEngineer("so2", FeatureEngineeringConfig(**{selector: (column,)}))


def test_future_and_target_values_cannot_influence_earlier_features(make_frame) -> None:
    data = make_frame(n=50)
    config = FeatureEngineeringConfig(lag_features=True, rolling_statistics=True, rate_of_change=True)
    engineer = FeatureEngineer("co", config)
    first = engineer.transform(data)
    changed = data.copy()
    changed.loc[30:, list(get_dataset_config("co").feature_columns)] = 1e10
    changed["CO(GT)"] = -1e10
    second = engineer.transform(changed)
    pd.testing.assert_frame_equal(first.features.iloc[:30], second.features.iloc[:30])
    assert second.data["CO(GT)"].eq(-1e10).all()


def test_preprocessing_masks_preserved_and_repaired_measurements_indicated(make_frame) -> None:
    train = make_frame(start="2019-01-01")
    raw = make_frame()
    raw.loc[1:2, "T"] = np.nan
    raw.loc[3, "CO(GT)"] = np.nan
    processed = DatasetPreprocessor("co").fit(train).transform(raw)
    out = FeatureEngineer("co", FeatureEngineeringConfig(missing_indicators=True)).transform(processed)
    assert out.data.loc[1:2, "T_was_missing"].eq(1).all()
    assert out.data.loc[1:2, "T"].notna().all()
    pd.testing.assert_frame_equal(processed.missing_mask, out.missing_mask)
    pd.testing.assert_frame_equal(processed.repaired_mask, out.repaired_mask)
    pd.testing.assert_frame_equal(processed.anomaly_mask, out.anomaly_mask)
    pd.testing.assert_series_equal(processed.target_available, out.target_available)
    assert pd.isna(out.data.loc[3, "CO(GT)"])
    assert not any(name.startswith("CO(GT)") for name in out.feature_names)
    assert not any("anomaly" in name or "target_available" in name for name in out.feature_names)


def test_missing_indicators_require_original_aligned_masks(make_frame) -> None:
    data = make_frame()
    engineer = FeatureEngineer("co", FeatureEngineeringConfig(missing_indicators=True))
    with pytest.raises(ValueError, match="Original preprocessing"):
        engineer.transform(data)
    mask = data[list(get_dataset_config("co").feature_columns)].isna()
    with pytest.raises(ValueError, match="align"):
        engineer.transform(data, missing_mask=mask.iloc[::-1])
    with pytest.raises(TypeError, match="boolean"):
        engineer.transform(data, missing_mask=mask.astype(int))


def test_station_encoding_training_vocabulary_and_unknown_policy(make_frame) -> None:
    train = pd.concat([make_frame("so2", station="B"), make_frame("so2", station="A")], ignore_index=True)
    config = FeatureEngineeringConfig(station_encoding=True)
    engineer = FeatureEngineer("so2", config)
    with pytest.raises(RuntimeError, match="Fit station"):
        engineer.transform(train)
    engineer.fit(train)
    assert engineer.station_categories_ == ("A", "B")
    before = engineer.get_feature_names()
    validation = make_frame("so2", station="C", start="2021-01-01")
    with pytest.raises(ValueError, match="absent from the training"):
        engineer.transform(validation)
    assert engineer.station_categories_ == ("A", "B")
    assert engineer.get_feature_names() == before
    tolerant = FeatureEngineer("so2", replace(config, unknown_station="ignore")).fit(train)
    out = tolerant.transform(validation)
    assert out.data[["station__A", "station__B"]].eq(0).all().all()
    assert out.statistics["unknown_station_counts"] == {"C": len(validation)}
    assert out.data.station.eq("C").all()
    assert out.feature_names[-2:] == ("station__A", "station__B")


@pytest.mark.parametrize("dataset_id", ["co", "so2"])
def test_explicit_context_matches_whole_batch_and_preserves_indices(make_frame, dataset_id: str) -> None:
    raw = make_frame(dataset_id, n=60)
    config = FeatureEngineeringConfig(lag_features=True, rolling_statistics=True, rate_of_change=True)
    engineer = FeatureEngineer(dataset_id, config)
    batch = engineer.transform(raw)
    later = engineer.transform(raw.iloc[30:], history=raw.iloc[:30])
    pd.testing.assert_frame_equal(batch.data.iloc[30:], later.data)
    no_context = engineer.transform(raw.iloc[30:])
    lag = next(name for name in no_context.feature_names if name.endswith("_lag_24"))
    assert pd.isna(no_context.data[lag].iloc[0])
    with pytest.raises(ValueError, match="strictly earlier"):
        engineer.transform(raw.iloc[30:], history=raw.iloc[:31])
    with pytest.raises(ValueError, match="strictly earlier"):
        engineer.transform(raw.iloc[:30], history=raw.iloc[30:])


def test_context_respects_gap_and_cannot_cross_station(make_frame) -> None:
    config = FeatureEngineeringConfig(lag_features=True, lag_columns=("TEMP",), lags=(1,))
    engineer = FeatureEngineer("so2", config)
    past = make_frame("so2", n=12, station="A")
    later = make_frame("so2", n=4, station="A", start="2020-01-03")
    assert pd.isna(engineer.transform(later, history=past).data.TEMP_lag_1.iloc[0])
    station_b = make_frame("so2", n=4, station="B", start="2020-01-01 12:00")
    assert pd.isna(engineer.transform(station_b, history=past).data.TEMP_lag_1.iloc[0])


def test_group_switches_and_wind_disabled(make_frame) -> None:
    config = FeatureEngineeringConfig(hour=False, day_of_week=False, month=False, wind_direction=False)
    engineer = FeatureEngineer("so2", config)
    assert len(engineer.get_feature_names()) == 10
    result = engineer.transform(make_frame("so2"))
    assert "wd" in result.metadata_columns
    assert not any("wind_dir" in name for name in result.feature_names)


@pytest.mark.parametrize("kwargs", [{"lags": (0,)}, {"rolling_windows": (-1,)}, {"rolling_stats": ("median",)}, {"rolling_min_periods": 0}, {"rolling_std_ddof": 2}, {"rolling_statistics": True, "rolling_min_periods": 10}, {"unknown_wind": "north"}])
def test_invalid_feature_configuration(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FeatureEngineeringConfig(**kwargs)


def test_online_target_absence_and_repeated_engineering_are_explicit(make_frame) -> None:
    packet = make_frame().drop(columns="CO(GT)")
    engineer = FeatureEngineer("co")
    result = engineer.transform(packet)
    assert not result.target_available.any()
    with pytest.raises(ValueError, match="already exist"):
        engineer.transform(result.data)


@pytest.mark.smoke
@pytest.mark.parametrize("dataset_id,count", [("co", 14), ("nox", 14), ("so2", 18), ("o3", 18)])
def test_actual_features_preserve_sources_and_labels(dataset_id: str, count: int) -> None:
    paths = [DATASETS_DIR / "AirQualityUCI.csv", *sorted(DATASETS_DIR.rglob("PRSA_Data_*.csv"))]

    def hashes() -> list[str]:
        values = []
        for path in paths:
            with path.open("rb") as stream:
                values.append(hashlib.file_digest(stream, "sha256").hexdigest())
        return values

    before = hashes()
    clean, _ = clean_dataset(load_dataset(dataset_id), dataset_id)
    mask = clean[list(get_dataset_config(dataset_id).feature_columns)].isna()
    filled, _ = forward_fill_features(clean, dataset_id)
    result = FeatureEngineer(dataset_id).transform(filled, missing_mask=mask)
    assert len(result.feature_names) == count
    assert len(result.data) == len(clean)
    assert result.target_available.sum() == clean[result.target_column].notna().sum()
    pd.testing.assert_frame_equal(filled, result.data[list(filled.columns)])
    pd.testing.assert_frame_equal(mask, result.missing_mask)
    assert hashes() == before


@pytest.mark.smoke
def test_real_dongsi_outage_cannot_be_bridged_by_optional_histories() -> None:
    clean, _ = clean_dataset(load_dataset("so2"), "so2")
    filled, _ = forward_fill_features(clean, "so2")
    dongsi = filled.loc[filled.station.eq("Dongsi") & filled.timestamp.between("2013-06-10", "2013-08-14")]
    config = FeatureEngineeringConfig(
        lag_features=True, lag_columns=("CO",), rolling_statistics=True,
        rolling_columns=("CO",), rate_of_change=True, difference_columns=("CO",),
    )
    result = FeatureEngineer("so2", config).transform(dongsi)
    deep_outage = result.data.timestamp.between("2013-06-14", "2013-08-13 16:00")
    co_names = [name for name in result.feature_names if name == "CO" or name.startswith("CO_")]
    assert deep_outage.any()
    assert result.data.loc[deep_outage, co_names].isna().all().all()
    pd.testing.assert_series_equal(dongsi.SO2, result.data.SO2)
