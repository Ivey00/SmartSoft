"""Known-reference outlier tests and explicit historical causality checks."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from utils.config import get_dataset_config
from utils.outlier_detection import MAD_NORMAL_FACTOR, StatisticalOutlierDetector, causal_rolling_hampel


def test_three_sigma_uses_training_population_statistics(make_frame) -> None:
    train = make_frame(n=3)
    train["T"] = [-1.0, 0.0, 1.0]
    validation = make_frame(n=2, start="2021-01-01")
    validation["T"] = [2.0, 3.0]
    detector = StatisticalOutlierDetector("co").fit(train)
    before = deepcopy(detector.parameters_)
    result = detector.detect(validation)
    assert result.mask.shape == (2, 8)
    assert result.mask["T"].tolist() == [False, True]
    assert result.center["T"].eq(0).all()
    assert result.scale["T"].iloc[0] == pytest.approx(np.sqrt(2 / 3))
    pd.testing.assert_series_equal(detector.parameters_["single_series"]["scale"], before["single_series"]["scale"])


def test_global_hampel_exact_mad(make_frame) -> None:
    train = make_frame(n=5)
    train["T"] = np.arange(5, dtype=float)
    validation = make_frame(n=2)
    validation["T"] = [6.0, 7.0]
    result = StatisticalOutlierDetector("co", method="hampel").fit(train).detect(validation)
    assert result.mask["T"].tolist() == [False, True]
    assert result.center["T"].iloc[0] == 2
    assert result.scale["T"].iloc[0] == MAD_NORMAL_FACTOR


@pytest.mark.parametrize("method", ["sigma", "hampel"])
def test_constant_zero_dispersion_and_missing_training_features(make_frame, method: str) -> None:
    train = make_frame()
    train["T"] = 10.0
    train["RH"] = np.nan
    validation = make_frame(n=3)
    validation["T"] = [10, 11, np.nan]
    result = StatisticalOutlierDetector("co", method=method).fit(train).detect(validation)
    assert result.mask["T"].tolist() == [False, True, False]
    assert not result.eligible["RH"].any()
    assert not result.mask["RH"].any()


def test_rolling_hampel_excludes_current_and_future(make_frame) -> None:
    frame = make_frame(n=10)
    frame["T"] = [1.0] * 6 + [100, 1, 1, 1]
    result = causal_rolling_hampel(frame, "co", min_history=6)
    assert result.mask["T"].iloc[6]
    assert result.center["T"].iloc[6] == 1
    assert not result.eligible["T"].iloc[:6].any()
    changed = frame.copy()
    changed.loc[7:, "T"] = 1e10
    second = causal_rolling_hampel(changed, "co", min_history=6)
    pd.testing.assert_frame_equal(result.mask.iloc[:7], second.mask.iloc[:7])
    pd.testing.assert_frame_equal(result.center.iloc[:7], second.center.iloc[:7])


def test_rolling_hampel_computes_mad_about_each_historical_median(make_frame) -> None:
    frame = make_frame(n=7)
    frame["T"] = [0.0, 0, 2, 2, 10, 20, 30]
    result = causal_rolling_hampel(frame, "co", min_history=6)
    assert result.center.loc[6, "T"] == 2
    assert result.scale.loc[6, "T"] == pytest.approx(MAD_NORMAL_FACTOR * 2)
    assert result.mask.loc[6, "T"]


def test_rolling_window_is_elapsed_hours_not_row_count(make_frame) -> None:
    frame = make_frame(n=4)
    frame["timestamp"] = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 10:00", "2020-01-01 11:00"])
    frame["T"] = [1.0, 1, 100, 100]
    result = causal_rolling_hampel(frame, "co", window_hours=3, min_history=2)
    assert not result.eligible["T"].iloc[2:].any()
    assert not result.mask["T"].any()


def test_station_histories_and_global_parameters_are_independent(make_frame) -> None:
    first = make_frame("so2", n=8, station="A")
    second = make_frame("so2", n=8, station="B")
    first["TEMP"] = 10.0
    second["TEMP"] = 100.0
    raw = pd.concat([first, second], ignore_index=True)
    raw.loc[15, "TEMP"] = 1000
    result = causal_rolling_hampel(raw, "so2", min_history=6)
    assert not result.mask["TEMP"].iloc[:8].any()
    assert result.mask.loc[15, "TEMP"]
    assert result.center.loc[15, "TEMP"] == 100
    detector = StatisticalOutlierDetector("so2").fit(pd.concat([first, second], ignore_index=True))
    assert detector.detect(raw).mask.loc[15, "TEMP"]
    unseen = make_frame("so2", station="C")
    assert not detector.detect(unseen).eligible.any().any()


def test_targets_cannot_influence_input_detection(make_frame) -> None:
    raw = make_frame(n=30)
    detector = StatisticalOutlierDetector("co", method="hampel").fit(raw)
    before = detector.detect(raw)
    rolling = causal_rolling_hampel(raw, "co")
    changed = raw.copy()
    changed["CO(GT)"] = "ignored target text"
    pd.testing.assert_frame_equal(before.mask, detector.detect(changed).mask)
    pd.testing.assert_frame_equal(rolling.mask, causal_rolling_hampel(changed, "co").mask)
    assert "CO(GT)" not in before.mask
    assert list(before.mask.columns) == list(get_dataset_config("co").feature_columns)


@pytest.mark.parametrize("k", [0, -1, np.nan, np.inf])
def test_invalid_thresholds(k: float, make_frame) -> None:
    with pytest.raises(ValueError):
        StatisticalOutlierDetector("co", k=k)
    with pytest.raises(ValueError):
        causal_rolling_hampel(make_frame(), "co", k=k)


def test_explicit_validation_and_fit_requirement(make_frame) -> None:
    raw = make_frame()
    with pytest.raises(RuntimeError):
        StatisticalOutlierDetector("co").detect(raw)
    raw.loc[0, "T"] = np.inf
    with pytest.raises(ValueError, match="Infinite"):
        causal_rolling_hampel(raw, "co")
    with pytest.raises(ValueError, match="Infinite"):
        StatisticalOutlierDetector("co").fit(raw)
