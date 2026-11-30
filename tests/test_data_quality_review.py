"""Diagnostic counters: no generated training samples or threshold changes."""

import numpy as np
import pandas as pd

from utils.data_quality_review import (
    diagnostic_reference, missing_intervals, overlap_statistics,
    sequence_availability, summarize_runs,
)
from utils.preprocessing import clean_dataset, forward_fill_features


def test_missing_runs_split_at_gaps_and_station_boundaries(make_frame) -> None:
    first = make_frame("so2", n=6, station="A")
    second = make_frame("so2", n=6, station="B")
    first.loc[1:4, "TEMP"] = np.nan
    first.loc[3:, "timestamp"] += pd.Timedelta(hours=2)
    second.loc[:1, "TEMP"] = np.nan
    second.loc[5, "TEMP"] = np.nan
    data, _ = clean_dataset(pd.concat([first, second], ignore_index=True), "so2")
    runs = missing_intervals(data, "so2", "before_fill")
    temperature = runs.loc[runs.feature.eq("TEMP")]
    assert sorted(temperature.length_hours.tolist()) == [1, 2, 2, 2]
    assert temperature.length_hours.sum() == data.TEMP.isna().sum() == 7
    assert temperature.loc[temperature.station.eq("A"), "length_hours"].tolist() == [2, 2]
    assert temperature.loc[temperature.station.eq("B"), "length_hours"].tolist() == [2, 1]
    summary = summarize_runs(runs, ["TEMP"])["TEMP"]
    assert summary["longest_hours"] == 2
    assert summary["exact_length_distribution"] == {"1": 1, "2": 3}


def test_run_duration_counts_hourly_slots_and_short_fill_effect(make_frame) -> None:
    frame = make_frame(n=12)
    frame.loc[1:4, "T"] = np.nan
    frame.loc[7:9, "T"] = np.nan
    before = missing_intervals(frame, "co", "before_fill")
    filled, _ = forward_fill_features(frame, "co")
    after = missing_intervals(filled, "co", "after_fill")
    assert before.loc[before.feature.eq("T"), "length_hours"].tolist() == [4, 3]
    assert after.loc[after.feature.eq("T"), "length_hours"].tolist() == [1]
    first = before.loc[before.feature.eq("T")].iloc[0]
    assert pd.Timestamp(first.end_exclusive) - pd.Timestamp(first.start) == pd.Timedelta(hours=4)


def test_sequence_counts_are_same_hour_endpoints_and_ignore_context_labels(make_frame) -> None:
    frame = make_frame(n=10)
    frame.loc[:4, "CO(GT)"] = np.nan
    result = sequence_availability(frame, "co", "before_fill").set_index("window_hours")
    assert result.loc[6, "continuous_endpoints"] == 5
    assert result.loc[6, "potentially_usable_sequences"] == 5
    assert result.loc[12, "potentially_usable_sequences"] == 0
    frame.loc[7, "CO(GT)"] = np.nan
    result = sequence_availability(frame, "co", "before_fill").set_index("window_hours")
    assert result.loc[6, "potentially_usable_sequences"] == 4


def test_sequence_counts_respect_features_gaps_and_stations(make_frame) -> None:
    first = make_frame("so2", n=10, station="A")
    second = make_frame("so2", n=10, station="B")
    first.loc[5, "wd"] = None
    second.loc[5:, "timestamp"] += pd.Timedelta(hours=1)
    data, _ = clean_dataset(pd.concat([first, second], ignore_index=True), "so2")
    result = sequence_availability(data, "so2", "before_fill")
    six = result.loc[result.window_hours.eq(6)].set_index("station")
    assert six.loc["A", "continuous_endpoints"] == 5
    assert six.loc["A", "potentially_usable_sequences"] == 0
    assert six.loc["B", "continuous_endpoints"] == 0
    filled, _ = forward_fill_features(data, "so2")
    after = sequence_availability(filled, "so2", "after_fill")
    assert after.loc[after.window_hours.eq(6), "potentially_usable_sequences"].sum() == 5


def test_fixed_diagnostic_reference_is_station_specific_and_elapsed_time(make_frame) -> None:
    first = make_frame("so2", n=730, station="A")
    second = make_frame("so2", n=730, station="B", start="2022-01-01")
    data = pd.concat([first, second], ignore_index=True)
    reference, metadata = diagnostic_reference(data, "so2")
    assert reference.sum() == 1440
    assert [row["reference_rows"] for row in metadata] == [720, 720]
    assert not reference.iloc[720]
    assert reference.iloc[730]


def test_overlap_distinguishes_row_union_from_same_feature_overlap() -> None:
    masks = {
        "sigma": pd.DataFrame({"x": [True, False, True], "y": [False, False, False]}),
        "hampel": pd.DataFrame({"x": [False, False, False], "y": [True, True, False]}),
        "rolling_hampel": pd.DataFrame({"x": [False, False, True], "y": [False, True, False]}),
    }
    result = overlap_statistics(masks, pd.Series([True, True, False]))
    pair = result["sigma__hampel"]
    assert pair["intersection_rows"] == 1
    assert pair["union_rows"] == 2
    assert pair["row_jaccard"] == .5
    assert sum(pair["same_feature_intersection_counts"].values()) == 0
