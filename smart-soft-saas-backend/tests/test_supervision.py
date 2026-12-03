"""Unit tests for event-level fault and alarm matching."""

import numpy as np
import pandas as pd
import pytest

from utils.supervision import evaluate_fault_events


def evaluate(fault, alarm, *, start="2024-01-01", **kwargs):
    timestamps = pd.date_range(start, periods=len(fault), freq="h")
    return evaluate_fault_events(timestamps, fault, alarm, **kwargs)


def test_fault_and_alarm_start_at_same_instant():
    result = evaluate(
        [0, 1, 1, 0],
        [0, 1, 0, 0],
    )

    assert result["true_positive_events"] == 1
    assert result["false_positive_alarm_events"] == 0
    assert result["false_negative_events"] == 0
    assert result["matches"][0]["delay_hours"] == 0


def test_alarm_starting_before_fault_is_matched_by_temporal_overlap():
    """Current policy matches any overlap, even if the alarm predates the fault."""
    result = evaluate(
        [0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0],
    )

    assert result["true_positive_events"] == 1
    assert result["false_positive_alarm_events"] == 0
    assert result["false_negative_events"] == 0
    assert result["matches"] == [{
        "fault_start": "2024-01-01T02:00:00",
        "alarm_start": "2024-01-01T02:00:00",
        "delay_hours": 0.0,
    }]


def test_alarm_entirely_outside_fault_is_false_positive():
    result = evaluate([0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1])

    assert result["true_positive_events"] == 0
    assert result["false_positive_alarm_events"] == 1
    assert result["false_negative_events"] == 1
    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["f1"] == 0


def test_fault_without_alarm_is_missed():
    result = evaluate([0, 1, 1, 0], [0, 0, 0, 0])

    assert result["true_positive_events"] == 0
    assert result["false_positive_alarm_events"] == 0
    assert result["false_negative_events"] == 1
    assert result["precision"] is None
    assert result["recall"] == 0
    assert result["f1"] == 0


def test_multiple_faults_and_alarm_episodes_match_one_to_one():
    result = evaluate(
        [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    )

    assert result["true_positive_events"] == 2
    assert result["false_positive_alarm_events"] == 1
    assert result["false_negative_events"] == 0
    assert len(result["matches"]) == 2


def test_precision_recall_and_f1_are_event_level_metrics():
    result = evaluate(
        [0, 1, 0, 0, 1, 0, 0],
        [0, 1, 0, 1, 0, 0, 0],
    )

    # One matched event, one missed event, and one alarm episode without overlap.
    assert result["true_positive_events"] == 1
    assert result["false_positive_alarm_events"] == 1
    assert result["false_negative_events"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)


def test_detection_delay_is_from_fault_start_to_first_in_fault_alarm():
    result = evaluate(
        [0, 0, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0],
    )

    assert result["detection_delays_hours"] == [2.0]
    assert result["mean_detection_delay_hours"] == 2.0


def test_recovery_delay_uses_first_alarm_free_time_after_fault_end():
    result = evaluate(
        [0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 0, 0],
    )

    # The fault ends exclusively at hour 4; the first alarm-free sample is hour 5.
    assert result["recovery_delays_hours"] == [1.0]


def test_recovery_delay_is_none_when_no_alarm_free_observation_follows():
    result = evaluate(
        [0, 1, 1, 0, 0],
        [0, 1, 1, 1, 1],
    )

    assert result["recovery_delays_hours"] == [None]


def test_mask_lengths_must_match_timestamps_and_each_other():
    timestamps = pd.date_range("2024-01-01", periods=3, freq="h")
    with pytest.raises(ValueError, match="aligned masks"):
        evaluate_fault_events(timestamps, [0, 1], [0, 1])
    with pytest.raises(ValueError, match="aligned masks"):
        evaluate_fault_events(timestamps, [0, 1, 0], [0, 1])


@pytest.mark.parametrize(
    "timestamps",
    [
        pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 01:00"]),
        pd.to_datetime(["2024-01-01 00:00", "2024-01-01 02:00", "2024-01-01 01:00"]),
    ],
    ids=["duplicate", "non-chronological"],
)
def test_timestamps_must_be_unique_and_chronological(timestamps):
    with pytest.raises(ValueError, match="unique chronological timestamps"):
        evaluate_fault_events(timestamps, [0, 1, 0], [0, 1, 0])


@pytest.mark.parametrize(
    "fault, alarm",
    [
        ([0, np.nan, 0], [0, 0, 0]),
        ([0, 2, 0], [0, 0, 0]),
        ([0, 0, 0], [0, np.nan, 0]),
        ([0, 0, 0], [0, -1, 0]),
    ],
    ids=["fault-missing", "fault-non-binary", "alarm-missing", "alarm-non-binary"],
)
def test_masks_must_be_binary_without_missing_values(fault, alarm):
    with pytest.raises(ValueError, match="binary values without missing entries"):
        evaluate(fault, alarm)


@pytest.mark.parametrize(
    "keyword",
    ["output_available", "soft_sensor_available"],
)
def test_availability_arrays_must_align_with_event_masks(keyword):
    timestamps = pd.date_range("2024-01-01", periods=3, freq="h")
    with pytest.raises(ValueError, match="availability must align"):
        evaluate_fault_events(
            timestamps, [0, 1, 0], [0, 1, 0], **{keyword: [True, False]},
        )


def test_aligned_availability_arrays_are_summarized():
    result = evaluate(
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        output_available=[True, True, False, True],
        soft_sensor_available=[True, False, True, True],
    )

    assert result["output_availability"] == pytest.approx(0.75)
    assert result["soft_sensor_availability"] == pytest.approx(0.75)
