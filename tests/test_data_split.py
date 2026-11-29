import numpy as np
import pandas as pd
import pytest

from utils.config import TimeSeriesConfig
from utils.data_split import split_chronologically


def test_ratios_use_timestamps_before_label_filter(make_frame):
    data = make_frame(n=100)
    data.loc[:60, "CO(GT)"] = np.nan
    split = split_chronologically(data, "co")
    assert [len(frame) for frame in split.frames.values()] == [70, 15, 15]
    assert split.train.timestamp.max() < split.validation.timestamp.min() < split.test.timestamp.min()
    assert split.metadata["partitions"]["train"]["missing_targets"] == 61
    assert set(split.train.timestamp).isdisjoint(split.validation.timestamp)


def test_shared_global_prsa_dates_with_unequal_station_coverage(make_frame):
    first = make_frame("so2", n=100, station="A")
    second = make_frame("so2", n=100, station="B").drop(index=range(5, 50))
    data = pd.concat([first, second], ignore_index=True)
    split = split_chronologically(data, "so2")
    assert split.validation.timestamp.min() == first.timestamp.iloc[70]
    for frame in split.frames.values():
        assert set(frame.station) == {"A", "B"}
    explicit = split_chronologically(data, "so2", TimeSeriesConfig(validation_start=str(first.timestamp.iloc[60]), test_start=str(first.timestamp.iloc[90])))
    assert explicit.train.timestamp.max() < first.timestamp.iloc[60]


@pytest.mark.parametrize("kwargs", [{"train_ratio": .8}, {"test_ratio": 0}, {"train_ratio": np.nan}, {"validation_start": "2020-01-01"}, {"window_size": 0}, {"stride": 0}, {"cross_partition_context": True}])
def test_invalid_configuration(kwargs):
    with pytest.raises((ValueError, TypeError)):
        TimeSeriesConfig(**kwargs)


def test_invalid_explicit_boundaries(make_frame):
    with pytest.raises(ValueError):
        split_chronologically(make_frame(n=100), "co", TimeSeriesConfig(validation_start="2021-01-01", test_start="2022-01-01"))
