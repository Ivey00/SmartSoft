"""Synthetic hourly observations for preprocessing, detectors, and scaling."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from utils.config import get_dataset_config


@pytest.fixture
def make_frame() -> Callable[..., pd.DataFrame]:
    def create(dataset_id: str = "co", n: int = 12, *, start: str = "2020-01-01", station: str = "A") -> pd.DataFrame:
        config = get_dataset_config(dataset_id)
        frame = pd.DataFrame({"timestamp": pd.date_range(start, periods=n, freq="h")})
        if config.station_column:
            frame[config.station_column] = station
        for index, column in enumerate(config.feature_columns):
            frame[column] = "N" if column in config.categorical_columns else np.arange(n, dtype=float) + index + 1
        frame[config.target_column] = np.arange(n, dtype=float) + 10
        return frame

    return create
