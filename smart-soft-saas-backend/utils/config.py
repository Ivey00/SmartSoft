"""Immutable task definitions resolved relative to the SmartSoft project root."""

from dataclasses import dataclass
from pathlib import Path
import math
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = Path(os.environ.get('SMARTSOFT_DATA_ROOT',str(PROJECT_ROOT))).resolve()
DATASETS_DIR = ASSET_ROOT / "datasets"


@dataclass(frozen=True)
class DatasetConfig:
    """Source metadata and explicit predictor/response separation for a task."""

    dataset_id: str
    display_name: str
    source_name: str
    source_path: Path
    feature_columns: tuple[str, ...]
    target_column: str
    target_unit: str
    timestamp_column: str = "timestamp"
    station_column: str | None = None
    sampling_frequency: str = "1h"
    missing_value_markers: tuple[str | int, ...] = ()
    categorical_columns: tuple[str, ...] = ()


AIR_FEATURES = (
    "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)",
    "PT08.S5(O3)", "T", "RH", "AH",
)
PRSA_COMMON_FEATURES = ("PM2.5", "PM10", "NO2", "CO")

_CONFIGS = {
    "co": DatasetConfig(
        "co", "D1 - CO", "AirQualityUCI", DATASETS_DIR / "AirQualityUCI.csv",
        AIR_FEATURES, "CO(GT)", "mg/m³", missing_value_markers=(-200,),
    ),
    "nox": DatasetConfig(
        "nox", "D2 - NOx", "AirQualityUCI", DATASETS_DIR / "AirQualityUCI.csv",
        AIR_FEATURES, "NOx(GT)", "ppb", missing_value_markers=(-200,),
    ),
    "so2": DatasetConfig(
        "so2", "D3 - SO2", "Beijing PRSA", DATASETS_DIR,
        (*PRSA_COMMON_FEATURES, "O3", "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"),
        "SO2", "µg/m³", station_column="station",
        missing_value_markers=("NA", ""), categorical_columns=("wd",),
    ),
    "o3": DatasetConfig(
        "o3", "D4 - O3", "Beijing PRSA", DATASETS_DIR,
        ("PM2.5", "PM10", "SO2", "NO2", "CO", "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"),
        "O3", "µg/m³", station_column="station",
        missing_value_markers=("NA", ""), categorical_columns=("wd",),
    ),
}

# Two feature profiles of one fifth pollutant task. Separate IDs keep fitted
# schemas, comparisons and inference contracts unambiguous without altering
# the four existing task definitions or saved artifacts.
_CONFIGS['co2'] = DatasetConfig('co2','D5 - CO2 / Full-feature','Bolzano HomeCoach',
    DATASETS_DIR/'processed/bolzano_2024_hourly.csv',('Temperature','Humidity','Noise','Pressure'),'CO2','ppm')
_CONFIGS['co2_esp32'] = DatasetConfig('co2_esp32','D5 - CO2 / ESP32-compatible','Bolzano HomeCoach',
    DATASETS_DIR/'processed/bolzano_2024_hourly.csv',('Temperature','Humidity'),'CO2','ppm')

CO2_TASKS = frozenset({'co2','co2_esp32'})

_CONFIGS['thermal'] = DatasetConfig('thermal','Thermal Monitoring','ESP32 DHT11 and PC telemetry',
    DATASETS_DIR/'thermal_monitoring/raw/thermal_20261205T161934_f945ae5f2553.csv',
    ('cpu_usage_pct','cpu_temperature_c','cpu_package_power_w','cpu_cores_power_w',
     'cpu_platform_power_w','cpu_frequency_mhz','cpu_voltage_v','gpu_usage_pct',
     'ram_usage_pct','storage_temperature_c'),'temperature_c','C',sampling_frequency='2s')


def get_dataset_config(dataset_id: str) -> DatasetConfig:
    """Return a task definition; accept a case-insensitive task identifier."""
    if not isinstance(dataset_id, str) or dataset_id.lower() not in _CONFIGS:
        raise ValueError(f"Unknown dataset ID {dataset_id!r}; choose {', '.join(_CONFIGS)}.")
    return _CONFIGS[dataset_id.lower()]


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Shared deterministic defaults and explicit optional temporal experiments.

    ``wind_direction=None`` enables encoding only when wd is configured as a
    categorical input. Column selectors refer to original numerical inputs.
    """

    hour: bool = True
    day_of_week: bool = True
    month: bool = True
    wind_direction: bool | None = None
    lag_features: bool = False
    rolling_statistics: bool = False
    rate_of_change: bool = False
    missing_indicators: bool = False
    station_encoding: bool = False
    lags: tuple[int, ...] = (1, 3, 6, 12, 24)
    lag_columns: tuple[str, ...] | None = None
    rolling_windows: tuple[int, ...] = (3, 6, 12, 24)
    rolling_stats: tuple[str, ...] = ("mean", "std", "min", "max")
    rolling_columns: tuple[str, ...] | None = None
    rolling_min_periods: int = 1
    rolling_std_ddof: int = 1
    difference_columns: tuple[str, ...] | None = None
    unknown_wind: str = "raise"
    unknown_station: str = "raise"

    def __post_init__(self) -> None:
        for name in ("hour", "day_of_week", "month", "lag_features", "rolling_statistics", "rate_of_change", "missing_indicators", "station_encoding"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        if self.wind_direction is not None and not isinstance(self.wind_direction, bool):
            raise TypeError("wind_direction must be boolean or None.")
        for name in ("lags", "rolling_windows"):
            values = getattr(self, name)
            if not values or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values):
                raise ValueError(f"{name} must contain positive integer hours.")
            object.__setattr__(self, name, tuple(sorted(set(values))))
        if not self.rolling_stats or len(set(self.rolling_stats)) != len(self.rolling_stats) or set(self.rolling_stats) - {"mean", "std", "min", "max"}:
            raise ValueError("rolling_stats must contain unique supported statistic names.")
        object.__setattr__(self, "rolling_stats", tuple(self.rolling_stats))
        if not isinstance(self.rolling_min_periods, int) or isinstance(self.rolling_min_periods, bool) or self.rolling_min_periods < 1:
            raise ValueError("rolling_min_periods must be a positive integer.")
        if self.rolling_statistics and self.rolling_min_periods > min(self.rolling_windows):
            raise ValueError("rolling_min_periods cannot exceed the smallest enabled rolling window.")
        if isinstance(self.rolling_std_ddof, bool) or self.rolling_std_ddof not in (0, 1):
            raise ValueError("rolling_std_ddof must be 0 (population) or 1 (sample).")
        for name in ("lag_columns", "rolling_columns", "difference_columns"):
            columns = getattr(self, name)
            if columns is not None:
                if not columns or not all(isinstance(column, str) for column in columns) or len(set(columns)) != len(columns):
                    raise ValueError(f"{name} must contain unique input column names.")
                object.__setattr__(self, name, tuple(columns))
        if self.unknown_wind not in {"raise", "nan"}:
            raise ValueError("unknown_wind must be 'raise' or 'nan'.")
        if self.unknown_station not in {"raise", "ignore"}:
            raise ValueError("unknown_station must be 'raise' or 'ignore'.")


def get_feature_config(dataset_id: str) -> FeatureEngineeringConfig:
    """Return the shared default, with wind encoding resolved for the source."""
    dataset = get_dataset_config(dataset_id)
    if dataset_id == 'thermal':
        return FeatureEngineeringConfig(hour=False,day_of_week=False,month=False,wind_direction=False,
            lag_features=True,lags=(1,60),rolling_statistics=True,rolling_windows=(60,),
            rolling_min_periods=60,rolling_stats=('mean','std'),rate_of_change=True)
    if dataset_id in CO2_TASKS:
        return FeatureEngineeringConfig(wind_direction=False,lag_features=True,lags=(1,3,6),
            rolling_statistics=True,rolling_windows=(3,6),rolling_min_periods=3,
            rolling_stats=('mean','std'),rate_of_change=True)
    return FeatureEngineeringConfig(wind_direction="wd" in dataset.categorical_columns)


def get_benchmark_config(dataset_id: str) -> 'TimeSeriesConfig':
    """Task-specific benchmark; legacy defaults remain bit-for-bit unchanged."""
    get_dataset_config(dataset_id)
    if dataset_id == 'thermal':
        return TimeSeriesConfig(sampling_frequency='2s',window_size=15,scale_target=True,forward_fill_limit=0)
    return TimeSeriesConfig(scale_target=True,forward_fill_limit=0) if dataset_id in CO2_TASKS else TimeSeriesConfig()


@dataclass(frozen=True)
class TimeSeriesConfig:
    """Conservative chronological benchmark configuration; no implicit context carry."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    validation_start: str | None = None
    test_start: str | None = None
    sampling_frequency: str = "1h"
    window_size: int = 24
    stride: int = 1
    prediction_horizon: int = 0
    feature_scaling_method: str = "standard"
    scale_target: bool = False
    forward_fill_limit: int = 3
    training_median_fallback: bool = False
    missing_input_policy: str = "reject_sequences"
    historical_context_policy: str = "reset"
    cross_partition_context: bool = False
    random_seed: int = 42

    def __post_init__(self) -> None:
        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(isinstance(value, bool) or not math.isfinite(value) or value <= 0 for value in ratios) or not math.isclose(sum(ratios), 1, abs_tol=1e-10):
            raise ValueError("Split ratios must be positive, finite, and sum to one.")
        if (self.validation_start is None) != (self.test_start is None):
            raise ValueError("Supply both validation_start and test_start, or neither.")
        for name, minimum in (("window_size", 1), ("stride", 1), ("prediction_horizon", 0), ("forward_fill_limit", 0), ("random_seed", 0)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.forward_fill_limit > 3:
            raise ValueError("The shared benchmark permits at most three consecutive forward-filled hours.")
        if self.feature_scaling_method not in {"standard", "minmax", "robust"}:
            raise ValueError("Unknown feature scaling method.")
        for name in ("scale_target", "training_median_fallback", "cross_partition_context"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        if self.historical_context_policy != "reset" or self.cross_partition_context:
            raise ValueError("This benchmark supports reset history only; cross-partition context is forbidden.")
        if self.missing_input_policy != "reject_sequences":
            raise ValueError("Unresolved inputs must be retained and rejected at sequence construction.")
        if self.sampling_frequency not in {"1h", "60min", "2s"}:
            raise ValueError("Only hourly sampling is supported by these shared utilities.")
