"""Reproducible fault injection on copies, with explicitly synthetic ground truth."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd


@dataclass
class FaultInjection:
    modified: pd.DataFrame
    original: pd.DataFrame
    fault_mask: pd.Series
    measurement_received: pd.Series
    event: dict[str, Any]


def inject_fault(data: pd.DataFrame, *, column: str, fault_type: str, start: Any,
                 duration_hours: int = 1, magnitude: float = 1, station: str | None = None,
                 random_seed: int = 42, partition: str = "validation",
                 allow_test_partition: bool = False, duration_seconds: float | None = None) -> FaultInjection:
    if fault_type not in {"spike", "offset", "drift", "frozen", "missing", "disconnection"}:
        raise ValueError("Unknown fault type.")
    if not isinstance(allow_test_partition, bool):
        raise TypeError("allow_test_partition must be a bool.")
    if partition not in {"train", "validation", "calibration", "test"}:
        raise ValueError("Unknown partition.")
    if partition == "test" and not allow_test_partition:
        raise ValueError("Do not inject/tune supervision faults on final test data without explicit opt-in.")
    if partition == "test" and "partition" not in data:
        raise ValueError("Explicit test injection requires a partition column labeled test.")
    if duration_hours < 1 or not isinstance(duration_hours,int) or not np.isfinite(magnitude):
        raise ValueError("Fault duration must be positive integer hours and magnitude finite.")
    if duration_seconds is not None and (not np.isfinite(duration_seconds) or duration_seconds <= 0):
        raise ValueError('duration_seconds must be positive and finite.')
    if fault_type == "drift" and duration_hours < 2 and duration_seconds is None: raise ValueError("Gradual drift needs at least two hours.")
    if not data.index.is_unique or not data.columns.is_unique: raise ValueError("Fault injection requires unique indices and columns.")
    if column not in data or 'timestamp' not in data or not pd.api.types.is_numeric_dtype(data[column]):
        raise ValueError("A numeric signal and timestamp column are required.")
    original=data.copy(deep=True); result=original.copy(deep=True)
    timestamp=pd.to_datetime(data.timestamp,errors='raise'); first=pd.Timestamp(start)
    duration=pd.Timedelta(seconds=duration_seconds) if duration_seconds is not None else pd.Timedelta(hours=duration_hours)
    selected=timestamp.ge(first)&timestamp.lt(first+duration)
    if station is not None:
        if 'station' not in data: raise ValueError('Station selection requires station metadata.')
        selected &= data.station.eq(station)
    elif 'station' in data and data.station.nunique()>1:
        raise ValueError('Choose one station for fault injection.')
    if not selected.any(): raise ValueError('Fault interval contains no observations.')
    if 'partition' in data:
        source_partitions = data.loc[selected, 'partition']
        if source_partitions.eq('test').any() and (partition != "test" or not allow_test_partition):
            raise ValueError('Selected source observations belong to final test data.')
        if partition == "test" and not source_partitions.eq("test").all():
            raise ValueError("Test injection requires every selected source observation to be labeled test.")
    positions=data.index[selected]
    if not timestamp.loc[positions].is_monotonic_increasing: raise ValueError('Fault observations must be chronological.')
    rng=np.random.default_rng(random_seed)
    if fault_type=='spike':
        chosen=positions[int(rng.integers(len(positions)))]
        selected[:]=False; selected.loc[chosen]=True
        result.loc[chosen,column]+=magnitude
    elif fault_type=='offset': result.loc[selected,column]+=magnitude
    elif fault_type=='drift':
        elapsed=(timestamp.loc[selected]-first)/(duration if duration_seconds is not None else pd.Timedelta(hours=1))
        result.loc[selected,column]+=magnitude*elapsed/(1 if duration_seconds is not None else max(duration_hours-1,1))
    elif fault_type=='frozen':
        past=data.loc[(timestamp<timestamp.loc[positions[0]]) & (data.station.eq(station) if station is not None else True),column].dropna()
        past=past.loc[np.isfinite(past)]
        if past.empty: raise ValueError('Frozen fault needs a finite earlier measurement; no future value is borrowed.')
        result.loc[selected,column]=past.iloc[-1]
    else: result.loc[selected,column]=np.nan
    received=pd.Series(True,index=data.index,name='measurement_received')
    if fault_type=='disconnection': received.loc[selected]=False
    selected=selected.rename('synthetic_fault_mask')
    return FaultInjection(result,original,selected,received,{
        'synthetic_injection':True,'not_environmental_ground_truth':True,'fault_type':fault_type,'column':column,
        'station':station,'start':timestamp.loc[selected].min().isoformat(),'end_exclusive':(first+duration if duration_seconds is not None else timestamp.loc[selected].max()+pd.Timedelta(hours=1)).isoformat(),
        'affected_observations':int(selected.sum()),'magnitude':magnitude,'random_seed':random_seed,'partition':partition,
        'duration_seconds':duration.total_seconds()})
