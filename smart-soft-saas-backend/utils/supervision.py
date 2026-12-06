"""Incremental, model-independent sensor supervision; flags do not confirm failure."""

from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SupervisionConfig:
    residual_threshold: float | None = None
    reference_mean: float | None = None
    reference_std: float | None = None
    cusum_k: float | None = None
    cusum_h: float | None = None
    alarm_reset_policy: str = "on_alarm"
    warmup_observations: int = 3
    persistence_observations: int = 2
    recovery_observations: int = 3
    frozen_observations: int | None = None
    frozen_tolerance: float = 0.0
    spike_threshold: float | None = None
    drift_threshold_per_hour: float | None = None
    drift_window: int = 6
    timeout_hours: float = 2.0
    reference_scope: str = "NOT_CONFIGURED"
    sampling_seconds: float = 3600.0
    sampling_tolerance_seconds: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.sampling_seconds) or self.sampling_seconds <= 0 or not np.isfinite(self.sampling_tolerance_seconds) or not 0 <= self.sampling_tolerance_seconds < self.sampling_seconds:
            raise ValueError('Invalid supervision sampling interval/tolerance.')
        for name in ("residual_threshold", "spike_threshold", "drift_threshold_per_hour", "cusum_h", "reference_std", "timeout_hours"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite when configured.")
        if self.cusum_k is not None and (not np.isfinite(self.cusum_k) or self.cusum_k < 0):
            raise ValueError("CUSUM allowance must be finite and nonnegative.")
        if self.reference_mean is not None and not np.isfinite(self.reference_mean):
            raise ValueError("Reference mean must be finite.")
        cusum = (self.reference_mean, self.reference_std, self.cusum_k, self.cusum_h)
        if any(value is not None for value in cusum) and any(value is None for value in cusum):
            raise ValueError("CUSUM requires explicit mean, standard deviation, k and h together.")
        if self.reference_scope not in {"NOT_CONFIGURED", "train", "calibration", "validation"}:
            raise ValueError("Never calibrate supervision on the final test partition.")
        if any(value is not None for value in cusum) and self.reference_scope == "NOT_CONFIGURED":
            raise ValueError("CUSUM references need an explicit train/calibration/validation scope.")
        for name in ("warmup_observations", "persistence_observations", "recovery_observations", "drift_window"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError("Supervision observation counts must be positive integers.")
        if self.drift_window < 2 or (self.frozen_observations is not None and self.frozen_observations < 2):
            raise ValueError("Drift/frozen histories need at least two observations.")
        if self.frozen_tolerance < 0 or not np.isfinite(self.frozen_tolerance):
            raise ValueError("Frozen tolerance must be finite and nonnegative.")
        if self.alarm_reset_policy not in {"on_alarm", "manual", "recovery"}:
            raise ValueError("Unknown alarm reset policy.")


def calibrate_residual_reference(residuals: Any, *, partition: str = "train") -> dict[str, Any]:
    if partition not in {"train", "calibration", "validation"}:
        raise ValueError("Final test data cannot calibrate supervision.")
    values = np.asarray(residuals, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Calibration requires at least two finite residuals.")
    std = float(values.std(ddof=0))
    if std <= 0:
        raise ValueError("Constant calibration residuals require an independently justified positive scale; none is invented.")
    return {"reference_mean": float(values.mean()), "reference_std": std,
            "reference_scope": partition, "calibration_observations": len(values),
            "thresholds": "NOT_CONFIGURED; k/h and physical thresholds must be supplied explicitly."}


def check_input_health(values: Any, required_features: list[str] | None = None, *, original_missing_mask: Any = None) -> dict[str, Any]:
    if required_features is not None:
        if not isinstance(values, dict): raise TypeError("Named required features need a mapping.")
        missing = [name for name in required_features if name not in values]
        array = np.asarray([values.get(name, np.nan) for name in required_features], dtype=float)
    else:
        missing = []
        array = np.asarray(list(values.values()) if isinstance(values,dict) else values, dtype=float)
    originally_missing=0
    if original_missing_mask is not None:
        mask=np.asarray(original_missing_mask)
        if not np.isin(mask,[0,1,False,True]).all(): raise ValueError('Original input-health masks must be binary without missing entries.')
        originally_missing=int(mask.astype(bool).sum())
    return {"inputs_available": bool(array.size and not missing and np.isfinite(array).all() and originally_missing==0),
            "missing_feature_names": missing, "nonfinite_values": int((~np.isfinite(array)).sum()),
            "original_missing_values":originally_missing,
            "interpretation": "Every required independent input/context value must be finite; no replacement is made."}


@dataclass
class _StationState:
    last_timestamp: pd.Timestamp | None = None
    last_received: pd.Timestamp | None = None
    seen: int = 0
    positive: float = 0.0
    negative: float = 0.0
    latched: bool = False
    suspect_count: int = 0
    recovery_count: int = 0
    status: str = "WARMING_UP"
    confirmed_recovery: bool = False
    measurements: deque = field(default_factory=deque)
    residuals: deque = field(default_factory=deque)


class SensorSupervisor:
    """Per-station causal state, with physical health separate from input health.

    z=(actual-estimate-mu)/sigma; C+ = max(0,C+ + z-k),
    C- = max(0,C- - z-k). An alarm occurs at C+>=h or C->=h.
    Statistical evidence yields SUSPECT only. FAULT requires an explicit
    external confirmed_fault flag. Trusted finite physical values are retained
    by default even when statistically suspicious.
    """

    def __init__(self, config: SupervisionConfig | None = None):
        self.config = SupervisionConfig() if config is None else config
        self._states: dict[str, _StationState] = {}

    def reset(self, station: str | None = None) -> None:
        if station is None:
            self._states.clear()
        else:
            self._states.pop(station, None)

    def save_config(self, path: Path | str) -> None:
        destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(asdict(self.config), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_config(cls, path: Path | str) -> "SensorSupervisor":
        return cls(SupervisionConfig(**json.loads(Path(path).read_text(encoding="utf-8"))))

    def update(self, *, timestamp: Any, measured_value: float | None, predicted_value: float | None,
               inputs_available: bool, station: str = "single_series", confirmed_fault: bool = False,
               measurement_trusted: bool = True, estimate_trusted: bool = True,
               measurement_received: bool = True, input_values: Any = None, input_missing_mask: Any = None) -> dict[str, Any]:
        moment = pd.Timestamp(timestamp)
        if pd.isna(moment):
            raise ValueError("A valid timestamp is required.")
        state = self._states.setdefault(station, _StationState())
        if state.last_timestamp is not None and moment <= state.last_timestamp:
            raise ValueError("Supervision timestamps must strictly increase within each station.")
        config = self.config
        if input_values is not None:
            inputs_available = inputs_available and check_input_health(input_values,original_missing_mask=input_missing_mask)["inputs_available"]
        elif input_missing_mask is not None:
            original_mask=np.asarray(input_missing_mask)
            if not np.isin(original_mask,[0,1,False,True]).all(): raise ValueError('Original input-health masks must be binary without missing entries.')
            inputs_available = inputs_available and not original_mask.astype(bool).any()
        gap = state.last_timestamp is not None and abs((moment-state.last_timestamp).total_seconds()-config.sampling_seconds) > config.sampling_tolerance_seconds
        if gap:
            state.measurements.clear(); state.residuals.clear()
            state.positive = state.negative = 0.0
            state.suspect_count = state.recovery_count = 0
        state.last_timestamp = moment
        if measurement_received:
            state.last_received = moment
        timeout = state.last_received is None or moment - state.last_received > pd.Timedelta(hours=config.timeout_hours)
        measured_ok = measured_value is not None and bool(np.isfinite(measured_value)) and measurement_received and not timeout
        estimate_ok = predicted_value is not None and bool(np.isfinite(predicted_value)) and inputs_available and estimate_trusted
        residual = float(measured_value - predicted_value) if measured_ok and estimate_ok else None
        state.seen += 1
        evidence = []
        methods = []
        if not measured_ok:
            evidence.append("timeout" if timeout else "measurement_not_received" if not measurement_received else "missing_measurement" if measured_value is None or np.isnan(measured_value) else "nonfinite_measurement")
            methods.append("availability")
        if not inputs_available:
            evidence.append("independent_inputs_unavailable")
        if measured_ok:
            if config.spike_threshold is not None and state.measurements and abs(float(measured_value) - state.measurements[-1]) > config.spike_threshold:
                evidence.append("spike_or_step_candidate"); methods.append("past_difference")
            state.measurements.append(float(measured_value))
            limit = max(config.frozen_observations or 2, 2)
            while len(state.measurements) > limit:
                state.measurements.popleft()
            if config.frozen_observations is not None and len(state.measurements) >= config.frozen_observations and np.ptp(state.measurements) <= config.frozen_tolerance:
                evidence.append("possible_frozen_measurement"); methods.append("past_range")
        else:
            state.measurements.clear()
        cusum_alarm = False
        if residual is not None:
            state.residuals.append((moment, residual))
            while len(state.residuals) > max(config.drift_window, config.persistence_observations):
                state.residuals.popleft()
            if config.residual_threshold is not None and abs(residual - (config.reference_mean or 0)) > config.residual_threshold:
                evidence.append("residual_threshold"); methods.append("residual")
                recent = list(state.residuals)[-config.persistence_observations:]
                if len(recent) == config.persistence_observations and all(abs(value - (config.reference_mean or 0)) > config.residual_threshold for _, value in recent) and len({np.sign(value - (config.reference_mean or 0)) for _, value in recent}) == 1:
                    evidence.append("persistent_offset_candidate")
            if config.drift_threshold_per_hour is not None and len(state.residuals) >= config.drift_window:
                recent = list(state.residuals)[-config.drift_window:]
                hours = (recent[-1][0] - recent[0][0]) / pd.Timedelta(hours=1)
                if hours > 0 and abs((recent[-1][1] - recent[0][1]) / hours) > config.drift_threshold_per_hour:
                    evidence.append("drift_candidate"); methods.append("past_residual_slope")
            if config.cusum_h is not None and state.seen > config.warmup_observations:
                z = (residual - config.reference_mean) / config.reference_std
                state.positive = max(0.0, state.positive + z - config.cusum_k)
                state.negative = max(0.0, state.negative - z - config.cusum_k)
                cusum_alarm = max(state.positive, state.negative) >= config.cusum_h
                if config.alarm_reset_policy == "manual":
                    state.latched |= cusum_alarm
                    cusum_alarm = state.latched
                if cusum_alarm:
                    evidence.append("cusum_candidate"); methods.append("cusum")
        else:
            # Do not estimate an unobserved residual or bridge unsupported monitoring gaps.
            state.residuals.clear()
            state.positive = state.negative = 0.0
        if config.alarm_reset_policy == "manual" and state.latched:
            cusum_alarm = True
            if "cusum_candidate" not in evidence:
                evidence.append("cusum_candidate"); methods.append("cusum")
        positive, negative = state.positive, state.negative
        suspicious = any(name in evidence for name in ("spike_or_step_candidate", "possible_frozen_measurement", "residual_threshold", "drift_candidate", "cusum_candidate"))
        state.suspect_count = state.suspect_count + 1 if suspicious else 0
        previous = state.status
        if confirmed_fault:
            status = "FAULT"; state.confirmed_recovery = True; state.recovery_count = 0
            evidence.append("externally_confirmed_fault"); methods.append("external_confirmation")
        elif not measured_ok:
            status = "UNAVAILABLE"; state.recovery_count = 0
        elif state.seen <= config.warmup_observations:
            status = "WARMING_UP"
        elif suspicious and (state.suspect_count >= config.persistence_observations or cusum_alarm):
            status = "SUSPECT"; state.recovery_count = 0
        elif previous in {"FAULT", "SUSPECT", "UNAVAILABLE", "RECOVERING"} or state.confirmed_recovery:
            state.recovery_count = state.recovery_count + 1 if not suspicious and residual is not None else 0
            status = "NORMAL" if state.recovery_count >= config.recovery_observations else "RECOVERING"
            if status == "NORMAL":
                state.confirmed_recovery = False
                if config.alarm_reset_policy == "recovery":
                    state.positive = state.negative = 0.0
        else:
            status = "NORMAL"
        state.status = status
        if cusum_alarm and config.alarm_reset_policy == "on_alarm":
            state.positive = state.negative = 0.0
        physical_trusted = measured_ok and measurement_trusted and not confirmed_fault and not state.confirmed_recovery
        if physical_trusted:
            output, source = float(measured_value), "physical"
        elif (not measured_ok or confirmed_fault or state.confirmed_recovery) and estimate_ok:
            output, source = float(predicted_value), "soft_sensor"
        else:
            output, source = None, "unavailable"
        return {"timestamp": moment.isoformat(), "station": station, "sensor_status": status,
            "fault_type": evidence, "detection_method": sorted(set(methods)),
            "measured_value": float(measured_value) if measured_value is not None and np.isfinite(measured_value) else None,
            "estimated_value": float(predicted_value) if predicted_value is not None and np.isfinite(predicted_value) else None,
            "residual": residual, "alarm": bool(confirmed_fault or not measured_ok or (state.seen > config.warmup_observations and (cusum_alarm or state.suspect_count >= config.persistence_observations))),
            "confirmed_fault": bool(confirmed_fault), "confidence": None,
            "inputs_available": bool(inputs_available), "estimate_available": bool(estimate_ok),
            "original_input_mask_provided": input_missing_mask is not None,
            "residual_monitoring_available": residual is not None,
            "output_available": output is not None, "output_value": output, "output_source": source,
            "cusum_positive": positive, "cusum_negative": negative,
            "threshold_configuration": "CONFIGURED" if any(value is not None for value in (config.residual_threshold, config.cusum_h, config.frozen_observations, config.spike_threshold, config.drift_threshold_per_hour)) else "NOT_CONFIGURED",
            "interpretation": "Statistical candidates are not confirmed sensor failures; physical suspicious values are not automatically corrected."}

    def check_timeout(self, timestamp: Any, *, station: str = "single_series", predicted_value: float | None = None,
                      inputs_available: bool = False) -> dict[str, Any]:
        return self.update(timestamp=timestamp, measured_value=None, predicted_value=predicted_value,
                           inputs_available=inputs_available, station=station, measurement_received=False)


def evaluate_fault_events(timestamps: Any, fault_mask: Any, alarm_mask: Any, *, output_available: Any = None, soft_sensor_available: Any = None, sampling_seconds: float = 3600, sampling_tolerance_seconds: float = 0) -> dict[str, Any]:
    """Match contiguous alarm episodes to fault intervals by any temporal overlap.

    One-to-one greedy chronological matching. Alarm episodes without overlap are
    false positives. Delay begins at the first in-event alarm, never negative.
    Recovery delay is time from fault end-exclusive to the first later alarm-free
    observed timestamp; absent recovery remains null (right-censored).
    """
    time = pd.DatetimeIndex(timestamps)
    raw_truth, raw_alarms = np.asarray(fault_mask), np.asarray(alarm_mask)
    if raw_truth.ndim!=1 or raw_alarms.ndim!=1 or not np.isin(raw_truth,[0,1,False,True]).all() or not np.isin(raw_alarms,[0,1,False,True]).all():
        raise ValueError('Event annotations and alarm masks must be aligned binary values without missing entries.')
    truth, alarms = raw_truth.astype(bool), raw_alarms.astype(bool)
    if len(time) != len(truth) or truth.shape != alarms.shape or truth.ndim != 1 or time.hasnans or not time.is_monotonic_increasing or time.has_duplicates:
        raise ValueError("Event evaluation requires aligned masks and unique chronological timestamps.")
    continuity = np.r_[False, np.abs(np.diff(time.as_unit('ns').asi8)/1e9-sampling_seconds) <= sampling_tolerance_seconds] if len(time) else np.array([],dtype=bool)
    def intervals(mask):
        if not len(mask): return []
        starts=np.flatnonzero(mask & ~(np.r_[False,mask[:-1]] & continuity))
        ends=np.flatnonzero(mask & ~(np.r_[mask[1:],False] & np.r_[continuity[1:],False]))
        return list(zip(starts.tolist(),ends.tolist()))
    faults, episodes = intervals(truth), intervals(alarms)
    used=set(); matches=[]; delays=[]; recovery=[]
    for first,last in faults:
        matching=next((i for i,(a,b) in enumerate(episodes) if i not in used and a<=last and b>=first),None)
        if matching is not None:
            used.add(matching); a,b=episodes[matching]
            delay=float((time[max(first,a)]-time[first])/pd.Timedelta(hours=1)); delays.append(delay)
            matches.append({'fault_start':time[first].isoformat(),'alarm_start':time[max(first,a)].isoformat(),'delay_hours':delay})
        later=np.flatnonzero((np.arange(len(time))>last)&~alarms)
        recovery.append(float(max((time[later[0]]-(time[last]+pd.Timedelta(seconds=sampling_seconds)))/pd.Timedelta(hours=1),0)) if matching is not None and len(later) else None)
    tp,fp,fn=len(used),len(episodes)-len(used),len(faults)-len(used)
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    healthy=int((~truth).sum())
    availability=np.asarray(output_available,dtype=bool) if output_available is not None else None
    if availability is not None and availability.shape!=truth.shape: raise ValueError('Output availability must align.')
    soft=np.asarray(soft_sensor_available,dtype=bool) if soft_sensor_available is not None else None
    if soft is not None and soft.shape!=truth.shape: raise ValueError('Soft sensor availability must align.')
    return {'ground_truth_required':True,'true_positive_events':tp,'false_positive_alarm_events':fp,'false_negative_events':fn,
            'precision':precision,'recall':recall,'f1':f1,'false_alarm_observation_rate':float((alarms&~truth).sum()/healthy) if healthy else None,
            'detection_delays_hours':delays,'mean_detection_delay_hours':float(np.mean(delays)) if delays else None,
            'recovery_delays_hours':recovery,'fault_observation_coverage':float((alarms&truth).sum()/truth.sum()) if truth.any() else None,
            'soft_sensor_availability':float(soft.mean()) if soft is not None and len(soft) else None,
            'output_availability':float(availability.mean()) if availability is not None and len(availability) else None,
            'matches':matches,'matching_policy':'One-to-one chronological interval overlap; unpaired alarm episodes are false positives. All supplied observations used; no real-data fault metrics without annotations.'}
