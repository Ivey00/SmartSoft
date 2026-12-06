"""Discover real LHM IDs by context, type and name. No guessed optional IDs."""
from .data_validator import number
import math

FEATURES = {
    'cpu_usage_pct': ('%', 0, 100), 'cpu_temperature_c': ('C', -20, 150),
    'cpu_package_power_w': ('W', 0, 2000), 'cpu_cores_power_w': ('W', 0, 2000),
    'cpu_platform_power_w': ('W', 0, 3000), 'cpu_frequency_mhz': ('MHz', 0, 15000),
    'cpu_voltage_v': ('V', 0, 5), 'gpu_usage_pct': ('%', 0, 100),
    'gpu_temperature_c': ('C', -20, 150), 'ram_usage_pct': ('%', 0, 100),
    'fan_speed_rpm': ('RPM', 0, 50000), 'storage_temperature_c': ('C', -20, 150),
}
CONFIRMED = {'cpu_voltage_v': '/intelcpu/0/voltage/0',
             'cpu_package_power_w': '/intelcpu/0/power/0',
             'cpu_cores_power_w': '/intelcpu/0/power/1',
             'cpu_platform_power_w': '/intelcpu/0/power/4'}
FALLBACKS = {'cpu_usage_pct': 'psutil.cpu_percent', 'ram_usage_pct': 'psutil.virtual_memory',
             'cpu_frequency_mhz': 'psutil.cpu_freq'}


def discover(node, path=''):
    if not isinstance(node, dict):
        raise ValueError('Hardware tree nodes must be JSON objects')
    path = f"{path}/{node.get('Text', '')}"
    found = []
    if node.get('SensorId'):
        if not isinstance(node['SensorId'], str):
            raise ValueError('SensorId must be text')
        raw = node.get('Value')
        if isinstance(raw, float) and not math.isfinite(raw):
            raw = repr(raw)
        found.append({'id': node['SensorId'], 'name': str(node.get('Text', '')).strip(),
                      'type': node.get('Type', ''), 'path': path, 'raw_value': raw,
                      'value': number(raw, unit=True), 'source': 'LibreHardwareMonitor',
                      'unit': str(raw).split()[-1] if isinstance(raw, str) and len(raw.split()) > 1 else None,
                      'excluded': node.get('Text') == 'CPU Memory' and node.get('Type') == 'Power'})
    children = node.get('Children', [])
    if not isinstance(children, list):
        raise ValueError('Hardware Children must be a list')
    for child in children:
        found.extend(discover(child, path))
    return found


def build_mapping(sensors):
    mapping = {}
    for feature in FEATURES:
        candidates = []
        for s in sensors:
            sid, name, kind = s['id'].lower(), s['name'].lower(), s['type'].lower()
            cpu = 'cpu' in sid and 'gpu' not in sid
            match = (
                (feature in CONFIRMED and s['id'] == CONFIRMED[feature]) or
                (feature == 'cpu_usage_pct' and cpu and kind == 'load' and name == 'cpu total') or
                (feature == 'cpu_temperature_c' and cpu and kind == 'temperature' and name in ('core average', 'cpu average')) or
                (feature == 'cpu_frequency_mhz' and cpu and kind == 'clock' and ('core' in name) and 'bus' not in name) or
                (feature == 'gpu_usage_pct' and 'gpu' in sid and kind == 'load' and name in ('gpu core', 'gpu total', 'd3d 3d')) or
                (feature == 'gpu_temperature_c' and 'gpu' in sid and kind == 'temperature' and name in ('gpu core', 'gpu temperature')) or
                (feature == 'ram_usage_pct' and sid.startswith('/ram/') and kind == 'load' and name == 'memory') or
                (feature == 'fan_speed_rpm' and kind == 'fan' and ('cpu' in name or 'cpu' in s['path'].lower())) or
                (feature == 'storage_temperature_c' and sid.startswith('/nvme/') and kind == 'temperature' and name == 'composite temperature')
            )
            if match and not s['excluded']:
                candidates.append(s['id'])
        # Multi-core clocks are an explicitly documented arithmetic mean, not an arbitrary core.
        ambiguous = len(candidates) > 1 and feature != 'cpu_frequency_mhz'
        mapping[feature] = {'sensor_ids': [] if ambiguous else candidates,
                            'candidates': candidates, 'ambiguous': ambiguous,
                            'aggregation': 'mean' if feature == 'cpu_frequency_mhz' else 'single',
                            'unit': FEATURES[feature][0], 'fallback': FALLBACKS.get(feature),
                            'source': 'LibreHardwareMonitor' if candidates and not ambiguous else FALLBACKS.get(feature),
                            'available_at_discovery': False}
        values = [s['value'] for s in sensors if s['id'] in mapping[feature]['sensor_ids']]
        mapping[feature]['available_at_discovery'] = bool(values) and all(number(v, *FEATURES[feature][1:]) is not None for v in values)
    return mapping


def extract(sensors, mapping):
    by_id = {s['id']: s for s in sensors}
    values, sources, issues = {}, {}, {}
    for feature, spec in mapping.items():
        ids = spec['sensor_ids']
        raw = [by_id.get(sid, {}).get('value') for sid in ids]
        valid = [number(v, *FEATURES[feature][1:]) for v in raw]
        values[feature] = sum(valid) / len(valid) if valid and all(v is not None for v in valid) else None
        sources[feature] = 'LibreHardwareMonitor' if values[feature] is not None else None
        if ids and values[feature] is None:
            issues[feature] = 'INVALID_OR_MISSING_HARDWARE_VALUE'
    return values, sources, issues
