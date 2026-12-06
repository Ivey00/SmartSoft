"""Configuration shared by direct CLI scripts and importable modules."""
from pathlib import Path
import math
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    with open(path or Path(__file__).with_name('config.yaml'), encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    for key in ('interval_seconds', 'duration_seconds', 'freshness_seconds', 'http_timeout_seconds'):
        value = config[key]
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if not 1 <= config['mqtt_port'] <= 65535:
        raise ValueError('Invalid MQTT port')
    if not 1 <= config['reconnect_min_seconds'] <= config['reconnect_max_seconds']:
        raise ValueError('Invalid MQTT reconnect bounds')
    for prefix in ('temperature', 'humidity'):
        if not config[f'{prefix}_min'] < config[f'{prefix}_max']:
            raise ValueError(f'Invalid {prefix} range')
    for key in ('startup_wait_seconds', 'alignment_wait_seconds'):
        value = config.get(key, 0)
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if not isinstance(config.get('mqtt_phase_alignment', False), bool):
        raise ValueError('mqtt_phase_alignment must be a boolean')
    output = (PROJECT_ROOT / config['output_directory']).resolve()
    if not output.is_relative_to(PROJECT_ROOT):
        raise ValueError('Output must remain inside SmartSoft')
    config['output_directory'] = output
    return config
