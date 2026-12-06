"""Validation preserves raw observations, never imputes or repairs them."""
import json
import base64
import math
import re
from datetime import datetime, timezone


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def number(value, lower=None, upper=None, unit=False):
    if value is None or isinstance(value, bool):
        return None
    try:
        if unit and isinstance(value, str):
            match = re.fullmatch(r'\s*([-+]?\d+(?:[.,]\d+)?)\s*[^\d]*', value)
            if not match:
                return None
            value = match.group(1).replace(',', '.')
        result = float(value)
        if not math.isfinite(result) or (lower is not None and result < lower) or (upper is not None and result > upper):
            return None
        return result
    except (ValueError, TypeError, OverflowError):
        return None


def parse_payload(payload, config):
    errors = []
    result = {'temperature_c': None, 'humidity_pct': None, 'uptime_ms': None,
              'raw_temperature': None, 'raw_humidity': None, 'errors': errors}
    raw_bytes = payload.encode('utf-8') if isinstance(payload, str) else bytes(payload)
    result['raw_payload_base64'] = base64.b64encode(raw_bytes[:4096]).decode('ascii')
    result['raw_payload_bytes'] = len(raw_bytes)
    result['raw_payload_truncated'] = len(raw_bytes) > 4096
    try:
        if len(payload) > 4096:
            raise ValueError('payload exceeds 4096 bytes')
        data = json.loads(payload)
        if not isinstance(data, dict):
            raise ValueError('payload must be an object')
    except (ValueError, UnicodeError, TypeError) as exc:
        errors.append(f'INVALID_JSON: {exc}')
        return result
    if data.get('sensor') != 'DHT11':
        errors.append('UNEXPECTED_SENSOR')
    for source, dest, prefix in [('temperature', 'temperature_c', 'temperature'), ('humidity', 'humidity_pct', 'humidity')]:
        raw = data.get(source)
        # JSON text also safely preserves nonfinite input tokens without writing NaN as a number.
        result[f'raw_{source}'] = json.dumps(raw, ensure_ascii=True)
        result[dest] = number(raw, config[f'{prefix}_min'], config[f'{prefix}_max'])
        if result[dest] is None:
            errors.append(f'{source.upper()}_' + ('MISSING' if raw is None else 'INVALID'))
    uptime = number(data.get('uptime_ms'), 0, 2**32 - 1)
    if uptime is None or not uptime.is_integer():
        errors.append('UPTIME_INVALID')
    else:
        result['uptime_ms'] = int(uptime)
    return result
