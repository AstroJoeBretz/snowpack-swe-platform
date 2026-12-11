import json
import re
import math
from datetime import datetime

from ml import formulas, features

# Required keys in sensor reading
REQUIRED_KEYS = {
    "schema_version",
    "sensor_id",
    "observed_at",
    "depth_cm",
    "air_temp_c",
    "battery_v",
    "rssi_dbm"
    }
# Supported schema_version values
SCHEMA_VERSIONS = [1]
# Supported sensor_id pattern
SENSOR_ID_PATTERN = r"[A-Za-z0-9-]{1,64}"
# Standard UTC date format pattern
DATE_PATTERN = "%Y-%m-%dT%H:%M:%SZ"

def is_finite_number(val):
    is_finite_int = (
        isinstance(val, int)
        and not isinstance(val, bool)
    )
    is_finite_float = (
        isinstance(val, float)
        and math.isfinite(val)
    )
    return is_finite_int or is_finite_float


def parse_reading(body) -> dict:
    """Convert json string into dict."""
    try:
        contents = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError("Failed to load content.") from exc
    if not isinstance(contents, dict):
        raise ValueError(f"dict type expected; {type(contents)} type was passed.")
    missing_keys = REQUIRED_KEYS - contents.keys()
    if missing_keys:
        raise ValueError(f"Missing required keys: {sorted(missing_keys)}.")

    version = contents["schema_version"]
    if type(version) is not int:
        raise ValueError(f"schema_version must be int, not {type(version)}.")
    if version not in SCHEMA_VERSIONS:
        raise ValueError(f"schema_version ({version}) is not supported: ({SCHEMA_VERSIONS}).")

    sensor_id = contents["sensor_id"]
    if not isinstance(sensor_id, str):
        raise ValueError(f"sensor_id must be str, not {type(sensor_id)}.")
    if not re.fullmatch(SENSOR_ID_PATTERN, sensor_id):
        raise ValueError(f"sensor_id ({sensor_id}) is not supported.")

    observed_at = contents["observed_at"]
    if not isinstance(observed_at, str):
        raise ValueError(f"observed_at must be a str, not {type(observed_at)}.")
    if not datetime.strptime(observed_at, DATE_PATTERN).strftime(DATE_PATTERN) == observed_at:
        raise ValueError(f"observed_at in incorrect format. Expected 'YYYY-MM-DDTHH:MM:SSZ', but got '{contents['observed_at']}'.")

    depth = contents["depth_cm"]
    if not is_finite_number(depth):
        raise ValueError(f"depth_cm must be a finite number, not {depth}.")

    air_temp = contents["air_temp_c"]
    if not is_finite_number(air_temp):
        raise ValueError(f"air_temp_c must be a finite number, not {air_temp}.")

    battery_v = contents["battery_v"]
    if not is_finite_number(battery_v):
        raise ValueError(f"battery_v must be a finite number, not {battery_v}.")

    rssi_dbm = contents["rssi_dbm"]
    if not type(rssi_dbm) is int:
        raise ValueError(f"rssi_dbm must be an int, not {rssi_dbm}.")

    return {k: contents[k] for k in REQUIRED_KEYS}


def check_quality(reading: dict) -> list:
    """Checks ranges of reading values, returns list of problems (empty means fine)"""
    problems = []
    if reading["depth_cm"] < 0 or reading["depth_cm"] > 1500:
        problems.append("depth_cm")
    if reading["air_temp_c"] < -60 or reading["air_temp_c"] > 50:
        problems.append("air_temp_c")
    if reading["battery_v"] < 0 or reading["battery_v"] > 6:
        problems.append("battery_v")
    if reading["rssi_dbm"] < -140 or reading["rssi_dbm"] > 0:
        problems.append("rssi_dbm")
    return problems


def predict(reading: dict) -> dict:
    """Return density and SWE from checked reading."""
    observed_date = datetime.strptime(reading["observed_at"], DATE_PATTERN).date()
    pistocchi_dowy = features.pistocchi_day(observed_date)
    depth_cm = reading["depth_cm"]
    density = formulas.pistocchi_density(pistocchi_dowy)
    if depth_cm < 5:
        return {
            "density_g_cm3": density,
            "swe_cm": None,
            "status": "too_shallow"
        }
    else:
        return {
            "density_g_cm3": density,
            "swe_cm": features.swe_cm(depth_cm, density),
            "status": "ok"
        }


def store_reading(table, item):
    """Write reading to DynamoDB table. Return if new or repeat reading."""


def handler(event, context):
    """Loop through records, parse/predict/store readings, report failed messages."""


