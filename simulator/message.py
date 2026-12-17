import math
from datetime import datetime, timezone

# Timestamp format required by contracts/README.md (UTC)
DATE_PATTERN = "%Y-%m-%dT%H:%M:%SZ"


def build_reading(sensor_id: str, observed_at: datetime, depth_cm: float, air_temp_c: float, battery_v: float, rssi_dbm: int) -> dict:
    """Build sensor reading to match contracts/ example format"""
    reading = {}
    reading["schema_version"] = 1
    reading["sensor_id"] = str(sensor_id)
    if observed_at.tzinfo is None:
        raise ValueError("No timezone info for observed_at data")
    reading["observed_at"] = observed_at.astimezone(timezone.utc).strftime(DATE_PATTERN)
    if not math.isfinite(depth_cm):
        raise ValueError(f"Expected a finite float for depth_cm, but got: {depth_cm}")
    reading["depth_cm"] = float(depth_cm)
    if not math.isfinite(air_temp_c):
        raise ValueError(f"Expected a finite float for air_temp_c, but got: {air_temp_c}")
    reading["air_temp_c"] = float(air_temp_c)
    if not math.isfinite(battery_v):
        raise ValueError(f"Expected a finite float for battery_v, but got: {battery_v}")
    reading["battery_v"] = float(battery_v)
    reading["rssi_dbm"] = int(rssi_dbm)
    return reading
