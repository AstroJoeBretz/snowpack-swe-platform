import csv
import random
from datetime import datetime

# Columns read from a sample file
FIELDS = ("observed_at", "depth_cm", "air_temp_c")


def read_samples(path) -> list:
    """Return the complete rows of a CSV as dicts; skip rows missing a needed field.

    Each dict has "observed_at" (datetime), "depth_cm" and "air_temp_c" (floats).
    Other columns are ignored.
    """
    with open(path, mode="r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    samples = []
    for row in rows:
        # A blank field reads as "", a field cut off the end of a line as None
        if not all(row[name] for name in FIELDS):
            continue
        samples.append({
            "observed_at": datetime.fromisoformat(row["observed_at"]),
            "depth_cm": float(row["depth_cm"]),
            "air_temp_c": float(row["air_temp_c"]),
        })
    return samples


def fake_device_values(rng: random.Random) -> dict:
    """Generates values for a fake device from the passed random number generator (rng)"""
    fake_device_vals = {}
    fake_device_vals["battery_v"] = round(rng.uniform(3.0, 4.2), 2)
    fake_device_vals["rssi_dbm"] = rng.randint(-120, -50)
    return fake_device_vals
