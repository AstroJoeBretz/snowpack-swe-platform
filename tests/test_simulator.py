import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from simulator.message import build_reading
from services.ingest.handler import parse_reading, check_quality


@pytest.fixture
def args() -> dict:
    return {
        "sensor_id": "sim-001",
        "observed_at": datetime(2026, 12, 8, 19, 0, tzinfo=timezone.utc),
        "depth_cm": 42.5,
        "air_temp_c": -6.1,
        "battery_v": 3.71,
        "rssi_dbm": -87
    }


def test_build_reading_parses(args):
    built_reading = build_reading(**args)
    parsed_reading = parse_reading(json.dumps(build_reading(**args)))
    assert built_reading == parsed_reading


def test_build_reading_check_quality(args):
    built_reading = build_reading(**args)
    assert check_quality(built_reading) == []


@pytest.mark.parametrize("offset_h, expected_dt", [
    (-7, "2026-12-09T02:00:00Z"),
    (4, "2026-12-08T15:00:00Z")
])
def test_build_reading_utc_timezone(args, offset_h, expected_dt):
    offset_dt = datetime(2026, 12, 8, 19, 0, tzinfo=timezone(timedelta(hours=offset_h)))
    built_reading = build_reading(**(args | {"observed_at": offset_dt}))
    assert built_reading["observed_at"] == expected_dt


def test_build_reading_naive_datetime(args):
    # "Naive" means a datetime with no time zone: 19:00, but 19:00 where?
    naive_datetime = datetime(2026, 12, 8, 19, 0)
    with pytest.raises(ValueError):
        build_reading(**(args | {"observed_at": naive_datetime}))


@pytest.mark.parametrize("field", ["depth_cm", "air_temp_c", "battery_v"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_build_reading_rejects_missing_or_infinite(args, field, value):
    with pytest.raises(ValueError):
        build_reading(**(args | {field: value}))


def test_build_reading_accepts_numpy_numbers(args):
    # pandas rows hold NumPy types, and json.dumps refuses np.int64
    numpy_args = args | {
        "depth_cm": np.float64(42.5),
        "air_temp_c": np.float32(-6.5),
        "battery_v": np.float64(3.71),
        "rssi_dbm": np.int64(-87),
    }
    built_reading = build_reading(**numpy_args)
    assert parse_reading(json.dumps(built_reading)) == built_reading
    assert type(built_reading["depth_cm"]) is float
    assert type(built_reading["air_temp_c"]) is float
    assert type(built_reading["rssi_dbm"]) is int


def test_build_reading_keeps_a_spike_for_the_lambda_to_flag(args):
    built_reading = build_reading(**(args | {"depth_cm": 2000}))
    assert built_reading["depth_cm"] == 2000
    assert check_quality(built_reading) == ["depth_cm"]
