"""Tests for the snowpack readings queue Lambda handler"""

import json
import math
from pathlib import Path

import pytest
from hypothesis import given, example, strategies as st

from services.ingest.handler import parse_reading, check_quality, predict, REQUIRED_KEYS, SCHEMA_VERSIONS
from ml.formulas import pistocchi_density

EXAMPLE = Path(__file__).parent.parent / "contracts" / "sensor_reading.example.json"

@pytest.fixture
def example_reading() -> dict:
    """Return an example reading"""
    with EXAMPLE.open("r", encoding="utf-8") as f:
        data: dict = json.load(f)

    return data

#  Tests for parse_reading()
@pytest.mark.parametrize(
    "reading", [
        "abc",
        "{incorrect json}",
        "[1,2]",
        "null",
        "27",
        '"text"'
    ]
)
def test_parse_reading_invalid_body(reading):
    with pytest.raises(ValueError):
        parse_reading(reading)


def test_parse_reading_accepts_the_example(example_reading):
    result = parse_reading(json.dumps(example_reading))
    assert result == example_reading


@pytest.mark.parametrize("version", SCHEMA_VERSIONS)
def test_parse_reading_accepts_valid_versions(example_reading, version):
    result = parse_reading(json.dumps(example_reading | {"schema_version": version}))
    assert result == example_reading | {"schema_version": version}


@pytest.mark.parametrize(
    "mods",
    [
        # ({"schema_version": 2}),
        ({"sensor_id": "a"}),
        ({"depth_cm": 0}),
        ({"depth_cm": 41}),
        ({"air_temp_c": -21}),
        ({"rssi_dbm": 0}),
    ]
)
def test_parse_reading_accepts_valid_variations(example_reading, mods):
    result = parse_reading(json.dumps(example_reading | mods))
    assert result == example_reading | mods


@pytest.mark.parametrize(
    "mods",
    [
        ({"schema_version": "a"}),
        ({"schema_version": True}),
        ({"schema_version": False}),
        ({"schema_version": 50}),
        ({"sensor_id": ""}),
        ({"sensor_id": "a 2"}),
        ({"sensor_id": 123}),
        ({"sensor_id": "c"*65}),
        ({"sensor_id": "test-01\n"}),
        ({"observed_at": "2021-02-29T10:00:00Z"}),
        ({"observed_at": "21-02-28T10:00:00Z"}),
        ({"observed_at": "2021-2-28T10:00:00Z"}),
        ({"observed_at": 123}),
        ({"rssi_dbm": True}),
        ({"rssi_dbm": -10.2}),
    ]
)
def test_parse_reading_invalid_inputs(example_reading, mods):
    test_reading = example_reading | mods
    with pytest.raises(ValueError):
        parse_reading(json.dumps(test_reading))


@pytest.mark.parametrize("field", ["depth_cm", "air_temp_c", "battery_v"])
@pytest.mark.parametrize("val", ["abc", None, True, math.nan, 1e400])
def test_parse_reading_invalid_number_field(example_reading, field, val):
    with pytest.raises(ValueError):
        parse_reading(json.dumps(example_reading | {field: val}))


def test_parse_reading_extra_field(example_reading):
    result = parse_reading(json.dumps(example_reading | {"extra": 10}))
    assert result == example_reading


@pytest.mark.parametrize("field", list(REQUIRED_KEYS))
def test_parse_reading_one_field_removed(example_reading, field):
    test_reading = {k: v for k, v in example_reading.items() if k != field}
    with pytest.raises(ValueError):
        parse_reading(json.dumps(test_reading))


@given(st.text())
@example("")
@example('{"key": "value"}')
@example("[]")
def test_parse_reading_any_text(text: str):
    try:
        result = parse_reading(text)
    except ValueError:
        return
    assert isinstance(result, dict)

#  Tests for check_quality()
def test_check_quality_within_range(example_reading):
    assert check_quality(example_reading) == []


@pytest.mark.parametrize(
    "mods", [
        {"depth_cm": 0},
        {"depth_cm": 1500},
        {"air_temp_c": -60},
        {"air_temp_c": 50},
        {"battery_v": 0},
        {"battery_v": 6},
        {"rssi_dbm": -140},
        {"rssi_dbm": 0},
    ]
)
def test_check_quality_range_boundary(example_reading, mods):
    results = check_quality(example_reading | mods)
    assert results == []


@pytest.mark.parametrize(
    "mods", [
        {"depth_cm": -0.001},
        {"depth_cm": 1500.001},
        {"air_temp_c": -60.001},
        {"air_temp_c": 50.001},
        {"battery_v": -0.001},
        {"battery_v": 6.001},
        {"rssi_dbm": -141},
        {"rssi_dbm": 1},
    ]
)
def test_check_quality_outside_range(example_reading, mods):
    results = check_quality(example_reading | mods)
    assert results == list(mods.keys())

#  Tests for predict()
def test_predict_valid_input(example_reading):
    preds = predict(example_reading)
    assert preds["density_g_cm3"] == pytest.approx((200 + 38 + 61) * 1e-3)
    assert preds["swe_cm"] == pytest.approx(preds["density_g_cm3"] * 42.5)


@pytest.mark.parametrize(
    "observed_at, density",
    [
        ("2013-01-23T19:00:00Z", (200 + 84 + 61) * 1e-3),
        ("2014-05-21T19:00:00Z", (200 + 202 + 61) * 1e-3),
        ("2013-10-01T19:00:00Z", (200 + 335 + 61) * 1e-3),  # October wraps to the end of the year
    ],
)
def test_predict_density_by_date(example_reading, observed_at, density):
    preds = predict(example_reading | {"observed_at": observed_at})
    assert preds["density_g_cm3"] == pytest.approx(density)


@pytest.mark.parametrize("mods", [{"depth_cm": 4.999}, {"depth_cm": 5}])
def test_predict_depth_boundary(example_reading, mods):
    preds = predict(example_reading | mods)
    if mods["depth_cm"] < 5:
        assert preds["swe_cm"] is None
        assert preds["status"] == "too_shallow"
    else:
        assert preds["swe_cm"] == pytest.approx(preds["density_g_cm3"] * mods["depth_cm"])
        assert preds["status"] == "ok"
