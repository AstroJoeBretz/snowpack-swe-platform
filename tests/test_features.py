import csv
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, strategies as st

from ml.features import BASE_FEATURES, SNOW_CLASSES, base_features, day_of_water_year, pistocchi_day, swe_cm

STATIONS = Path(__file__).resolve().parent.parent / "simulator" / "stations.csv"


def test_day_of_water_year():
    assert day_of_water_year(date(2020, 10, 1)) == 1
    assert day_of_water_year(date(2020, 9, 30)) == 366
    assert day_of_water_year(date(2021, 9, 30)) == 365
    assert day_of_water_year(date(2020, 12, 31)) == 92
    assert day_of_water_year(date(2021, 12, 31)) == 92
    assert day_of_water_year(date(2020, 1, 1)) == 93
    assert day_of_water_year(date(2021, 1, 1)) == 93


@pytest.mark.parametrize(
        "date_str, p_day",
        [
            ("2006-11-16", 16),
            ("2013-01-23", 84),
            ("2010-03-22", 142),
            ("2014-05-21", 202),
            ("2011-03-09", 129),
            # October wraps to the end of the Pistocchi year
            ("2013-10-01", 335),
            ("2006-10-31", 365),
            ("2012-10-31", 366),  # leap year (Feb 2012)
            # boundary: Oct 31 is the last day, Nov 1 starts again at 1
            ("2025-10-31", 365),
            ("2025-11-01", 1),
        ]
)
def test_pistocchi_day(date_str, p_day):
    dt_date = date.fromisoformat(date_str)
    assert pistocchi_day(dt_date) == p_day


def test_swe_cm():
    assert swe_cm(100, 0.1) == pytest.approx(10)
    assert swe_cm(50, 0.2) == pytest.approx(10)
    assert swe_cm(0, 0.5) == pytest.approx(0)
    with pytest.raises(ValueError):
        swe_cm(-20, 0.5)
    with pytest.raises(ValueError):
        swe_cm(20, -0.5)


@given(st.dates(min_value=date(1900, 1, 1), max_value=date(2100, 12, 31)))
@example(date(2010, 9, 30))
def test_day_of_water_year_hypothesis(day):
    result = day_of_water_year(day)
    tomorrow = day + timedelta(days=1)
    tomorrow_result = day_of_water_year(tomorrow)
    assert 1 <= result <= 366
    if tomorrow == date(tomorrow.year, 10, 1):
        assert tomorrow_result == 1
    else:
        assert tomorrow_result == result + 1


@pytest.fixture
def example_data() -> dict:
    data = {
        "depth_cm": 12,
        "observed_on": date(2010, 9, 30),
        "elevation_m": 1201,
        "snow_class": "Taiga",
        "latitude": 45.5,
        "longitude": -110
    }
    return data


def test_base_features_valid_case(example_data):
    result = base_features(**example_data)
    assert list(result.keys()) == list(BASE_FEATURES)
    assert result["depth_cm"] == 12
    assert result["day_of_water_year"] == 365
    assert result["elevation_m"] == 1201
    assert result["snow_class"] == SNOW_CLASSES.index("Taiga")
    assert result["latitude"] == 45.5
    assert result["longitude"] == -110


# --- base_features: day count -------------------------------------------------

@pytest.mark.parametrize(
    "day, expected",
    [
        (date(2020, 10, 1), 1),
        (date(2020, 10, 15), 15),  # not the Pistocchi count, which would give 349
        (date(2020, 12, 31), 92),
        (date(2020, 9, 30), 366),  # water year 2019-20 contains Feb 29
        (date(2021, 9, 30), 365),
    ],
)
def test_base_features_day_count(example_data, day, expected):
    example_data["observed_on"] = day
    assert base_features(**example_data)["day_of_water_year"] == expected


@pytest.mark.parametrize(
    "observed_on",
    [datetime(2020, 10, 1, 8, 0), pd.Timestamp("2020-10-01 08:00"), "2020-10-01", None],
)
def test_base_features_needs_a_plain_date(example_data, observed_on):
    # A datetime is a date subclass, so it needs an explicit check; callers use .date()
    example_data["observed_on"] = observed_on
    with pytest.raises(TypeError, match="must be a date"):
        base_features(**example_data)


# --- base_features: snow class ------------------------------------------------

def test_snow_class_order_is_fixed():
    # The trained model knows each class by its position, so reordering breaks every prediction
    assert SNOW_CLASSES == ("Alpine", "Taiga", "Tundra", "Maritime", "Ephemeral", "Prairie")


@pytest.mark.parametrize("position, snow_class", list(enumerate(SNOW_CLASSES)))
def test_snow_class_becomes_its_position(example_data, position, snow_class):
    example_data["snow_class"] = snow_class
    assert base_features(**example_data)["snow_class"] == position


@pytest.mark.parametrize("snow_class", ["Glacier", "", "alpine", "ALPINE", " Alpine", None, 3])
def test_unknown_snow_class_is_rejected(example_data, snow_class):
    example_data["snow_class"] = snow_class
    with pytest.raises(ValueError):
        base_features(**example_data)


def test_every_demo_station_has_a_known_snow_class():
    with open(STATIONS, newline="", encoding="utf-8") as f:
        classes = {row["snow_class"] for row in csv.DictReader(f)}
    assert classes <= set(SNOW_CLASSES)


# --- base_features: bad input -------------------------------------------------

@pytest.mark.parametrize(
    "field, value",
    [
        ("depth_cm", -0.1),
        ("depth_cm", math.nan),
        ("depth_cm", math.inf),
        ("elevation_m", -100.1),
        ("elevation_m", 6000.1),
        ("elevation_m", math.nan),
        ("elevation_m", math.inf),
        ("latitude", 90.01),
        ("latitude", -90.01),
        ("latitude", math.nan),
        ("latitude", math.inf),
        ("longitude", 180.01),
        ("longitude", -180.01),
        ("longitude", math.nan),
        ("longitude", -math.inf),
    ],
)
def test_bad_input_is_rejected(example_data, field, value):
    example_data[field] = value
    with pytest.raises(ValueError):
        base_features(**example_data)


@pytest.mark.parametrize(
    "field, value",
    [
        ("depth_cm", 0),  # too shallow is decided by the Lambda, not here
        ("elevation_m", -100),
        ("elevation_m", 6000),
        ("latitude", 90),
        ("latitude", -90),
        ("longitude", 180),
        ("longitude", -180),
    ],
)
def test_edge_values_are_accepted(example_data, field, value):
    example_data[field] = value
    assert base_features(**example_data)[field] == value


# --- base_features: types and properties --------------------------------------

def test_numpy_inputs_give_plain_python_values(example_data):
    example_data.update(depth_cm=np.float64(12.5), elevation_m=np.int64(1201),
                        latitude=np.float32(45.5), longitude=np.float64(-110.5))
    result = base_features(**example_data)
    assert all(type(value) in (int, float) for value in result.values())
    json.dumps(result)  # numpy numbers would raise here


@given(
    st.floats(min_value=0, max_value=1500),
    st.dates(min_value=date(1980, 1, 1), max_value=date(2100, 12, 31)),
    st.floats(min_value=-100, max_value=6000),
    st.sampled_from(SNOW_CLASSES),
    st.floats(min_value=-90, max_value=90),
    st.floats(min_value=-180, max_value=180),
)
def test_valid_input_always_gives_valid_features(depth, day, elevation, snow_class, lat, lon):
    result = base_features(depth, day, elevation, snow_class, lat, lon)
    assert list(result) == list(BASE_FEATURES)
    assert 1 <= result["day_of_water_year"] <= 366
    assert 0 <= result["snow_class"] < len(SNOW_CLASSES)
