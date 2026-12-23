import csv
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, strategies as st

from ml.features import (
    BASE_FEATURES,
    HISTORY_DAYS,
    HISTORY_FEATURES,
    SNOW_CLASSES,
    NotEnoughHistory,
    base_features,
    day_of_water_year,
    history_features,
    pistocchi_day,
    swe_cm,
)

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


# --- history_features ---------------------------------------------------------

@pytest.fixture
def history_data(example_data) -> dict:
    """A reading of 12 cm on Sep 30 2010, with a week of earlier depths in cm."""
    day = example_data["observed_on"]
    earlier = {day - timedelta(days=n): 10.0 + n for n in range(1, 9)}  # 11 cm yesterday ... 18 cm eight days ago
    return {**example_data, "earlier_depths": earlier}


def test_history_features_valid_case(history_data):
    result = history_features(**history_data)
    assert list(result) == list(HISTORY_FEATURES)
    assert result["depth_cm"] == 12
    assert result["depth_change_1d"] == pytest.approx(12 - 11)
    assert result["depth_change_7d"] == pytest.approx(12 - 17)


def test_history_starts_with_the_base_features(history_data):
    base_input = {key: value for key, value in history_data.items() if key != "earlier_depths"}
    result = history_features(**history_data)
    assert {key: result[key] for key in BASE_FEATURES} == base_features(**base_input)


def test_history_looks_back_one_and_seven_days():
    # Pinned so a change to the look-back days is a deliberate decision: the trained model depends on them
    assert HISTORY_DAYS == (1, 7)
    assert HISTORY_FEATURES == BASE_FEATURES + ("depth_change_1d", "depth_change_7d")


def test_history_measures_each_change_from_the_right_day(example_data):
    day = example_data["observed_on"]
    earlier = {day - timedelta(days=1): 20.0, day - timedelta(days=7): 5.0}
    result = history_features(**example_data, earlier_depths=earlier)
    assert result["depth_change_1d"] == pytest.approx(-8)  # 12 now, 20 yesterday: the snow settled
    assert result["depth_change_7d"] == pytest.approx(7)  # 12 now, 5 a week ago: it snowed


def test_history_ignores_days_it_does_not_need(history_data):
    unneeded = {key: value for key, value in history_data["earlier_depths"].items()
                if key not in {history_data["observed_on"] - timedelta(days=n) for n in HISTORY_DAYS}}
    assert unneeded  # the fixture holds days 2-6 and 8 as well
    history_data["earlier_depths"] = {key: value for key, value in history_data["earlier_depths"].items()
                                      if key not in unneeded}
    assert history_features(**history_data)["depth_change_7d"] == pytest.approx(-5)
    history_data["earlier_depths"].update({key: 9999.0 for key in unneeded})  # junk on other days changes nothing
    assert history_features(**history_data)["depth_change_7d"] == pytest.approx(-5)


@pytest.mark.parametrize("days", HISTORY_DAYS)
def test_history_needs_every_day_it_looks_back(history_data, days):
    del history_data["earlier_depths"][history_data["observed_on"] - timedelta(days=days)]
    with pytest.raises(NotEnoughHistory, match=(history_data["observed_on"] - timedelta(days=days)).isoformat()):
        history_features(**history_data)


def test_history_with_no_readings_is_not_enough(example_data):
    with pytest.raises(NotEnoughHistory):
        history_features(**example_data, earlier_depths={})


def test_not_enough_history_is_a_value_error(example_data):
    # Callers that catch NotEnoughHistory use the Base model; one that catches ValueError still sees it
    assert issubclass(NotEnoughHistory, ValueError)


def test_history_does_not_count_a_reading_from_the_wrong_year(history_data):
    day = history_data["observed_on"]
    history_data["earlier_depths"] = {day.replace(year=day.year - 1) - timedelta(days=n): 10.0 for n in HISTORY_DAYS}
    with pytest.raises(NotEnoughHistory):
        history_features(**history_data)


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf, -math.inf, None, "deep"])
@pytest.mark.parametrize("days", HISTORY_DAYS)
def test_history_rejects_a_bad_earlier_depth(history_data, days, bad):
    history_data["earlier_depths"][history_data["observed_on"] - timedelta(days=days)] = bad
    with pytest.raises((ValueError, TypeError)):
        history_features(**history_data)


def test_history_rejects_a_bad_earlier_depth_with_a_value_error_that_names_the_day(history_data):
    day = history_data["observed_on"] - timedelta(days=7)
    history_data["earlier_depths"][day] = math.nan
    with pytest.raises(ValueError, match=day.isoformat()):
        history_features(**history_data)


def test_history_earlier_depth_of_zero_is_accepted(history_data):
    history_data["earlier_depths"][history_data["observed_on"] - timedelta(days=7)] = 0
    assert history_features(**history_data)["depth_change_7d"] == pytest.approx(12)


def test_history_earlier_days_must_be_plain_dates(history_data):
    day = history_data["observed_on"] - timedelta(days=1)
    history_data["earlier_depths"][datetime(day.year, day.month, day.day, 8)] = 11.0
    with pytest.raises(TypeError, match="plain dates"):
        history_features(**history_data)


@pytest.mark.parametrize("field, value", [("snow_class", "Glacier"), ("depth_cm", -1), ("latitude", math.nan)])
def test_history_rejects_what_base_features_rejects(history_data, field, value):
    history_data[field] = value
    with pytest.raises(ValueError):
        history_features(**history_data)


def test_history_needs_a_plain_date(history_data):
    history_data["observed_on"] = datetime(2010, 9, 30, 8)
    with pytest.raises(TypeError, match="must be a date"):
        history_features(**history_data)


def test_history_works_across_a_year_and_water_year_boundary():
    earlier = {date(2020, 12, 31): 40.0, date(2020, 12, 25): 30.0}
    result = history_features(50, date(2021, 1, 1), 2000, "Alpine", 45, -110, earlier)
    assert result["depth_change_1d"] == pytest.approx(10)
    assert result["depth_change_7d"] == pytest.approx(20)
    leap = {date(2020, 2, 29): 10.0, date(2020, 2, 23): 10.0}
    assert history_features(10, date(2020, 3, 1), 2000, "Alpine", 45, -110, leap)["depth_change_1d"] == 0


def test_history_gives_plain_python_numbers(history_data):
    history_data["earlier_depths"] = {key: np.float64(value) for key, value in history_data["earlier_depths"].items()}
    result = history_features(**history_data)
    assert all(type(value) in (int, float) for value in result.values())
    json.dumps(result)


@given(
    st.floats(min_value=0, max_value=1500),
    st.floats(min_value=0, max_value=1500),
    st.floats(min_value=0, max_value=1500),
    st.dates(min_value=date(1980, 1, 1), max_value=date(2100, 12, 31)),
)
def test_history_changes_are_depth_now_minus_depth_then(now, yesterday, week_ago, day):
    earlier = {day - timedelta(days=1): yesterday, day - timedelta(days=7): week_ago}
    result = history_features(now, day, 2000, "Alpine", 45, -110, earlier)
    assert result["depth_change_1d"] == pytest.approx(now - yesterday)
    assert result["depth_change_7d"] == pytest.approx(now - week_ago)
