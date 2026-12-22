"""Tests for ml/prepare.py: getting the dataset ready for the model.

add_coordinates(df, coordinates) -> df with latitude and longitude added; stations without
                                    coordinates are dropped. Row order and index are kept.
make_features(df) -> table of exactly the BASE_FEATURES columns, same index as df.
"""

import math

import pandas as pd
import pytest

from ml.features import BASE_FEATURES, SNOW_CLASSES, base_features
from ml.prepare import COORDINATES_PATH, add_coordinates, load_coordinates, make_features


@pytest.fixture
def readings() -> pd.DataFrame:
    """Four rows from three stations, with an index that is not 0..3 so a lost index shows up."""
    return pd.DataFrame(
        {
            "Site": ["1:XX:SNTL", "2:XX:SNTL", "1:XX:SNTL", "3:XX:SNTL"],
            "Date": pd.to_datetime(
                ["2020-10-01 08:00", "2021-01-15 08:00", "2021-01-16 09:00", "2021-03-01 08:00"], utc=True),
            "Snow_Depth": [20.0, 55.0, 60.0, 80.0],
            "Elevation": [1500.0, 2200.0, 1500.0, 3000.0],
            "Snow_Class": ["Alpine", "Maritime", "Alpine", "Tundra"],
            "SWE": [4.0, 15.0, 17.0, 28.0],
            "Snow_Density": [0.2, 0.27, 0.28, 0.35],
        },
        index=[10, 20, 30, 40],
    )


@pytest.fixture
def coordinates() -> pd.DataFrame:
    """Coordinates for stations 1 and 2 only: station 3 has none."""
    return pd.DataFrame(
        {"site": ["2:XX:SNTL", "1:XX:SNTL", "9:XX:SNTL"],  # not in the same order as the readings
         "latitude": [46.0, 45.0, 10.0],
         "longitude": [-111.0, -110.0, -100.0]}
    )


@pytest.fixture
def located(readings, coordinates) -> pd.DataFrame:
    return add_coordinates(readings, coordinates)


# --- add_coordinates ----------------------------------------------------------

def test_each_row_gets_its_own_stations_coordinates(located):
    assert located.loc[10, ["latitude", "longitude"]].tolist() == [45.0, -110.0]
    assert located.loc[20, ["latitude", "longitude"]].tolist() == [46.0, -111.0]
    assert located.loc[30, ["latitude", "longitude"]].tolist() == [45.0, -110.0]


def test_stations_without_coordinates_are_dropped(located):
    assert list(located.index) == [10, 20, 30]  # station 3's row (40) is gone, the order is kept
    assert "3:XX:SNTL" not in set(located["Site"])


def test_other_rows_and_columns_are_unchanged(readings, located):
    original = readings.drop(index=40)
    assert list(located.columns) == list(readings.columns) + ["latitude", "longitude"]
    pd.testing.assert_frame_equal(located[readings.columns], original)


def test_a_station_in_the_coordinates_but_not_the_data_adds_nothing(located):
    assert len(located) == 3  # station 9 has coordinates but no readings


def test_add_coordinates_does_not_change_its_inputs(readings, coordinates):
    readings_before, coordinates_before = readings.copy(), coordinates.copy()
    add_coordinates(readings, coordinates)
    pd.testing.assert_frame_equal(readings, readings_before)
    pd.testing.assert_frame_equal(coordinates, coordinates_before)


def test_no_matching_station_gives_an_empty_table(readings):
    nowhere = pd.DataFrame({"site": ["9:XX:SNTL"], "latitude": [1.0], "longitude": [2.0]})
    result = add_coordinates(readings, nowhere)
    assert result.empty
    assert list(result.columns) == list(readings.columns) + ["latitude", "longitude"]


def test_a_station_listed_twice_is_an_error(readings, coordinates):
    twice = pd.concat([coordinates, coordinates.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        add_coordinates(readings, twice)


def test_the_saved_coordinates_file_is_usable():
    coordinates = load_coordinates(COORDINATES_PATH)
    assert list(coordinates.columns) == ["site", "latitude", "longitude"]
    assert len(coordinates) > 800
    assert not coordinates["site"].duplicated().any()
    assert coordinates["latitude"].between(-90, 90).all()
    assert coordinates["longitude"].between(-180, 180).all()


# --- make_features ------------------------------------------------------------

def test_features_have_exactly_the_model_columns_in_order(located):
    assert list(make_features(located).columns) == list(BASE_FEATURES)


def test_features_keep_the_index(located):
    assert list(make_features(located).index) == [10, 20, 30]


def test_feature_values_for_one_row(located):
    row = make_features(located).loc[20]
    assert row["depth_cm"] == 55.0
    assert row["day_of_water_year"] == 107  # Jan 15 is 107 days into the water year
    assert row["elevation_m"] == 2200.0
    assert row["snow_class"] == SNOW_CLASSES.index("Maritime")
    assert row["latitude"] == 46.0
    assert row["longitude"] == -111.0


def test_every_row_matches_the_single_reading_function(located):
    features = make_features(located)
    for index, row in located.iterrows():
        expected = base_features(row["Snow_Depth"], row["Date"].date(), row["Elevation"],
                                 row["Snow_Class"], row["latitude"], row["longitude"])
        assert features.loc[index].to_dict() == pytest.approx(expected)


def test_the_day_is_counted_from_the_utc_date(located):
    # 03:00 UTC on Oct 1 is still Sep 30 in Pacific time, but the day comes from the UTC date
    located.loc[10, "Date"] = pd.Timestamp("2020-10-01 03:00", tz="UTC")
    assert make_features(located).loc[10, "day_of_water_year"] == 1


def test_the_answers_never_reach_the_features(located):
    columns = set(make_features(located).columns)
    assert not columns & {"SWE", "Snow_Density"}


def test_make_features_does_not_change_its_input(located):
    before = located.copy()
    make_features(located)
    pd.testing.assert_frame_equal(located, before)


def test_no_rows_gives_an_empty_table_with_the_columns(located):
    result = make_features(located.iloc[0:0])
    assert result.empty
    assert list(result.columns) == list(BASE_FEATURES)


@pytest.mark.parametrize(
    "column, value",
    [
        ("Snow_Class", "Glacier"),
        ("Snow_Depth", math.nan),
        ("Snow_Depth", -1.0),
        ("Elevation", math.nan),
        ("latitude", math.nan),
        ("longitude", 200.0),
    ],
)
def test_a_bad_row_stops_the_whole_table(located, column, value):
    located.loc[20, column] = value
    with pytest.raises(ValueError):
        make_features(located)


def test_a_missing_date_stops_the_whole_table(located):
    located.loc[20, "Date"] = pd.NaT
    with pytest.raises(TypeError):
        make_features(located)
