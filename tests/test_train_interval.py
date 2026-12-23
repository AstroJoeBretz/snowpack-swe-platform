"""Tests for the tables in ml/train_interval.py.

range_table(rows, low, high, dimension) -> per group: rows, share inside the range, median SWE width in cm
station_coverage(rows, low, high) -> the share of each station's rows inside the range
"""

import numpy as np
import pandas as pd
import pytest

from ml.report import DIMENSIONS
from ml.train_interval import range_table, station_coverage


@pytest.fixture
def rows() -> pd.DataFrame:
    """Eight rows at two stations, in Jan-Mar, with an index that is not 0..7."""
    return pd.DataFrame(
        {
            "Site": ["1:XX:SNTL"] * 4 + ["2:XX:SNTL"] * 4,
            "Date": pd.to_datetime(["2021-02-01 08:00"] * 8, utc=True),
            "Snow_Depth": [20.0, 20.0, 100.0, 100.0, 40.0, 40.0, 40.0, 40.0],
            "Elevation": 2000.0,
            "Snow_Class": ["Alpine"] * 4 + ["Taiga"] * 4,
            "Snow_Density": [0.30, 0.30, 0.30, 0.30, 0.20, 0.20, 0.20, 0.20],
        },
        index=[80, 70, 60, 50, 40, 30, 20, 10],
    )


def test_coverage_is_counted_per_group(rows):
    low = np.array([0.25, 0.35, 0.25, 0.25, 0.1, 0.1, 0.1, 0.1])  # row 2 (index 70) is below its range
    high = np.array([0.35, 0.45, 0.35, 0.35, 0.3, 0.3, 0.3, 0.3])
    table = range_table(rows, low, high, "Snow type").set_index("Snow type")
    assert table.loc["Alpine", "Rows"] == 4 and table.loc["Taiga", "Rows"] == 4
    assert table.loc["Alpine", "In range"] == pytest.approx(0.75)
    assert table.loc["Taiga", "In range"] == pytest.approx(1.0)


def test_the_swe_width_is_the_density_range_times_the_depth(rows):
    low, high = np.full(8, 0.2), np.full(8, 0.3)  # 0.1 wide everywhere
    table = range_table(rows, low, high, "Snow type").set_index("Snow type")
    # Alpine depths 20, 20, 100, 100 -> widths 2, 2, 10, 10, median 6; Taiga is 40 deep -> 4
    assert table.loc["Alpine", "Median SWE range (cm)"] == pytest.approx(6.0)
    assert table.loc["Taiga", "Median SWE range (cm)"] == pytest.approx(4.0)


def test_the_ends_of_the_range_count_as_inside(rows):
    table = range_table(rows, np.full(8, 0.30), np.full(8, 0.30), "Snow type").set_index("Snow type")
    assert table.loc["Alpine", "In range"] == 1.0  # the Alpine truth is exactly 0.30
    assert table.loc["Taiga", "In range"] == 0.0


def test_groups_come_in_the_usual_order_and_empty_groups_are_left_out(rows):
    table = range_table(rows, np.zeros(8), np.ones(8), "Snow type")
    assert table["Snow type"].tolist() == ["Alpine", "Taiga"]  # SNOW_CLASSES order, no Tundra, Maritime...


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_every_dimension_works_and_counts_every_row(rows, dimension):
    table = range_table(rows, np.zeros(8), np.ones(8), dimension)
    assert list(table.columns) == [dimension, "Rows", "In range", "Median SWE range (cm)"]
    assert table["Rows"].sum() == 8
    assert (table["In range"] == 1.0).all()


def test_an_unknown_dimension_is_an_error(rows):
    with pytest.raises(ValueError):
        range_table(rows, np.zeros(8), np.ones(8), "Colour")


def test_wrong_number_of_range_values_is_an_error(rows):
    with pytest.raises(ValueError, match="lows and"):
        range_table(rows, np.zeros(7), np.ones(8), "Snow type")
    with pytest.raises(ValueError, match="lows and"):
        range_table(rows, np.zeros(8), np.ones(9), "Snow type")


def test_range_values_are_matched_to_rows_by_position_not_by_index(rows):
    low = np.array([0.31] + [0.0] * 7)  # only the first row (index 80, truth 0.30) is outside
    table = range_table(rows, low, np.ones(8), "Snow type").set_index("Snow type")
    assert table.loc["Alpine", "In range"] == pytest.approx(0.75)


def test_station_coverage_is_the_share_of_each_stations_rows(rows):
    low = np.array([0.0, 0.0, 0.35, 0.35, 0.0, 0.0, 0.0, 0.0])
    result = station_coverage(rows, low, np.ones(8))
    assert result["1:XX:SNTL"] == pytest.approx(0.5)
    assert result["2:XX:SNTL"] == pytest.approx(1.0)
    assert len(result) == 2
