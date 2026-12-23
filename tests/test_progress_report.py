"""Tests for the pure helpers in scripts/make_progress_report.py (the drawing itself is checked by looking at the page)."""

import pandas as pd
import pytest

from scripts.fetch_state_outlines import OUTPUT as STATES_FILE
from scripts.make_progress_report import binned_quantiles, load_state_rings, pick_winters, water_year


def test_water_year_is_named_for_the_year_it_ends_in():
    dates = pd.Series(pd.to_datetime(["2020-09-30", "2020-10-01", "2021-01-15", "2021-09-30"], utc=True))
    assert water_year(dates).tolist() == [2020, 2021, 2021, 2021]


@pytest.fixture
def readings() -> pd.DataFrame:
    """Alpine station A has 150 readings in winter 2021 and 130 in 2022; B has 150 in 2021; Taiga station C has 50."""
    def block(site, snow_class, start, n):
        return pd.DataFrame({"Site": site, "Snow_Class": snow_class,
                             "Date": pd.date_range(start, periods=n, freq="D", tz="UTC")})
    return pd.concat([block("A", "Alpine", "2020-11-01", 150), block("A", "Alpine", "2021-11-01", 130),
                      block("B", "Alpine", "2020-11-01", 150), block("C", "Taiga", "2020-11-01", 50)], ignore_index=True)


def test_the_winter_with_the_most_readings_is_picked(readings):
    assert pick_winters(readings, ["Alpine"]) == [("A", 2021)]  # A and B tie on 150; the lower name wins


def test_a_type_without_a_long_enough_winter_is_left_out(readings):
    assert pick_winters(readings, ["Alpine", "Taiga"]) == [("A", 2021)]
    assert pick_winters(readings, ["Taiga"], minimum_days=50) == [("C", 2021)]


def test_an_unknown_type_is_left_out(readings):
    assert pick_winters(readings, ["Glacier"]) == []


def test_blocks_of_days_get_their_own_quantiles():
    days = pd.Series(list(range(1, 15)) * 100)
    values = days.map(lambda day: 0.2 if day <= 7 else 0.4)  # days 1-7 are all 0.2 and days 8-14 are all 0.4
    table = binned_quantiles(days, values, width=7, min_count=1)
    assert table["median"].tolist() == pytest.approx([0.2, 0.4])
    assert table["day"].tolist() == pytest.approx([4.0, 11.0])
    assert list(table.columns) == ["day", "low", "median", "high"]


def test_blocks_with_too_few_readings_are_dropped():
    days = pd.Series([1] * 400 + [8] * 10)  # the second block starts right after the first
    values = pd.Series([0.3] * 410)
    assert len(binned_quantiles(days, values, width=7, min_count=300)) == 1
    assert len(binned_quantiles(days, values, width=7, min_count=5)) == 2


def test_only_the_longest_unbroken_run_of_blocks_is_kept():
    # Blocks 0, 1, 2 have data, block 3 and 4 are empty, and block 5 has a few more readings than the threshold
    days = pd.Series([1] * 400 + [8] * 400 + [15] * 400 + [36] * 400)
    values = pd.Series([0.3] * len(days))
    table = binned_quantiles(days, values, width=7, min_count=300)
    assert table["day"].tolist() == [1.0, 8.0, 15.0]  # the lone block at day 36 would have been joined to them by a line


def test_no_blocks_gives_an_empty_table():
    table = binned_quantiles(pd.Series([1, 2, 3]), pd.Series([0.2, 0.2, 0.2]), min_count=300)
    assert table.empty


def test_a_missing_outline_file_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_state_outlines"):
        load_state_rings(tmp_path / "nothing.json")


@pytest.mark.skipif(not STATES_FILE.exists(), reason="the state outlines have not been fetched")
def test_the_state_outlines_are_rings_of_longitude_and_latitude_around_the_snow_states():
    rings = load_state_rings()
    assert len(rings) > 50
    assert all(len(ring) >= 4 and ring[0] == ring[-1] for ring in rings)  # each ring is closed
    points = [point for ring in rings for point in ring]
    assert all(-180 <= lon <= -60 or lon > 170 for lon, _ in points)  # the Aleutians cross 180 degrees
    colorado = [point for ring in rings for point in ring if 36.9 < point[1] < 41.1 and -109.1 < point[0] < -102]
    assert len(colorado) > 3
