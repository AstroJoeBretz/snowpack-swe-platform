"""Tests for ml/prepare.py: getting the dataset ready for the model.

filter_rows(df) -> only rows with depth over 5 cm, SWE over 3 cm and density from 0.05 to 0.6.
split_data_by_site(df, random_seed, demo_sites) -> (train, tune, test), split by station.
prepare_data(df_raw, coordinates, demo_sites) -> (train, tune, test) after filtering and adding coordinates.

add_coordinates(df, coordinates) -> df with latitude and longitude added; stations without
                                    coordinates are dropped. Row order and index are kept.
make_features(df) -> table of exactly the BASE_FEATURES columns, same index as df.
"""

import math

import pandas as pd
import pytest

from ml.features import BASE_FEATURES, HISTORY_FEATURES, SNOW_CLASSES, NotEnoughHistory, base_features, history_features
from ml.prepare import (
    COORDINATES_PATH,
    add_coordinates,
    depth_history,
    filter_rows,
    load_coordinates,
    load_demo_sites,
    make_features,
    make_history_features,
    prepare_data,
    rows_with_history,
    split_data_by_site,
)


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


# --- filter_rows --------------------------------------------------------------

def rows_with(depth=50.0, swe=10.0, density=0.2) -> pd.DataFrame:
    return pd.DataFrame({"Snow_Depth": [depth], "SWE": [swe], "Snow_Density": [density]})


@pytest.mark.parametrize(
    "kwargs, kept",
    [
        ({}, True),
        ({"depth": 5.0}, False),  # must be over 5
        ({"depth": 5.01}, True),
        ({"swe": 3.0}, False),  # must be over 3
        ({"swe": 3.01}, True),
        ({"density": 0.05}, True),  # 0.05 to 0.6 inclusive
        ({"density": 0.04}, False),
        ({"density": 0.6}, True),
        ({"density": 0.61}, False),
    ],
)
def test_filter_rows_boundaries(kwargs, kept):
    assert len(filter_rows(rows_with(**kwargs))) == int(kept)


def test_filter_rows_keeps_the_index_and_other_rows():
    df = pd.concat([rows_with(), rows_with(depth=1.0), rows_with()], ignore_index=True)
    assert list(filter_rows(df).index) == [0, 2]


# --- split_data_by_site -------------------------------------------------------

@pytest.fixture
def small_df() -> pd.DataFrame:
    """40 made-up stations with 3 rows each: 20 Alpine, 12 Taiga, 8 Maritime.

    Every class has enough stations for the stratified split to work.
    The "Row" column numbers the rows 0 to 119, so a test can tell whether a row was lost or repeated.
    """
    station_classes = ["Alpine"] * 20 + ["Taiga"] * 12 + ["Maritime"] * 8
    rows = []
    for number, snow_class in enumerate(station_classes):
        for day in range(3):
            rows.append(
                {
                    "Site": f"{number}:XX:SNTL",
                    "Snow_Class": snow_class,
                    "Date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=day),
                    "Snow_Depth": 50.0 + day,
                    "SWE": 10.0 + day,
                    "Snow_Density": (10.0 + day) / (50.0 + day),
                }
            )
    df = pd.DataFrame(rows)
    df["Row"] = range(len(df))
    return df


def test_no_site_in_two_groups(small_df):
    """Test if any Site is in two groups"""
    df_train, df_tune, df_test = split_data_by_site(small_df)
    assert not df_tune["Site"].isin(df_train["Site"]).any(), "Found overlapping Sites: train & tune"
    assert not df_test["Site"].isin(df_train["Site"]).any(), "Found overlapping Sites: train & test"
    assert not df_tune["Site"].isin(df_test["Site"]).any(), "Found overlapping Sites: tune & test"
    assert len(df_train) + len(df_tune) + len(df_test) == len(small_df), "Split does not conserve row count"
    combined_idx = df_train.index.union(df_tune.index).union(df_test.index)
    assert combined_idx.equals(small_df.index)


@pytest.mark.parametrize("rs", [1, 2, 3])
def test_same_seed_same_split(small_df, rs):
    """Test that the same seed gives the same split"""
    df_train1, df_tune1, df_test1 = split_data_by_site(small_df, random_seed=rs)
    df_train2, df_tune2, df_test2 = split_data_by_site(small_df, random_seed=rs)
    assert set(df_train1["Site"]) == set(df_train2["Site"]), "Same seed does not give same train split"
    assert set(df_tune1["Site"]) == set(df_tune2["Site"]), "Same seed does not give same tune split"
    assert set(df_test1["Site"]) == set(df_test2["Site"]), "Same seed does not give same test split"


def test_demo_sites_are_only_in_test(small_df):
    """Demo stations must never be trained or tuned on"""
    train, tune, _ = split_data_by_site(small_df)
    # Pick stations that would otherwise be trained and tuned on
    demo = set(sorted(set(train["Site"]))[:3]) | set(sorted(set(tune["Site"]))[:1])

    new_train, new_tune, new_test = split_data_by_site(small_df, demo_sites=demo)
    assert not demo & set(new_train["Site"])
    assert not demo & set(new_tune["Site"])
    assert demo <= set(new_test["Site"])
    assert sorted(pd.concat([new_train, new_tune, new_test])["Row"]) == list(range(len(small_df)))


def test_demo_sites_do_not_move_other_stations(small_df):
    """Every other station stays in the group it would have been in"""
    train, tune, test = split_data_by_site(small_df)
    demo = {sorted(set(train["Site"]))[0], "999:XX:SNTL"}  # the second is not in the data

    new_train, new_tune, new_test = split_data_by_site(small_df, demo_sites=demo)
    assert set(new_train["Site"]) == set(train["Site"]) - demo
    assert set(new_tune["Site"]) == set(tune["Site"])
    assert set(new_test["Site"]) == set(test["Site"]) | (demo & set(small_df["Site"]))


def test_load_demo_sites_reads_the_ten_stations():
    sites = load_demo_sites()
    assert len(sites) == 10
    assert all(site.endswith(":SNTL") for site in sites)


# --- prepare_data -------------------------------------------------------------

@pytest.fixture
def all_coordinates(small_df) -> pd.DataFrame:
    sites = sorted(small_df["Site"].unique())
    return pd.DataFrame({"site": sites, "latitude": 45.0, "longitude": -110.0})


def test_prepare_data_keeps_every_good_row_once(small_df, all_coordinates):
    train, tune, test = prepare_data(small_df, all_coordinates, set())
    assert sorted(pd.concat([train, tune, test])["Row"]) == list(small_df["Row"])
    assert {"latitude", "longitude"} <= set(train.columns)


def test_prepare_data_drops_filtered_rows_and_stations_without_coordinates(small_df, all_coordinates):
    small_df.loc[0, "Snow_Depth"] = 1.0  # fails the depth filter
    unlocated = "5:XX:SNTL"
    coordinates = all_coordinates[all_coordinates["site"] != unlocated]

    result = pd.concat(prepare_data(small_df, coordinates, set()))
    assert 0 not in set(result["Row"])
    assert unlocated not in set(result["Site"])
    expected = small_df[(small_df["Row"] != 0) & (small_df["Site"] != unlocated)]
    assert sorted(result["Row"]) == sorted(expected["Row"])


def test_prepare_data_puts_demo_sites_in_test(small_df, all_coordinates):
    demo = {"0:XX:SNTL", "1:XX:SNTL", "2:XX:SNTL"}
    train, tune, test = prepare_data(small_df, all_coordinates, demo)
    assert demo <= set(test["Site"])
    assert not demo & (set(train["Site"]) | set(tune["Site"]))


def test_prepare_data_uses_the_seed(small_df, all_coordinates):
    first = prepare_data(small_df, all_coordinates, set(), random_seed=1)
    again = prepare_data(small_df, all_coordinates, set(), random_seed=1)
    other = prepare_data(small_df, all_coordinates, set(), random_seed=2)
    assert set(first[2]["Site"]) == set(again[2]["Site"])
    assert set(first[2]["Site"]) != set(other[2]["Site"])


# --- depth history ------------------------------------------------------------

@pytest.fixture
def daily() -> pd.DataFrame:
    """Station 1 read every day for ten days (Jan 1-10, depth 100, 101, ... 109 cm) except Jan 4, and
    station 2 on Jan 8 only. Index numbers are 1000 + a row's position, so a lost index shows up."""
    days = [d for d in range(1, 11) if d != 4]
    table = pd.DataFrame({
        "Site": ["1:XX:SNTL"] * len(days) + ["2:XX:SNTL"],
        "Date": pd.to_datetime([f"2021-01-{d:02d} 08:00" for d in days] + ["2021-01-08 08:00"], utc=True),
        "Snow_Depth": [99.0 + d for d in days] + [500.0],
        "Elevation": 2000.0,
        "Snow_Class": "Alpine",
        "latitude": 45.0,
        "longitude": -110.0,
    })
    table.index = 1000 + pd.RangeIndex(len(table))
    return table


def test_earlier_depths_come_from_the_same_station_and_the_right_days(daily):
    result = depth_history(daily, daily)
    jan8 = daily.index[(daily["Site"] == "1:XX:SNTL") & (daily["Date"].dt.day == 8)][0]
    assert result.loc[jan8, "depth_1d_ago"] == 106.0  # Jan 7 at station 1, not station 2's 500
    assert result.loc[jan8, "depth_7d_ago"] == 100.0  # Jan 1


def test_a_missing_day_is_nan_not_the_nearest_reading(daily):
    result = depth_history(daily, daily)

    def row(site, day):
        return daily.index[(daily["Site"] == site) & (daily["Date"].dt.day == day)][0]

    assert pd.isna(result.loc[row("1:XX:SNTL", 5), "depth_1d_ago"])  # Jan 4 was never read
    assert result.loc[row("1:XX:SNTL", 10), "depth_7d_ago"] == 102.0  # Jan 3 was
    assert pd.isna(result.loc[row("2:XX:SNTL", 8), "depth_1d_ago"])  # station 2 has no Jan 7, though station 1 does


def test_early_rows_have_no_history(daily):
    result = depth_history(daily, daily)
    first = daily.index[daily["Date"].dt.day == 1][0]
    assert result.loc[first].isna().all()


def test_history_table_keeps_the_index_and_order_of_the_rows_asked_for(daily):
    subset = daily.iloc[[5, 2, 7]]
    result = depth_history(daily, subset)
    assert list(result.index) == list(subset.index)
    assert list(result.columns) == ["depth_1d_ago", "depth_7d_ago"]


def test_earlier_readings_can_come_from_rows_that_are_not_asked_for(daily):
    only_jan8 = daily[(daily["Date"].dt.day == 8) & (daily["Site"] == "1:XX:SNTL")]
    assert len(only_jan8) == 1
    result = depth_history(daily, only_jan8)
    assert result.iloc[0].tolist() == [106.0, 100.0]


def test_two_readings_on_one_day_are_an_error(daily):
    twice = pd.concat([daily, daily.iloc[[0]].assign(Snow_Depth=1.0).set_axis([5000])])
    with pytest.raises(ValueError, match="more than one reading"):
        depth_history(twice, daily)


def test_a_reading_at_a_different_hour_still_counts_as_that_day(daily):
    daily.loc[daily["Date"].dt.day == 7, "Date"] += pd.Timedelta(hours=1)  # 09:00 UTC, as in the winter-time data
    jan8 = daily.index[(daily["Site"] == "1:XX:SNTL") & (daily["Date"].dt.day == 8)][0]
    assert depth_history(daily, daily).loc[jan8, "depth_1d_ago"] == 106.0


def test_rows_with_history_keeps_only_rows_with_every_earlier_reading(daily):
    kept = rows_with_history(daily, daily)
    days = sorted(kept.loc[kept["Site"] == "1:XX:SNTL", "Date"].dt.day)
    assert days == [8, 9, 10]  # Jan 8 needs Jan 7 and 1; Jan 9: 8 and 2; Jan 10: 9 and 3 (all there)
    assert (kept["Site"] == "1:XX:SNTL").all()
    assert list(kept.index) == [i for i in daily.index if i in kept.index]  # same order, same index numbers


def test_a_missing_reading_a_week_back_removes_the_row(daily):
    # Jan 4 is missing, so Jan 11 would have lacked its week-ago reading
    extra = daily.iloc[[8]].assign(Date=pd.to_datetime(["2021-01-11 08:00"], utc=True)).set_axis([2000])
    both = pd.concat([daily, extra])
    assert 2000 not in rows_with_history(both, both).index


def test_history_features_columns_and_index(daily):
    rows = rows_with_history(daily, daily)
    result = make_history_features(rows, daily)
    assert list(result.columns) == list(HISTORY_FEATURES)
    assert list(result.index) == list(rows.index)
    assert not result.isna().any().any()


def test_history_features_values(daily):
    rows = rows_with_history(daily, daily)
    result = make_history_features(rows, daily)
    jan8 = rows.index[rows["Date"].dt.day == 8][0]
    assert result.loc[jan8, "depth_cm"] == 107.0
    assert result.loc[jan8, "depth_change_1d"] == 1.0
    assert result.loc[jan8, "depth_change_7d"] == 7.0


def test_history_features_match_the_live_function_row_by_row(daily):
    rows = rows_with_history(daily, daily)
    result = make_history_features(rows, daily)
    by_day = {(site, when.date()): depth for site, when, depth in zip(daily["Site"], daily["Date"], daily["Snow_Depth"])}
    for index, row in rows.iterrows():
        day = row["Date"].date()
        earlier = {d: v for (site, d), v in by_day.items() if site == row["Site"]}
        expected = history_features(row["Snow_Depth"], day, row["Elevation"], row["Snow_Class"],
                                    row["latitude"], row["longitude"], earlier)
        assert result.loc[index].to_dict() == expected


def test_history_features_start_with_the_base_features(daily):
    rows = rows_with_history(daily, daily)
    pd.testing.assert_frame_equal(make_history_features(rows, daily)[list(BASE_FEATURES)], make_features(rows))


def test_a_row_without_history_is_an_error_not_a_skip(daily):
    with pytest.raises(NotEnoughHistory):
        make_history_features(daily, daily)  # the first rows have no earlier readings


def test_history_for_no_rows_is_an_empty_table_with_the_right_columns(daily):
    empty = daily.iloc[0:0]
    result = make_history_features(empty, daily)
    assert result.empty and list(result.columns) == list(HISTORY_FEATURES)
