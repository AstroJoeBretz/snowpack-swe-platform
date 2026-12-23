"""Checks against the paper's real data. Skipped when the data file is not on this computer
(it is stored with DVC, so the automatic tests on GitHub do not have it).
"""

from datetime import timedelta

import pandas as pd
import pytest

from ml.features import SNOW_CLASSES, day_of_water_year
from ml.prepare import DATA_PATH, add_coordinates, load_coordinates, load_data, make_features, make_history_features, rows_with_history

pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="the paper's data file is not on this computer")

SAMPLE_SIZE = 20_000


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return load_data()


@pytest.fixture(scope="module")
def sample(data) -> pd.DataFrame:
    """A fixed random sample of rows that have coordinates, as the model will see them."""
    located = add_coordinates(data, load_coordinates())
    return located.sample(SAMPLE_SIZE, random_state=1)


def test_every_snow_class_in_the_data_is_known(data):
    assert set(data["Snow_Class"].unique()) <= set(SNOW_CLASSES)


def test_our_day_count_matches_the_datasets_own(data):
    """DOWY in the data is an independent count from Oct 1, so our function must agree on every row."""
    ours = data["Date"].dt.date.map(day_of_water_year)
    assert (ours == data["DOWY"]).all()


def test_features_for_real_rows_match_the_data(sample):
    features = make_features(sample)
    assert features.index.equals(sample.index)
    assert not features.isna().any().any()
    assert (features["depth_cm"] == sample["Snow_Depth"]).all()
    assert (features["day_of_water_year"] == sample["DOWY"]).all()
    assert (features["elevation_m"] == sample["Elevation"]).all()
    assert (features["latitude"] == sample["latitude"]).all()
    assert (features["longitude"] == sample["longitude"]).all()
    assert [SNOW_CLASSES[i] for i in features["snow_class"]] == list(sample["Snow_Class"])


def test_no_station_has_two_readings_on_one_day(data):
    assert not data.assign(day=data["Date"].dt.normalize()).duplicated(["Site", "day"]).any()


def test_history_features_for_real_rows_match_a_lookup_in_the_data(data, sample):
    rows = rows_with_history(data, sample)
    assert 0.9 * len(sample) < len(rows) < len(sample)  # about 1.4% of days lack a reading, so some rows lose their history
    features = make_history_features(rows, data)
    assert features.index.equals(rows.index)
    assert not features.isna().any().any()
    by_day = data.assign(day=data["Date"].dt.date).set_index(["Site", "day"])["Snow_Depth"]
    for index in rows.index[:200]:
        site, day = rows.at[index, "Site"], rows.at[index, "Date"].date()
        today = by_day[(site, day)]
        assert features.at[index, "depth_cm"] == today
        assert features.at[index, "depth_change_1d"] == pytest.approx(today - by_day[(site, day - timedelta(days=1))])
        assert features.at[index, "depth_change_7d"] == pytest.approx(today - by_day[(site, day - timedelta(days=7))])
