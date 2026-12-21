import math

import pandas as pd
import pytest

from ml.score_formulas import add_predictions, keep_common_rows, load_demo_sites, score_methods, split_data_by_site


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


@pytest.fixture
def hand_rows() -> pd.DataFrame:
    """Three test rows whose predictions are worked out by hand from Appendix C of the paper."""
    return pd.DataFrame(
        {
            "Site": ["1:XX:SNTL", "2:XX:SNTL", "3:XX:SNTL"],
            "Snow_Class": ["Alpine", "Ephemeral", "Maritime"],
            "Date": pd.to_datetime(["2021-01-01 08:00", "2021-02-01 08:00", "2021-07-01 08:00"], utc=True),
            "Snow_Depth": [100.0, 40.0, 30.0],
            "Elevation": [1000.0, 1500.0, 1000.0],
            "Sturm_DOWY": [1.0, 32.0, math.nan],
            "Pistochi_DOWY": [62, 93, 243],
            "SWE": [30.0, 12.0, 12.0],
            "Snow_Density": [0.3, 0.3, 0.4],
        }
    )


def test_add_predictions_alpine_january(hand_rows):
    row = add_predictions(hand_rows, mean_density=0.3).iloc[0]
    assert row["pred_mean"] == pytest.approx(0.3)
    assert row["pred_pistocchi"] == pytest.approx(0.323)  # (200 + 62 + 61) / 1000
    assert row["pred_sturm"] == pytest.approx(0.267227, abs=1e-6)  # Alpine, 100 cm, day 1
    assert row["pred_jonas"] == pytest.approx(0.266)  # (31 * 1.0 + 235) / 1000


def test_add_predictions_ephemeral_has_no_sturm(hand_rows):
    row = add_predictions(hand_rows, mean_density=0.3).iloc[1]
    assert math.isnan(row["pred_sturm"])
    assert row["pred_jonas"] == pytest.approx(0.2388)  # February, middle band: (52 * 0.4 + 218) / 1000


def test_add_predictions_july_low_elevation_has_no_jonas(hand_rows):
    row = add_predictions(hand_rows, mean_density=0.3).iloc[2]
    assert math.isnan(row["pred_jonas"])
    assert math.isnan(row["pred_sturm"])


def test_add_predictions_leaves_input_unchanged(hand_rows):
    before = hand_rows.copy()
    add_predictions(hand_rows, mean_density=0.3)
    pd.testing.assert_frame_equal(hand_rows, before)


def test_keep_common_rows(hand_rows):
    common = keep_common_rows(add_predictions(hand_rows, mean_density=0.3))
    assert list(common["Site"]) == ["1:XX:SNTL"]


def test_score_methods_perfect_predictions():
    df = pd.DataFrame({"Snow_Depth": [100.0, 50.0], "SWE": [30.0, 10.0], "Snow_Density": [0.3, 0.2]})
    for column in ["pred_mean", "pred_pistocchi", "pred_sturm", "pred_jonas"]:
        df[column] = df["Snow_Density"]
    scores = score_methods(df)
    assert (scores["Density RMSE"] == 0).all()
    assert (scores["SWE RMSE (cm)"] == 0).all()
    assert (scores["SWE within 10%"] == 1).all()


def test_score_methods_hand_worked_example():
    # Density errors of +0.02 and -0.04 give RMSE sqrt((0.0004 + 0.0016) / 2) = 0.031623.
    # SWE errors are 100 * 0.02 = 2 cm (7% of 30: inside) and 100 * -0.04 = -4 cm (20% of 20: outside).
    df = pd.DataFrame({"Snow_Depth": [100.0, 100.0], "SWE": [30.0, 20.0], "Snow_Density": [0.3, 0.2]})
    for column in ["pred_mean", "pred_pistocchi", "pred_sturm", "pred_jonas"]:
        df[column] = [0.32, 0.16]
    scores = score_methods(df).set_index("Method")
    assert scores.loc["Jonas", "Density RMSE"] == pytest.approx(0.031623, abs=1e-6)
    assert scores.loc["Jonas", "SWE RMSE (cm)"] == pytest.approx(3.162278, abs=1e-6)
    assert scores.loc["Jonas", "SWE within 10%"] == pytest.approx(0.5)
