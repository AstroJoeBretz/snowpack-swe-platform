import math

import pandas as pd
import pytest

from ml.score_formulas import add_predictions, keep_common_rows, score_methods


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
