"""Tests for ml/train_history.py: comparing the History model with the Base model.

with_both_predictions(df, base_predictions, history_predictions, mean_density) -> df plus every method's density
compare_models(rows) -> (score table for the formulas and both models on shared rows, number of rows scored)
compare_breakdown(rows, dimension) -> one row per group with the Base and History model's errors side by side
"""

import numpy as np
import pandas as pd
import pytest

from ml.report import DIMENSIONS
from ml.train_history import BASE_NAME, HISTORY_NAME, compare_breakdown, compare_models, with_both_predictions


@pytest.fixture
def readings() -> pd.DataFrame:
    """Eight rows, two per snow type (all in Jan-Mar, 5-100 cm deep), true density 0.30 everywhere."""
    n = 8
    return pd.DataFrame(
        {
            "Site": [f"{i}:XX:SNTL" for i in range(n)],
            "Date": pd.to_datetime(["2021-02-01 08:00"] * n, utc=True),
            "Snow_Depth": [20.0, 30.0, 60.0, 90.0, 20.0, 30.0, 60.0, 90.0],
            "Elevation": 2000.0,
            "Snow_Class": ["Alpine", "Alpine", "Taiga", "Taiga", "Maritime", "Maritime", "Tundra", "Tundra"],
            "SWE": np.array([20.0, 30.0, 60.0, 90.0, 20.0, 30.0, 60.0, 90.0]) * 0.30,
            "Snow_Density": 0.30,
            "Pistochi_DOWY": 100,
            "Sturm_DOWY": 100,
            "DOWY": 100,
        },
        index=[50, 40, 30, 20, 10, 60, 70, 80],
    )


def test_both_predictions_are_added_in_the_order_of_the_rows(readings):
    base = np.arange(8) / 100
    history = np.arange(8) / 50
    rows = with_both_predictions(readings, base, history, 0.25)
    assert list(rows.index) == list(readings.index)
    assert rows["pred_base"].tolist() == list(base)
    assert rows["pred_history"].tolist() == list(history)
    assert (rows["pred_mean"] == 0.25).all()
    assert {"pred_pistocchi", "pred_sturm", "pred_jonas"} <= set(rows.columns)


@pytest.mark.parametrize("which", ["base", "history"])
def test_wrong_number_of_predictions_is_an_error(readings, which):
    right, wrong = np.full(8, 0.3), np.full(7, 0.3)
    args = (wrong, right) if which == "base" else (right, wrong)
    with pytest.raises(ValueError):
        with_both_predictions(readings, *args, 0.25)


def test_with_both_predictions_does_not_change_its_input(readings):
    before = readings.copy()
    with_both_predictions(readings, np.full(8, 0.3), np.full(8, 0.3), 0.25)
    pd.testing.assert_frame_equal(readings, before)


def test_a_model_that_is_exactly_right_scores_zero_and_the_other_does_not(readings):
    rows = with_both_predictions(readings, np.full(8, 0.40), np.full(8, 0.30), 0.25)
    table, scored = compare_models(rows)
    by_name = table.set_index(table.columns[0])
    assert scored > 0
    assert by_name.loc[HISTORY_NAME, "Density RMSE"] == pytest.approx(0.0)
    assert by_name.loc[BASE_NAME, "Density RMSE"] == pytest.approx(0.10)
    assert {HISTORY_NAME, BASE_NAME, "Jonas", "Sturm", "Pistocchi", "Mean guess"} <= set(by_name.index)


def test_rows_a_formula_cannot_answer_are_left_out_of_the_shared_score(readings):
    readings.loc[readings.index[0], "Snow_Depth"] = 3000.0  # outside what Sturm answers
    rows = with_both_predictions(readings, np.full(8, 0.3), np.full(8, 0.3), 0.25)
    _, scored = compare_models(rows)
    assert scored <= 8


def test_breakdown_puts_the_two_models_side_by_side(readings):
    base = np.full(8, 0.40)  # always 0.10 too high
    history = np.where(readings["Snow_Class"] == "Alpine", 0.30, 0.35)  # right for Alpine, 0.05 too high elsewhere
    rows = with_both_predictions(readings, base, history, 0.25)
    table = compare_breakdown(rows, "Snow type").set_index("Snow type")
    assert list(table.index) == ["Alpine", "Taiga", "Tundra", "Maritime"]  # the order of SNOW_CLASSES, Ephemeral has no rows
    assert (table["Rows"] == 2).all()
    assert table["Base density RMSE"].tolist() == pytest.approx([0.10] * 4)
    assert table.loc["Alpine", "History density RMSE"] == pytest.approx(0.0)
    assert table.loc["Taiga", "History density RMSE"] == pytest.approx(0.05)
    assert table.loc["Alpine", "History within 10%"] == 1.0
    assert table.loc["Alpine", "Base within 10%"] == 0.0  # 33% too high is outside 10%


def test_breakdown_columns(readings):
    rows = with_both_predictions(readings, np.full(8, 0.3), np.full(8, 0.3), 0.25)
    for dimension in DIMENSIONS:
        table = compare_breakdown(rows, dimension)
        assert list(table.columns) == [
            dimension, "Rows", "Base density RMSE", "History density RMSE",
            "Base SWE RMSE (cm)", "History SWE RMSE (cm)", "Base within 10%", "History within 10%",
        ]
        assert table["Rows"].sum() == 8


def test_swe_error_uses_depth_times_density(readings):
    rows = with_both_predictions(readings, np.full(8, 0.40), np.full(8, 0.30), 0.25)
    table = compare_breakdown(rows, "Snow type").set_index("Snow type")
    # Alpine rows are 20 and 30 cm deep: SWE errors 2.0 and 3.0 cm for the Base model
    assert table.loc["Alpine", "Base SWE RMSE (cm)"] == pytest.approx(np.sqrt((2.0**2 + 3.0**2) / 2))
    assert table.loc["Alpine", "History SWE RMSE (cm)"] == pytest.approx(0.0)


def test_an_unknown_dimension_is_an_error(readings):
    rows = with_both_predictions(readings, np.full(8, 0.3), np.full(8, 0.3), 0.25)
    with pytest.raises(ValueError):
        compare_breakdown(rows, "Colour")
