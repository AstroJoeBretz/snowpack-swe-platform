"""Tests for ml/report.py: errors by group.

group_labels(df, dimension) -> a label per row; breakdown(df, dimension) -> one row per group.
Groups include their lower edge and not their upper edge.
"""

import numpy as np
import pandas as pd
import pytest

from ml.report import DIMENSIONS, breakdown, format_breakdown, group_labels


@pytest.fixture
def rows() -> pd.DataFrame:
    """Two Alpine rows in January and one Maritime row in July, where Jonas has no answer."""
    return pd.DataFrame(
        {
            "Snow_Class": ["Alpine", "Alpine", "Maritime"],
            "Snow_Depth": [100.0, 50.0, 30.0],
            "Elevation": [2600.0, 2600.0, 1000.0],
            "Date": pd.to_datetime(["2021-01-10 08:00", "2021-01-20 08:00", "2021-07-01 08:00"], utc=True),
            "Snow_Density": [0.3, 0.2, 0.4],
            "SWE": [30.0, 10.0, 12.0],
            "pred_model": [0.31, 0.185, 0.4],
            "pred_jonas": [0.25, 0.25, np.nan],
        },
        index=[5, 6, 7],
    )


def labels_of(column: str, values: list, dimension: str) -> list[str]:
    df = pd.DataFrame({column: values, "Date": pd.to_datetime(["2021-01-10"] * len(values), utc=True)})
    return list(group_labels(df, dimension))


# --- group_labels -------------------------------------------------------------

@pytest.mark.parametrize(
    "depth, label",
    [(5.0, "5-25"), (24.99, "5-25"), (25.0, "25-50"), (49.9, "25-50"), (50.0, "50-100"),
     (100.0, "100-200"), (199.9, "100-200"), (200.0, "over 200"), (711.0, "over 200")],
)
def test_depth_groups_include_their_lower_edge(depth, label):
    assert labels_of("Snow_Depth", [depth], "Depth (cm)") == [label]


@pytest.mark.parametrize(
    "elevation, label",
    [(49.0, "under 1500"), (1499.9, "under 1500"), (1500.0, "1500-2000"), (2000.0, "2000-2500"),
     (2500.0, "2500-3000"), (2999.9, "2500-3000"), (3000.0, "3000 and over"), (3543.6, "3000 and over")],
)
def test_elevation_groups_include_their_lower_edge(elevation, label):
    assert labels_of("Elevation", [elevation], "Elevation (m)") == [label]


@pytest.mark.parametrize(
    "date, season",
    [("2020-09-30", "Jul-Sep"), ("2020-10-01", "Oct-Dec"), ("2020-12-31", "Oct-Dec"), ("2021-01-01", "Jan-Mar"),
     ("2021-03-31", "Jan-Mar"), ("2021-04-01", "Apr-Jun"), ("2021-06-30", "Apr-Jun"), ("2021-07-01", "Jul-Sep")],
)
def test_seasons_follow_the_month(date, season):
    df = pd.DataFrame({"Date": pd.to_datetime([date], utc=True)})
    assert list(group_labels(df, "Season")) == [season]


def test_snow_type_groups_are_the_class_names(rows):
    assert list(group_labels(rows, "Snow type")) == ["Alpine", "Alpine", "Maritime"]


def test_labels_keep_the_index(rows):
    assert list(group_labels(rows, "Depth (cm)").index) == [5, 6, 7]


@pytest.mark.parametrize("column, value, dimension", [
    ("Snow_Depth", 4.9, "Depth (cm)"),  # under the 5 cm the data is filtered to
    ("Snow_Class", "Glacier", "Snow type"),
    ("Snow_Class", None, "Snow type"),
    ("Snow_Depth", np.nan, "Depth (cm)"),
    ("Elevation", np.nan, "Elevation (m)"),
])
def test_a_row_outside_every_group_is_an_error(rows, column, value, dimension):
    rows[column] = rows[column].astype(object)
    rows.loc[5, column] = value
    with pytest.raises(ValueError):
        group_labels(rows, dimension)


def test_unknown_dimension_is_an_error(rows):
    with pytest.raises(ValueError):
        group_labels(rows, "Latitude")


# --- breakdown ----------------------------------------------------------------

def test_one_row_per_occupied_group_in_order(rows):
    table = breakdown(rows, "Depth (cm)")
    assert list(table["Depth (cm)"]) == ["25-50", "50-100", "100-200"]
    assert list(table["Rows"]) == [1, 1, 1]


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_every_row_lands_in_exactly_one_group(rows, dimension):
    assert breakdown(rows, dimension)["Rows"].sum() == len(rows)


def test_a_group_with_a_baseline_answer_is_scored_by_hand(rows):
    alpine = breakdown(rows, "Snow type").set_index("Snow type").loc["Alpine"]
    assert alpine["Rows"] == 2
    assert alpine["Jonas answers"] == 1.0
    assert alpine["Model density RMSE"] == pytest.approx(np.sqrt((0.01**2 + 0.015**2) / 2))  # 0.012748
    assert alpine["Model on Jonas rows"] == pytest.approx(alpine["Model density RMSE"])
    assert alpine["Jonas density RMSE"] == pytest.approx(0.05)
    assert alpine["Model SWE RMSE (cm)"] == pytest.approx(np.sqrt((1.0**2 + 0.75**2) / 2))  # 0.88388
    assert alpine["Model SWE within 10%"] == 1.0


def test_a_group_the_baseline_cannot_answer_still_scores_the_model(rows):
    maritime = breakdown(rows, "Snow type").set_index("Snow type").loc["Maritime"]
    assert maritime["Jonas answers"] == 0.0
    assert maritime["Model density RMSE"] == pytest.approx(0)
    assert np.isnan(maritime["Jonas density RMSE"])
    assert np.isnan(maritime["Model on Jonas rows"])


def test_the_model_is_also_scored_on_only_the_rows_the_baseline_answers(rows):
    rows.loc[6, "pred_jonas"] = np.nan  # Jonas now answers only the 100 cm row
    alpine = breakdown(rows, "Snow type").set_index("Snow type").loc["Alpine"]
    assert alpine["Jonas answers"] == 0.5
    assert alpine["Model on Jonas rows"] == pytest.approx(0.01)  # only the first row: 0.31 against 0.30
    assert alpine["Jonas density RMSE"] == pytest.approx(0.05)  # 0.25 against 0.30
    assert alpine["Model density RMSE"] == pytest.approx(np.sqrt((0.01**2 + 0.015**2) / 2))


def test_swe_is_depth_times_density(rows):
    rows["pred_model"] = [0.2, 0.2, 0.2]  # 20, 10 and 6 cm against 30, 10 and 12
    table = breakdown(rows, "Snow type").set_index("Snow type")
    assert table.loc["Alpine", "Model SWE RMSE (cm)"] == pytest.approx(np.sqrt((10.0**2 + 0.0**2) / 2))
    assert table.loc["Alpine", "Model SWE within 10%"] == 0.5  # only the 50 cm row is exact
    assert table.loc["Maritime", "Model SWE RMSE (cm)"] == pytest.approx(6.0)


def test_other_baseline_names_label_the_columns(rows):
    rows["pred_sturm"] = rows["pred_jonas"]
    table = breakdown(rows, "Snow type", baseline_column="pred_sturm", baseline_name="Sturm")
    assert {"Sturm answers", "Model on Sturm rows", "Sturm density RMSE"} <= set(table.columns)


def test_breakdown_does_not_change_its_input(rows):
    before = rows.copy()
    breakdown(rows, "Season")
    pd.testing.assert_frame_equal(rows, before)


def test_no_rows_gives_an_empty_table(rows):
    assert breakdown(rows.iloc[0:0], "Season").empty


# --- format_breakdown ---------------------------------------------------------

def test_the_printed_table_shows_a_dash_for_a_missing_number(rows):
    text = format_breakdown(breakdown(rows, "Snow type"))
    maritime = next(line for line in text.splitlines() if line.strip().startswith("Maritime"))
    assert "-" in maritime and "nan" not in maritime.lower()
    assert "100%" in text and "0.013" in text
