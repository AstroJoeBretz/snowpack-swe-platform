"""Where does the model do well, and where does it struggle? Errors by snow type, depth, elevation and season."""

import pandas as pd
from sklearn.metrics import root_mean_squared_error as rmse

from ml.features import SNOW_CLASSES

DIMENSIONS = ("Snow type", "Depth (cm)", "Elevation (m)", "Season")
INF = float("inf")
# A group includes its lower edge and not its upper edge
DEPTH_EDGES = [5, 25, 50, 100, 200, INF]
DEPTH_LABELS = ["5-25", "25-50", "50-100", "100-200", "over 200"]
ELEVATION_EDGES = [-INF, 1500, 2000, 2500, 3000, INF]
ELEVATION_LABELS = ["under 1500", "1500-2000", "2000-2500", "2500-3000", "3000 and over"]
SEASON_ORDER = ["Oct-Dec", "Jan-Mar", "Apr-Jun", "Jul-Sep"]
SEASON_OF_MONTH = {10: "Oct-Dec", 11: "Oct-Dec", 12: "Oct-Dec", 1: "Jan-Mar", 2: "Jan-Mar", 3: "Jan-Mar",
                   4: "Apr-Jun", 5: "Apr-Jun", 6: "Apr-Jun", 7: "Jul-Sep", 8: "Jul-Sep", 9: "Jul-Sep"}


def group_labels(df: pd.DataFrame, dimension: str) -> pd.Series:
    """Label every row with its group along one dimension, as an ordered category.

    Seasons come from the month of the UTC date. Raise ValueError for an unknown dimension, or
    if any row falls outside every group (a depth under 5 cm or an unknown snow type), because
    dropping it silently would make the table look better than the model is.
    """
    if dimension == "Snow type":
        labels = pd.Series(pd.Categorical(df["Snow_Class"], categories=list(SNOW_CLASSES), ordered=True),
                           index=df.index)
    elif dimension == "Depth (cm)":
        labels = pd.cut(df["Snow_Depth"], DEPTH_EDGES, labels=DEPTH_LABELS, right=False)
    elif dimension == "Elevation (m)":
        labels = pd.cut(df["Elevation"], ELEVATION_EDGES, labels=ELEVATION_LABELS, right=False)
    elif dimension == "Season":
        seasons = df["Date"].dt.month.map(SEASON_OF_MONTH)
        labels = pd.Series(pd.Categorical(seasons, categories=SEASON_ORDER, ordered=True), index=df.index)
    else:
        raise ValueError(f"Unknown dimension {dimension!r}; expected one of {DIMENSIONS}.")
    if labels.isna().any():
        raise ValueError(f"{int(labels.isna().sum())} rows fall outside every {dimension} group.")
    return labels


def breakdown(df: pd.DataFrame, dimension: str, model_column: str = "pred_model",
              baseline_column: str = "pred_jonas", baseline_name: str = "Jonas") -> pd.DataFrame:
    """Return one row per group: how many rows, how often the baseline gives an answer, the model's
    density RMSE on all rows and on only the rows the baseline answers, the baseline's density RMSE,
    and the model's SWE RMSE in cm and the share of its SWE predictions within 10% of the truth.

    The baseline may have no answer for some rows (NaN), so it is scored only where it has one, and
    the model is also scored on exactly those rows for a fair comparison. df needs the columns
    Snow_Depth, SWE, Snow_Density, the two prediction columns and whatever the dimension uses.
    Groups with no rows are left out. Predicted SWE is depth times density.
    """
    labels = group_labels(df, dimension)
    rows = []
    for group, part in df.groupby(labels, observed=True):
        answered = part[baseline_column].notna()
        swe_pred = part["Snow_Depth"] * part[model_column]
        same_rows, baseline_rmse = float("nan"), float("nan")
        if answered.any():
            same_rows = rmse(part.loc[answered, "Snow_Density"], part.loc[answered, model_column])
            baseline_rmse = rmse(part.loc[answered, "Snow_Density"], part.loc[answered, baseline_column])
        rows.append({
            dimension: group,
            "Rows": len(part),
            f"{baseline_name} answers": answered.mean(),
            "Model density RMSE": rmse(part["Snow_Density"], part[model_column]),
            f"Model on {baseline_name} rows": same_rows,
            f"{baseline_name} density RMSE": baseline_rmse,
            "Model SWE RMSE (cm)": rmse(part["SWE"], swe_pred),
            "Model SWE within 10%": ((swe_pred - part["SWE"]).abs() <= 0.1 * part["SWE"]).mean(),
        })
    return pd.DataFrame(rows)


def _show(pattern: str):
    """Return a formatter that prints a number with the pattern, and a dash for a missing one."""
    return lambda value: "-" if pd.isna(value) else pattern.format(value)


def format_breakdown(table: pd.DataFrame) -> str:
    """Return the table as text for printing."""
    shown = table.copy()
    for column in table.columns[1:]:
        if column == "Rows":
            show = _show("{:,}")
        elif column.endswith("answers") or column.endswith("within 10%"):
            show = _show("{:.0%}")
        elif column.endswith("(cm)"):
            show = _show("{:.1f}")
        else:
            show = _show("{:.3f}")
        shown[column] = table[column].map(show)  # pandas would print NaN as "NaN" if left to to_string
    return shown.to_string(index=False)
