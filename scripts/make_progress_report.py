"""Build reports/model_progress.html: plots of how the models are doing so far.

Every score here is on the tune stations, never the test group, which is kept for the final score.
The paper's numbers are its published test-set scores, shown for context: they are on different
stations, so a small gap between a paper bar and ours is not a verdict. Run it with:

    uv run python scripts/make_progress_report.py

It trains the models again (about six minutes) and writes one self-contained HTML file.
"""

import base64
import html
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import root_mean_squared_error as rmse

from ml.features import BASE_FEATURES, HISTORY_FEATURES
from ml.interval import calibrate, make_range, train_range_models
from ml.params import load_params
from ml.prepare import load_coordinates, load_data, load_demo_sites, prepare_data
from ml.report import DIMENSIONS, group_labels
from ml.score_formulas import METHODS, keep_common_rows, score_methods
from ml.train import train_base_model, train_history_model
from ml.train_history import load_history_tables, with_both_predictions
from ml.train_interval import range_table, station_coverage

OUTPUT = ROOT / "reports" / "model_progress.html"
STATES_PATH = ROOT / "data" / "reference" / "us_states.json"  # made by scripts/fetch_state_outlines.py

# The paper's published test-set scores: (density RMSE g/cm3, SWE RMSE cm, share of SWE within 10%).
PAPER = {
    "Mean guess": (0.089, 10.0, None),
    "Pistocchi": (0.096, 9.6, None),
    "Sturm": (0.080, 9.6, None),
    "Jonas": (0.066, 6.2, None),
    "Base model": (0.050, 4.8, 0.51),
    "History model": (0.047, 4.3, None),  # the paper's model that also uses temperature and precipitation
}

# One colour per thing, the same in every figure (the validated default palette's first slots).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, FORMULA, PAPER_FILL = "#191919", "#666666", "#e6e6e6", "#8c8c8c", "#e3e3e3"
BLUE_RAMP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ORANGE_RAMP = LinearSegmentedColormap.from_list("orange", ["#fde6d8", "#f9b996", "#f47230", "#c2521a", "#7d3410"])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
})


# --- small helpers ------------------------------------------------------------

def encode(fig) -> str:
    """Return the figure as a base64 PNG for embedding in the page, and close it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def water_year(dates: pd.Series) -> pd.Series:
    """The water year (October to September) each UTC date belongs to, named for the year it ends in."""
    return dates.dt.year + (dates.dt.month >= 10).astype(int)


def pick_winters(rows: pd.DataFrame, classes: list[str], minimum_days: int = 120) -> list[tuple[str, int]]:
    """Return one (station, water year) per snow type: the one with the most readings, at least minimum_days.

    Ties go to the station with the lower name, so the figure is the same every run.
    """
    rows = rows.assign(year=water_year(rows["Date"]))
    chosen = []
    for snow_class in classes:
        counts = rows[rows["Snow_Class"] == snow_class].groupby(["Site", "year"]).size().rename("n").reset_index()
        counts = counts[counts["n"] >= minimum_days].sort_values(["n", "Site"], ascending=[False, True])
        if not counts.empty:
            chosen.append((counts.iloc[0]["Site"], int(counts.iloc[0]["year"])))
    return chosen


def binned_quantiles(days: pd.Series, values: pd.Series, width: int = 7, min_count: int = 300) -> pd.DataFrame:
    """Return the median and the 10th and 90th percentile of values for each block of `width` days (by day of water year).

    Blocks with fewer than min_count rows are left out: a curve through a handful of readings is noise.
    If that leaves gaps, only the longest unbroken run of blocks is kept, so a line is never drawn across a gap.
    days and values share an index.
    """
    blocks = (days - 1) // width
    grouped = values.groupby(blocks)
    table = pd.DataFrame({
        "day": days.groupby(blocks).mean(), "count": grouped.size(),
        "low": grouped.quantile(0.10), "median": grouped.median(), "high": grouped.quantile(0.90),
    })
    table = table[table["count"] >= min_count].drop(columns="count").reset_index(drop=True)
    if table.empty:
        return table
    run = (table["day"].diff() > 1.5 * width).cumsum()
    return table[run == run.value_counts().idxmax()].reset_index(drop=True)


def load_state_rings(path: Path = STATES_PATH) -> list[list[list[float]]]:
    """Return the state outlines as rings of [longitude, latitude] points. Raise FileNotFoundError, saying how to make the file, if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; make it with: uv run python -m scripts.fetch_state_outlines")
    return json.loads(path.read_text(encoding="utf-8"))


def tidy(ax, grid: str = "both"):
    """Style an axis: hairline spines, and grid lines along the chosen axis only ("x", "y" or "both")."""
    ax.grid(axis="x", visible=grid in ("both", "x"))
    ax.grid(axis="y", visible=grid in ("both", "y"))
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    return ax


# --- figures ------------------------------------------------------------------

def fig_scores(table: pd.DataFrame) -> str:
    """Our scores against the paper's, on three measures. table is score_methods' output with our rows."""
    ours = table.set_index("Method")
    rows = [  # (label, our row, paper row, our colour)
        ("Mean guess", "Mean guess", "Mean guess", FORMULA),
        ("Pistocchi formula", "Pistocchi", "Pistocchi", FORMULA),
        ("Sturm formula", "Sturm", "Sturm", FORMULA),
        ("Jonas formula", "Jonas", "Jonas", FORMULA),
        ("Base model, default settings", "Base (default settings)", None, BLUE),
        ("Base model, tuned", "Base model", "Base model", BLUE),
        ("History model\n(paper: with temperature + precipitation)", "History model", "History model", ORANGE),
    ]
    measures = [("Density RMSE (g/cm³)", "Density RMSE", 0, "{:.3f}"),
                ("SWE RMSE (cm)", "SWE RMSE (cm)", 1, "{:.1f}"),
                ("SWE within 10% of truth", "SWE within 10%", 2, "{:.0%}")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    positions = np.arange(len(rows))[::-1]
    for ax, (title, column, paper_index, pattern) in zip(axes, measures):
        for position, (label, our_row, paper_row, colour) in zip(positions, rows):
            value = ours.loc[our_row, column]
            paired = paper_row is not None and PAPER[paper_row][paper_index] is not None
            offset = 0.19 if paired else 0.0
            ax.barh(position + offset, value, height=0.34 if paired else 0.5, color=colour)
            ax.text(value, position + offset, " " + pattern.format(value), va="center", fontsize=9, color=INK)
            if paired:
                paper_value = PAPER[paper_row][paper_index]
                ax.barh(position - offset, paper_value, height=0.34, color=PAPER_FILL, hatch="////", edgecolor="#a6a6a6", linewidth=0)
                ax.text(paper_value, position - offset, " " + pattern.format(paper_value), va="center", fontsize=9, color=MUTED)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        tidy(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(positions, [row[0] for row in rows])
    fig.legend(handles=[Patch(color=FORMULA, label="Ours: formula"), Patch(color=BLUE, label="Ours: Base"),
                        Patch(color=ORANGE, label="Ours: History"),
                        Patch(facecolor=PAPER_FILL, hatch="////", edgecolor="#a6a6a6", label="Paper (published test score)")],
               loc="lower center", ncol=4, fontsize=9.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return encode(fig)


def fig_density_scatter(rows: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, (column, name, ramp) in zip(axes, [("pred_base", "Base model", BLUE_RAMP), ("pred_history", "History model", ORANGE_RAMP)]):
        mesh = ax.hexbin(rows["Snow_Density"], rows[column], gridsize=70, extent=(0.05, 0.6, 0.05, 0.6), bins="log", mincnt=1, cmap=ramp, linewidths=0)
        ax.plot([0.05, 0.6], [0.05, 0.6], color=INK, linewidth=1)
        ax.set_title(f"{name}  ·  RMSE {rmse(rows['Snow_Density'], rows[column]):.3f}")
        ax.set_xlabel("True density (g/cm³)")
        ax.set_aspect("equal")
        ax.set_xlim(0.05, 0.6), ax.set_ylim(0.05, 0.6)
        fig.colorbar(mesh, ax=ax, shrink=0.75, label="rows (log scale)")
        tidy(ax)
    axes[0].set_ylabel("Predicted density (g/cm³)")
    fig.tight_layout()
    return encode(fig)


def fig_swe_scatter(rows: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    truth = rows["SWE"]
    for ax, (column, name, ramp) in zip(axes, [("pred_base", "Base model", BLUE_RAMP), ("pred_history", "History model", ORANGE_RAMP)]):
        predicted = rows["Snow_Depth"] * rows[column]
        within = ((predicted - truth).abs() <= 0.1 * truth).mean()
        mesh = ax.hexbin(truth, predicted, gridsize=70, xscale="log", yscale="log", extent=(np.log10(3), np.log10(500), np.log10(3), np.log10(500)),
                         bins="log", mincnt=1, cmap=ramp, linewidths=0)
        line = np.array([3, 500])
        ax.plot(line, line, color=INK, linewidth=1)
        ax.plot(line, line * 1.1, color=MUTED, linewidth=0.8)
        ax.plot(line, line * 0.9, color=MUTED, linewidth=0.8)
        ax.set_title(f"{name}  ·  {within:.0%} within 10%  ·  RMSE {rmse(truth, predicted):.1f} cm")
        ax.set_xlabel("True SWE (cm)")
        ax.set_xlim(3, 500), ax.set_ylim(3, 500)
        ax.set_aspect("equal")
        fig.colorbar(mesh, ax=ax, shrink=0.75, label="rows (log scale)")
        tidy(ax)
    axes[0].set_ylabel("Predicted SWE = depth × predicted density (cm)")
    fig.tight_layout()
    return encode(fig)


def fig_by_snow_type(rows: pd.DataFrame) -> str:
    classes = ["Alpine", "Taiga", "Tundra", "Maritime", "Ephemeral", "Prairie"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6), sharex=True, sharey=True)
    for ax, snow_class in zip(axes.ravel(), classes):
        part = rows[rows["Snow_Class"] == snow_class]
        ax.hexbin(part["Snow_Density"], part["pred_history"], gridsize=45, extent=(0.05, 0.6, 0.05, 0.6), bins="log", mincnt=1, cmap=ORANGE_RAMP, linewidths=0)
        ax.plot([0.05, 0.6], [0.05, 0.6], color=INK, linewidth=1)
        ax.set_title(f"{snow_class}  ·  RMSE {rmse(part['Snow_Density'], part['pred_history']):.3f}  ·  {len(part):,} rows", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(0.05, 0.6), ax.set_ylim(0.05, 0.6)
        tidy(ax)
    for ax in axes[1]:
        ax.set_xlabel("True density (g/cm³)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted density (g/cm³)")
    fig.tight_layout()
    return encode(fig)


def fig_group_errors(rows: pd.DataFrame) -> str:
    answered = rows[rows["pred_jonas"].notna()]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharey=True)
    for ax, dimension in zip(axes.ravel(), DIMENSIONS):
        labels = group_labels(answered, dimension)
        groups = [group for group in labels.cat.categories if (labels == group).any()]
        x = np.arange(len(groups))
        for offset, (column, name, colour) in zip((-0.27, 0, 0.27), [("pred_jonas", "Jonas formula", AQUA), ("pred_base", "Base model", BLUE), ("pred_history", "History model", ORANGE)]):
            values = [rmse(answered.loc[labels == group, "Snow_Density"], answered.loc[labels == group, column]) for group in groups]
            ax.bar(x + offset, values, width=0.25, color=colour, label=name)
        ax.set_xticks(x, [f"{group}\n({(labels == group).sum() / 1000:.0f}k)" if (labels == group).sum() >= 1000 else f"{group}\n({(labels == group).sum()})" for group in groups], fontsize=8.5)
        ax.set_title(dimension)
        tidy(ax, "y")
    for ax in axes[:, 0]:
        ax.set_ylabel("Density RMSE (g/cm³)")
    axes[0, 0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return encode(fig)


def fig_history_cases(rows: pd.DataFrame, change: pd.Series) -> str:
    edges = [-np.inf, -10, -3, 3, 10, np.inf]
    names = ["Lost more\nthan 10 cm", "Lost\n3-10 cm", "About\nsteady (±3)", "Gained\n3-10 cm", "Gained more\nthan 10 cm"]
    labels = pd.cut(change, edges, labels=names, right=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(len(names))
    base_error, history_error, counts = [], [], []
    for name in names:
        part = rows[(labels == name).to_numpy()]
        base_error.append(rmse(part["Snow_Density"], part["pred_base"]))
        history_error.append(rmse(part["Snow_Density"], part["pred_history"]))
        counts.append(len(part))
    axes[0].bar(x - 0.2, base_error, width=0.38, color=BLUE, label="Base model")
    axes[0].bar(x + 0.2, history_error, width=0.38, color=ORANGE, label="History model")
    axes[0].set_xticks(x, [f"{name}\n({count / 1000:.0f}k rows)" for name, count in zip(names, counts)], fontsize=8.5)
    axes[0].set_ylabel("Density RMSE (g/cm³)")
    axes[0].set_title("Error by how the depth changed over the last 7 days")
    axes[0].legend(fontsize=9)
    tidy(axes[0], "y")
    gain = (np.array(base_error) - np.array(history_error)) / np.array(base_error)
    axes[1].bar(x, gain * 100, width=0.5, color=ORANGE)
    axes[1].set_xticks(x, names, fontsize=8.5)
    axes[1].set_ylabel("Error removed by history (%)")
    axes[1].set_title("How much the History model helps")
    for position, value in zip(x, gain):
        axes[1].text(position, value * 100, f"{value:.0%}", ha="center", va="bottom", fontsize=9)
    tidy(axes[1], "y")
    fig.tight_layout()
    return encode(fig)


def fig_season_traces(rows: pd.DataFrame, winters: list[tuple[str, int]]) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    rows = rows.assign(year=water_year(rows["Date"]))
    for ax, (site, year) in zip(axes.ravel(), winters):
        part = rows[(rows["Site"] == site) & (rows["year"] == year)].sort_values("Date")
        days = part["Date"].dt.tz_localize(None)
        depth = part["Snow_Depth"]
        ax.fill_between(days, depth * part["low"], depth * part["high"], color=ORANGE, alpha=0.22, linewidth=0, label="90% range")
        ax.plot(days, depth * part["pred_jonas"], color=AQUA, linewidth=1.2, label="Jonas formula")
        ax.plot(days, depth * part["pred_history"], color=ORANGE, linewidth=1.8, label="History model")
        ax.plot(days, part["SWE"], color=INK, linewidth=1.8, label="True SWE")
        inside = ((part["Snow_Density"] >= part["low"]) & (part["Snow_Density"] <= part["high"])).mean()
        ax.set_title(f"{part['Station_Name'].iloc[0]} ({part['Snow_Class'].iloc[0]}), winter {year - 1}-{str(year)[2:]}\n"
                     f"true density inside the range on {inside:.0%} of days", fontsize=9.5)
        ax.set_ylabel("SWE (cm)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        tidy(ax)
    axes[0, 0].legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    return encode(fig)


def fig_coverage_by_group(rows: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True)
    for ax, dimension in zip(axes.ravel(), DIMENSIONS):
        table = range_table(rows, rows["low"], rows["high"], dimension)
        y = np.arange(len(table))[::-1]
        ax.axvspan(0.87, 0.93, color=ORANGE, alpha=0.12, linewidth=0)
        ax.axvline(0.90, color=MUTED, linewidth=0.9)
        ax.hlines(y, 0.80, table["In range"], color=GRID, linewidth=1)
        ax.plot(table["In range"], y, "o", color=ORANGE, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        for position, value in zip(y, table["In range"]):
            ax.text(value, position + 0.28, f"{value:.1%}", ha="center", fontsize=8.5, color=INK)
        ax.set_yticks(y, [f"{group}  ({count:,})" for group, count in zip(table[dimension], table["Rows"])], fontsize=9)
        ax.set_xlim(0.80, 1.0)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(dimension)
        tidy(ax, "x")
    for ax in axes[1]:
        ax.set_xlabel("Share of true densities inside the 90% range")
    fig.tight_layout()
    return encode(fig)


def fig_range_overview(rows: pd.DataFrame, per_station: pd.Series) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].hist(per_station * 100, bins=np.arange(40, 101, 2.5), color=ORANGE, edgecolor="white", linewidth=0.8)
    axes[0].axvline(90, color=MUTED, linewidth=0.9)
    axes[0].set_xlabel("Share of a station's readings inside its range (%)")
    axes[0].set_ylabel("Stations")
    axes[0].set_title(f"Across the {len(per_station)} tune stations (median {per_station.median():.0%})")
    tidy(axes[0], "y")
    table = range_table(rows, rows["low"], rows["high"], "Depth (cm)")
    axes[1].bar(table["Depth (cm)"].astype(str), table["Median SWE range (cm)"], color=ORANGE, width=0.55)
    for position, value in enumerate(table["Median SWE range (cm)"]):
        axes[1].text(position, value, f"{value:.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xlabel("Snow depth (cm)")
    axes[1].set_ylabel("Typical width of the SWE range (cm)")
    axes[1].set_title("The range widens as the snowpack deepens")
    tidy(axes[1], "y")
    fig.tight_layout()
    return encode(fig)


def fig_map(coordinates: pd.DataFrame, train_sites: set, tune_sites: set, demo_sites: set, state_rings: list) -> str:
    kind = pd.Series("test", index=coordinates["site"])
    kind[kind.index.isin(train_sites)] = "train"
    kind[kind.index.isin(tune_sites)] = "tune"
    fig, ax = plt.subplots(figsize=(11, 7.4))
    ax.add_collection(PolyCollection(state_rings, facecolors="#f4f4f4", edgecolors="#c9c9c9", linewidths=0.8, zorder=0))
    located = coordinates.set_index("site")
    for name, colour, size, label in [("train", "#b0b0b0", 14, "Train"), ("tune", BLUE, 30, "Tune"), ("test", ORANGE, 30, "Test (kept for the final score)")]:
        part = located[kind == name]
        ax.scatter(part["longitude"], part["latitude"], s=size, color=colour, label=f"{label}: {len(part)}", edgecolor="white", linewidth=0.5, zorder=2)
    demo = located[located.index.isin(demo_sites)]
    ax.scatter(demo["longitude"], demo["latitude"], s=75, color=AQUA, edgecolor=INK, linewidth=1.2, label=f"Demo sensors (in test): {len(demo)}", zorder=3)
    ax.set_xlim(-126, -102), ax.set_ylim(31, 52)
    ax.set_aspect(1 / np.cos(np.radians(41.5)))  # a degree of longitude is shorter than a degree of latitude here
    ax.set_xlabel("Longitude"), ax.set_ylabel("Latitude")
    ax.set_title("Stations by group (Alaska stations are off the map)")
    ax.legend(loc="lower left", fontsize=9, frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95)
    ax.grid(False)
    fig.tight_layout()
    return encode(fig)


def fig_density_through_year(train_rows: pd.DataFrame) -> str:
    classes = ["Alpine", "Taiga", "Tundra", "Maritime", "Ephemeral", "Prairie"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
    for ax, snow_class in zip(axes.ravel(), classes):
        part = train_rows[train_rows["Snow_Class"] == snow_class]
        days = part["DOWY"]
        curve = binned_quantiles(days.reset_index(drop=True), part["Snow_Density"].reset_index(drop=True))
        ax.fill_between(curve["day"], curve["low"], curve["high"], color=BLUE, alpha=0.2, linewidth=0)
        ax.plot(curve["day"], curve["median"], color=BLUE, linewidth=2)
        ax.set_title(f"{snow_class}  ·  {part['Site'].nunique()} stations", fontsize=10)
        ax.set_xticks([1, 93, 182, 274], ["Oct", "Jan", "Apr", "Jul"])
        tidy(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Snow density (g/cm³)")
    fig.tight_layout()
    return encode(fig)


def fig_importance(model) -> str:
    gain = pd.Series(model.booster_.feature_importance("gain"), index=HISTORY_FEATURES)
    gain = (gain / gain.sum()).sort_values()
    labels = {"day_of_water_year": "Day of water year", "snow_class": "Snow type", "depth_cm": "Depth", "depth_change_7d": "Depth change, 7 days",
              "longitude": "Longitude", "latitude": "Latitude", "elevation_m": "Elevation", "depth_change_1d": "Depth change, 1 day"}
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh([labels[name] for name in gain.index], gain * 100, color=ORANGE, height=0.55)
    for position, value in enumerate(gain):
        ax.text(value * 100, position, f" {value:.1%}", va="center", fontsize=9)
    ax.set_xlabel("Share of the model's total gain (%)")
    ax.set_xlim(0, gain.max() * 100 * 1.15)
    tidy(ax, "x")
    fig.tight_layout()
    return encode(fig)


# --- the page -----------------------------------------------------------------

STYLE = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#191919;margin:0;background:#fff;line-height:1.5}
main{max-width:1100px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:26px;margin:0 0 6px}h2{font-size:19px;margin:44px 0 4px;padding-top:12px;border-top:1px solid #e6e6e6}
p{margin:6px 0 12px;color:#333}.lede{color:#666;margin-bottom:18px}
.note{background:#f6f6f6;border-left:3px solid #8c8c8c;padding:10px 14px;margin:16px 0;color:#333;font-size:14px}
.headline{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0}
.tile{flex:1 1 150px;border:1px solid #e6e6e6;border-radius:8px;padding:12px 14px}
.tile b{display:block;font-size:26px;line-height:1.1}.tile span{font-size:12.5px;color:#666}
figure{margin:10px 0 0}figure img{width:100%;height:auto;display:block}
figcaption{font-size:13.5px;color:#666;margin-top:6px}
"""


def section(title: str, text: str, image: str, alt: str, caption: str = "") -> str:
    figcaption = f"<figcaption>{caption}</figcaption>" if caption else ""
    return (f"<h2>{html.escape(title)}</h2><p>{text}</p>"
            f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{image}">{figcaption}</figure>')


def tile(value: str, label: str) -> str:
    return f'<div class="tile"><b>{value}</b><span>{label}</span></div>'


def main() -> int:
    raw = load_data()
    coordinates = load_coordinates()
    demo_sites = load_demo_sites()
    df_train, df_tune, _ = prepare_data(raw, coordinates, demo_sites)  # the test group is not used: only its station names appear, on the map
    train_rows, tune_rows, X_train, X_tune = load_history_tables(raw, df_train, df_tune)
    y_train, y_tune = train_rows["Snow_Density"], tune_rows["Snow_Density"]
    params = load_params()
    base = list(BASE_FEATURES)

    print("Training the models...")
    base_default = train_base_model(X_train[base], y_train, X_tune[base], y_tune, params={})
    base_tuned = train_base_model(X_train[base], y_train, X_tune[base], y_tune, params=params)
    history = train_history_model(X_train, y_train, X_tune, y_tune, params=params)
    lower_model, upper_model = train_range_models(HISTORY_FEATURES, X_train, y_train, X_tune, y_tune, params=params)
    history_pred = history.predict(X_tune)
    margin = calibrate(lower_model, upper_model, X_tune, y_tune)
    final = make_range(history_pred, lower_model.predict(X_tune), upper_model.predict(X_tune), margin)

    rows = with_both_predictions(tune_rows, base_tuned.predict(X_tune[base]), history_pred, y_train.mean())
    rows = rows.assign(pred_base_default=base_default.predict(X_tune[base]), low=final["low"].to_numpy(), high=final["high"].to_numpy())
    common = keep_common_rows(rows)
    scored = score_methods(common, {**METHODS, "Base (default settings)": "pred_base_default", "Base model": "pred_base", "History model": "pred_history"})
    by_name = scored.set_index("Method")
    per_station = station_coverage(rows, rows["low"], rows["high"])
    inside = float(((rows["Snow_Density"] >= rows["low"]) & (rows["Snow_Density"] <= rows["high"])).mean())
    change = X_tune["depth_change_7d"]

    print("Drawing the figures...")
    sites = set(raw["Site"])
    located = coordinates[coordinates["site"].isin(sites)]
    winters = pick_winters(rows, ["Alpine", "Maritime", "Taiga", "Prairie"])
    parts = [
        section("Where the models stand against the formulas and the paper",
                "Lower is better for the first two panels, higher for the third. Bars with stripes are the paper's published test scores; solid bars are ours on the tune stations.",
                fig_scores(scored), "Bar charts of density error, SWE error and share within 10% for each method",
                f"Scored on {len(common):,} tune rows from {tune_rows['Site'].nunique()} stations where all three formulas can answer. The paper's scores are for different stations, so read the gaps as context, not a verdict. The paper's within-10% share is published only for its main model."),
        section("Predicted against true density",
                "Each hexagon holds many readings; darker means more. A perfect model would sit on the diagonal.",
                fig_density_scatter(rows), "Hexbin plots of predicted against true density for the Base and History models",
                f"{len(rows):,} tune rows that have a week of history. The History model hugs the diagonal a little more tightly."),
        section("Predicted against true SWE",
                "SWE is depth times density, which is what a customer cares about. The thin lines mark 10% above and below the truth: a hexagon between them counts as within 10%.",
                fig_swe_scatter(rows), "Log-log hexbin plots of predicted against true SWE with plus and minus 10 percent lines",
                "Both axes are logarithmic, so errors on thin snow and deep snow can be compared by eye."),
        section("The History model, by snow type",
                "Snow types behave differently, and so does the model. Ephemeral and Maritime snow are hardest.",
                fig_by_snow_type(rows), "Six hexbin plots of predicted against true density, one for each snow type"),
        section("Where the error is, by group",
                "The Jonas formula is the best formula; it only answers some rows, so all three are scored on the rows it answers. Both models beat it in every group.",
                fig_group_errors(rows), "Grouped bars of density error by snow type, depth, elevation and season for Jonas, Base and History",
                "Group sizes are shown under each label. Jul-Sep has very few rows, so its bars are noisy."),
        section("Which cases the history helps with",
                "The History model sees how much the depth changed over the last 7 days. Here the rows are split by that change.",
                fig_history_cases(rows, change), "Bars of Base and History error by size of 7-day depth change, and the share of error removed",
                "History helps most after a big snowfall: the error falls by far the most when the depth rose more than 10 cm in a week. In every other case it trims the error by only a few percent."),
        section("What the History model relies on",
                "The share of the model's total gain from each input. The 7-day depth change is the most useful of the new inputs; the 1-day change adds little.",
                fig_importance(history), "Horizontal bars of how much each input contributes to the History model"),
        section("A winter at four stations, with the 90% range",
                "True SWE (black) against the History model's prediction (orange) and the Jonas formula (green). The shaded band is the 90% range: the truth should sit inside it about nine days in ten.",
                fig_season_traces(rows, winters), "Four winter time series of true and predicted SWE with a shaded 90 percent range",
                "These four station-winters are the ones with the most daily readings for their snow type, not hand-picked for looking good."),
        section("Does the range hold the truth 90% of the time?",
                "Each dot is the share of true densities inside the range. The band marks the 87-93% target. After the margin was chosen on the tune stations, the overall share is by construction at least 90%; the honest check is the final test score.",
                fig_coverage_by_group(rows), "Dot plots of coverage by snow type, depth, elevation and season against a 90 percent target"),
        section("Range coverage by station, and range width",
                "Coverage is not even across stations, and the range is wider for deeper snow, as it should be.",
                fig_range_overview(rows, per_station), "A histogram of coverage per station and bars of range width by depth"),
        section("The data: stations in each group",
                "Stations, not rows, are split into groups, so the model is always scored on places it has never seen. The ten demo sensors are held in the test group.",
                fig_map(located, set(df_train["Site"]), set(df_tune["Site"]), demo_sites, load_state_rings()), "Map of station locations over US state outlines, coloured by train, tune and test group"),
        section("The data: how density changes through the year",
                "Snow gets denser as the season goes on, and by different amounts in different snow types. This is why the day of the water year matters most to the model.",
                fig_density_through_year(df_train), "Six panels of median snow density through the water year, one for each snow type",
                "Median with the 10th-90th percentile band, from the training stations."),
    ]
    tiles = "".join([
        tile(f"{by_name.loc['Base model', 'Density RMSE']:.3f}", "Base model density RMSE (paper: 0.050)"),
        tile(f"{by_name.loc['History model', 'Density RMSE']:.3f}", "History model density RMSE (paper with weather: 0.047)"),
        tile(f"{by_name.loc['History model', 'SWE within 10%']:.0%}", "History SWE within 10% (Base "
             f"{by_name.loc['Base model', 'SWE within 10%']:.0%}; paper's Base 51%)"),
        tile(f"{inside:.0%}", f"of true densities inside the 90% range ({per_station.median():.0%} median per station)"),
    ])
    page = (f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>Snowpack model progress</title><style>{STYLE}</style></head><body><main>"
            f"<h1>Model progress so far</h1><p class=lede>Predicting snow density, and from it snow water equivalent (SWE), from depth, date and location.</p>"
            f"<div class=note><b>Read this first.</b> Every score is on the <b>tune stations</b> ({tune_rows['Site'].nunique()} stations), which the models do not train on. "
            f"The test group has not been scored; it is kept for one final score. Models: Base (six inputs) and History (Base plus depth change over 1 and 7 days), "
            f"trained with the settings from the Optuna search.</div>"
            f"<div class=headline>{tiles}</div>{''.join(parts)}</main></body></html>")
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
