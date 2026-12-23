"""Build the 90% range for the Base and the History model and check how often it holds the truth.

The range models train on the training stations. The margin is chosen on the tune stations, which
the models never train on, and then checked by a cross-check on the tune stations alone (choose the margin on one random half of
the stations and score the other half). The test group is never touched here: it is kept for the final score.
"""

import argparse
from collections.abc import Sequence

import numpy as np
import pandas as pd

from ml.features import BASE_FEATURES, HISTORY_FEATURES
from ml.interval import (
    MISS_RATE,
    calibrate,
    conformity_scores,
    coverage,
    coverage_on_new_stations,
    make_range,
    train_range_models,
)
from ml.params import PARAMS_PATH, load_params
from ml.prepare import load_coordinates, load_data, load_demo_sites, prepare_data
from ml.report import DIMENSIONS, group_labels
from ml.train import PROCESSED_DIR, features_fingerprint, load_or_build_features, train_base_model, train_history_model
from ml.train_history import load_history_tables

MODELS = ("base", "history")


def range_table(rows: pd.DataFrame, low, high, dimension: str) -> pd.DataFrame:
    """Return one row per group along a dimension: how many rows, the share whose true density is inside the range,
    and the typical (median) width of the range in cm of SWE, which is the density range times the depth.

    rows needs Snow_Density, Snow_Depth and whatever the dimension uses; low and high are in the same order as rows.
    """
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if not len(low) == len(high) == len(rows):
        raise ValueError(f"{len(low)} lows and {len(high)} highs for {len(rows)} rows.")
    labels = group_labels(rows, dimension).to_numpy()
    inside = ((rows["Snow_Density"].to_numpy() >= low) & (rows["Snow_Density"].to_numpy() <= high))
    width_cm = (high - low) * rows["Snow_Depth"].to_numpy()
    table = pd.DataFrame({dimension: pd.Series(labels, dtype=group_labels(rows, dimension).dtype), "inside": inside, "width": width_cm})
    grouped = table.groupby(dimension, observed=True)
    return pd.DataFrame({"Rows": grouped.size(), "In range": grouped["inside"].mean(),
                         "Median SWE range (cm)": grouped["width"].median()}).reset_index()


def station_coverage(rows: pd.DataFrame, low, high) -> pd.Series:
    """Return the share of each station's rows whose true density is inside the range (index: station)."""
    inside = (rows["Snow_Density"].to_numpy() >= np.asarray(low)) & (rows["Snow_Density"].to_numpy() <= np.asarray(high))
    return pd.Series(inside, index=rows["Site"].to_numpy()).groupby(level=0).mean()


def _show_table(table: pd.DataFrame) -> str:
    return table.to_string(index=False, formatters={"Rows": "{:,}".format, "In range": "{:.1%}".format,
                                                    "Median SWE range (cm)": "{:.1f}".format})


def load_tables(name: str, raw: pd.DataFrame, df_train: pd.DataFrame, df_tune: pd.DataFrame):
    """Return (features, train rows, tune rows, train inputs, tune inputs) for one model."""
    if name == "history":
        train_rows, tune_rows, X_train, X_tune = load_history_tables(raw, df_train, df_tune)
        return HISTORY_FEATURES, train_rows, tune_rows, X_train, X_tune
    fingerprint = features_fingerprint()
    return (BASE_FEATURES, df_train, df_tune,
            load_or_build_features(df_train, PROCESSED_DIR / f"train-{fingerprint}.parquet"),
            load_or_build_features(df_tune, PROCESSED_DIR / f"tune-{fingerprint}.parquet"))


def report(name: str, raw: pd.DataFrame, df_train: pd.DataFrame, df_tune: pd.DataFrame, params: dict) -> None:
    features, train_rows, tune_rows, X_train, X_tune = load_tables(name, raw, df_train, df_tune)
    y_train, y_tune = train_rows["Snow_Density"], tune_rows["Snow_Density"]
    train = train_history_model if name == "history" else train_base_model
    point = train(X_train, y_train, X_tune, y_tune, params=params).predict(X_tune)
    lower_model, upper_model = train_range_models(features, X_train, y_train, X_tune, y_tune, params=params)
    lower, upper = lower_model.predict(X_tune), upper_model.predict(X_tune)
    margin = calibrate(lower_model, upper_model, X_tune, y_tune)
    final = make_range(point, lower, upper, margin)

    target = 1 - MISS_RATE
    print(f"\n===== {name.capitalize()} model: {target:.0%} range, {len(tune_rows):,} tune rows from {tune_rows['Site'].nunique()} stations =====")
    print(f"Trees: {lower_model.best_iteration_} (low), {upper_model.best_iteration_} (high).")
    print(f"Range from the two quantile models alone holds the truth {coverage(y_tune, np.minimum(lower, upper), np.maximum(lower, upper)):.1%} of the time.")
    print(f"Margin added to each end: {margin:+.4f} g/cm3. With it: {coverage(y_tune, final['low'], final['high']):.1%} "
          f"(the margin was chosen on these rows, so this is at least {target:.0%} by construction).")
    scores = conformity_scores(y_tune, lower, upper)
    trials = coverage_on_new_stations(tune_rows["Site"], scores, y_tune, lower, upper, repeats=30)
    print(f"Cross-check on other stations (margin from half the tune stations, scored on the other half, 30 splits): "
          f"mean {trials.mean():.1%}, lowest {trials.min():.1%}, highest {trials.max():.1%}.")
    per_station = station_coverage(tune_rows, final["low"], final["high"])
    print(f"Per station: median {per_station.median():.0%}; {(per_station >= 0.8).mean():.0%} of stations at 80% or better, "
          f"{(per_station < 0.5).sum()} stations under 50%.")
    swe_width = (final["high"] - final["low"]).to_numpy() * tune_rows["Snow_Depth"].to_numpy()
    print(f"Range width: median {np.median(final['high'] - final['low']):.3f} g/cm3, {np.median(swe_width):.1f} cm of SWE.")
    for dimension in DIMENSIONS:
        print(f"\nBy {dimension.lower()}:\n")
        print(_show_table(range_table(tune_rows, final["low"], final["high"], dimension)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and check the 90% range on the tune stations.")
    parser.add_argument("--model", choices=(*MODELS, "both"), default="both")
    parser.add_argument("--defaults", action="store_true", help=f"ignore the tuned settings in {PARAMS_PATH.name}")
    args = parser.parse_args(argv)
    raw = load_data()
    df_train, df_tune, _ = prepare_data(raw, load_coordinates(), load_demo_sites())
    params = {} if args.defaults else load_params()
    for name in MODELS if args.model == "both" else (args.model,):
        report(name, raw, df_train, df_tune, params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
