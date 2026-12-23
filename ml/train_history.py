"""Train the History model and compare it with the Base model on the tune stations.

The History model sees the Base inputs plus how much the depth changed over the last 1 and 7 days.
It can only answer for a reading whose station also has readings on those earlier days, so both
models are trained and scored on exactly those rows: any difference between them is the history.
The test group is never touched here: it is kept for the final score.
"""

import argparse
import time
from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import root_mean_squared_error as rmse

from ml.features import HISTORY_FEATURES
from ml.params import PARAMS_PATH, load_params
from ml.prepare import (
    load_coordinates,
    load_data,
    load_demo_sites,
    make_history_features,
    prepare_data,
    rows_with_history,
)
from ml.report import DIMENSIONS, breakdown, format_breakdown
from ml.score_formulas import METHODS, keep_common_rows, score_methods
from ml.train import (
    MAX_TREES,
    PROCESSED_DIR,
    features_fingerprint,
    load_or_build_features,
    predict_rows,
    train_base_model,
    train_history_model,
)

BASE_NAME = "Base model"
HISTORY_NAME = "History model"


def with_both_predictions(df: pd.DataFrame, base_predictions, history_predictions, mean_density: float) -> pd.DataFrame:
    """Return every row of df with the formulas' densities and both models' (columns pred_base, pred_history).

    Both lists of predictions are in the same order as the rows of df; ValueError if either has the wrong length.
    """
    if len(base_predictions) != len(df):
        raise ValueError(f"{len(base_predictions)} Base predictions for {len(df)} rows.")
    return predict_rows(df, history_predictions, mean_density).rename(columns={"pred_model": "pred_history"}).assign(
        pred_base=list(base_predictions))


def compare_models(rows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Score the formulas and both models on the rows where every formula gives an answer.

    rows come from with_both_predictions. Return (the score table, the number of rows scored).
    """
    common = keep_common_rows(rows)
    return score_methods(common, {**METHODS, BASE_NAME: "pred_base", HISTORY_NAME: "pred_history"}), len(common)


def compare_breakdown(rows: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Return one row per group along a dimension: how many rows, and for the Base and the History model
    the density RMSE, the SWE RMSE in cm and the share of SWE predictions within 10% of the truth.

    All rows of the groups are used (not only those the formulas answer), so the two models are
    compared on exactly the same rows. Groups with no rows are left out.
    """
    history = breakdown(rows, dimension, model_column="pred_history", baseline_column="pred_base", baseline_name="Base")
    base = breakdown(rows, dimension, model_column="pred_base", baseline_column="pred_history", baseline_name="History")
    return pd.DataFrame({
        dimension: history[dimension],
        "Rows": history["Rows"],
        "Base density RMSE": base["Model density RMSE"],
        "History density RMSE": history["Model density RMSE"],
        "Base SWE RMSE (cm)": base["Model SWE RMSE (cm)"],
        "History SWE RMSE (cm)": history["Model SWE RMSE (cm)"],
        "Base within 10%": base["Model SWE within 10%"],
        "History within 10%": history["Model SWE within 10%"],
    })


def load_history_tables(raw: pd.DataFrame, df_train: pd.DataFrame, df_tune: pd.DataFrame
                        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train rows, tune rows, train inputs, tune inputs) for the rows that have the History model's earlier readings.

    The inputs are saved in data/processed and read back while the code that builds them is unchanged.
    """
    train_rows, tune_rows = rows_with_history(raw, df_train), rows_with_history(raw, df_tune)
    print(f"Rows with a reading 1 and 7 days earlier: train {len(train_rows):,} of {len(df_train):,}, "
          f"tune {len(tune_rows):,} of {len(df_tune):,}.")
    fingerprint = features_fingerprint()

    def history(rows: pd.DataFrame, name: str) -> pd.DataFrame:
        return load_or_build_features(rows, PROCESSED_DIR / f"history-{name}-{fingerprint}.parquet",
                                      build=lambda part: make_history_features(part, raw), columns=HISTORY_FEATURES)
    return train_rows, tune_rows, history(train_rows, "train"), history(tune_rows, "tune")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the History model and compare it with the Base model on the tune stations.")
    parser.add_argument("--defaults", action="store_true", help=f"ignore the tuned settings in {PARAMS_PATH.name}")
    args = parser.parse_args(argv)
    raw = load_data()
    df_train, df_tune, _ = prepare_data(raw, load_coordinates(), load_demo_sites())
    train_rows, tune_rows, X_train, X_tune = load_history_tables(raw, df_train, df_tune)
    # The Base model gets the same rows and the same first six inputs, so only the history differs
    base_columns = [column for column in HISTORY_FEATURES if not column.startswith("depth_change")]
    y_train, y_tune = train_rows["Snow_Density"], tune_rows["Snow_Density"]

    params = {} if args.defaults else load_params()
    print("Using the tuned settings (found for the Base model)." if params else "Using the default settings.")
    started = time.perf_counter()
    base = train_base_model(X_train[base_columns], y_train, X_tune[base_columns], y_tune, params=params)
    history_model = train_history_model(X_train, y_train, X_tune, y_tune, params=params)
    print(f"\nTrained both in {time.perf_counter() - started:.0f} s: best iteration "
          f"{base.best_iteration_} (Base) and {history_model.best_iteration_} (History) of at most {MAX_TREES} trees.")

    rows = with_both_predictions(tune_rows, base.predict(X_tune[base_columns]), history_model.predict(X_tune),
                                 y_train.mean())
    table, scored = compare_models(rows)
    print(f"\nTune group, {scored:,} of {len(rows):,} rows where every method gives an answer:\n")
    print(table.to_string(index=False, formatters={
        "Density RMSE": "{:.3f}".format,
        "SWE RMSE (cm)": "{:.1f}".format,
        "SWE within 10%": "{:.0%}".format,
    }))
    print(f"\nAll {len(rows):,} tune rows with history: density RMSE "
          f"Base {rmse(rows['Snow_Density'], rows['pred_base']):.4f}, History {rmse(rows['Snow_Density'], rows['pred_history']):.4f}")
    importance = pd.Series(history_model.booster_.feature_importance("gain"), index=HISTORY_FEATURES)
    print("\nShare of the History model's gain by input:\n" + (importance / importance.sum()).sort_values(ascending=False).map("{:.1%}".format).to_string())
    for dimension in DIMENSIONS:
        print(f"\nBy {dimension.lower()}, Base against History on the same rows:\n")
        print(format_breakdown(compare_breakdown(rows, dimension)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
