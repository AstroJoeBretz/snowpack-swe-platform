import argparse
import hashlib
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import root_mean_squared_error as rmse

from ml.features import BASE_FEATURES, HISTORY_FEATURES
from ml.params import PARAMS_PATH, load_params
from ml.prepare import load_coordinates, load_data, load_demo_sites, make_features, prepare_data
from ml.report import DIMENSIONS, breakdown, format_breakdown
from ml.score_formulas import METHODS, add_predictions, keep_common_rows, score_methods

ROOT = Path(__file__).resolve().parent.parent
MAX_TREES = 2000  # early stopping ends training long before this; it is a ceiling, not a target
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_NAME = "Base model"
DEFAULT_PARAMS = {
    "n_estimators": MAX_TREES,
    "learning_rate": 0.05,
    "num_leaves": 10,
    "subsample_freq": 1,  # row sampling is on whenever a subsample below 1.0 is asked for
}
FIXED_PARAMS = ("objective", "random_state", "deterministic", "force_row_wise")  # set by this module, not by callers


def _check_inputs(name: str, X: pd.DataFrame, y: pd.Series, features: Sequence[str] = BASE_FEATURES) -> None:
    """Raise ValueError if X lacks the model's columns, in order, or if X or y has missing values."""
    if list(X.columns) != list(features):
        raise ValueError(f"X {name} columns must be {list(features)}, not {list(X.columns)}.")
    if X.isna().any().any():
        raise ValueError(f"Missing values in X {name}.")
    if y.isna().any():
        raise ValueError(f"Missing values in y {name}.")


def _train(features: Sequence[str], X_train: pd.DataFrame, y_train: pd.Series,
           X_tune: pd.DataFrame, y_tune: pd.Series,
           seed: int, params: dict | None, quantile: float | None = None) -> lgb.LGBMRegressor:
    """Train a LightGBM model of snow density whose inputs are exactly the columns in features.

    By default it predicts the expected density. With quantile (between 0 and 1) it predicts that
    quantile of the density instead, such as 0.95 for a density the truth falls below 95% of the time.

    The tune data only decides when to stop adding trees, so the model never trains on it.
    X tables must have exactly those columns, in order, and no missing values.
    Snow class is treated as a category. The same data and seed give identical predictions.
    params change LightGBM's settings from DEFAULT_PARAMS; the seed and the settings that make
    runs repeatable cannot be changed that way, and trying to raises ValueError.
    """
    fixed = set(params or {}) & set(FIXED_PARAMS)
    if fixed:
        raise ValueError(f"These settings are fixed and cannot be changed: {sorted(fixed)}.")
    if quantile is not None and not 0 < quantile < 1:
        raise ValueError(f"quantile ({quantile}) must be between 0 and 1.")
    objective = {"objective": "regression"} if quantile is None else {"objective": "quantile", "alpha": quantile}
    _check_inputs("train", X_train, y_train, features)
    _check_inputs("tune", X_tune, y_tune, features)
    model = lgb.LGBMRegressor(
        **objective,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        **{**DEFAULT_PARAMS, **(params or {})},
    )
    model.fit(
        X_train,
        y_train,
        eval_X=X_tune,
        eval_y=y_tune,
        eval_metric="rmse" if quantile is None else "quantile",
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=50),
        ],
        categorical_feature=["snow_class"],
    )
    return model


def train_base_model(X_train: pd.DataFrame, y_train: pd.Series,
                     X_tune: pd.DataFrame, y_tune: pd.Series,
                     seed: int = 0, params: dict | None = None) -> lgb.LGBMRegressor:
    """Train the Base model: a LightGBM model of snow density from the BASE_FEATURES columns.

    The tune data only decides when to stop adding trees. See _train for the rest of the rules.
    """
    return _train(BASE_FEATURES, X_train, y_train, X_tune, y_tune, seed, params)


def train_history_model(X_train: pd.DataFrame, y_train: pd.Series,
                        X_tune: pd.DataFrame, y_tune: pd.Series,
                        seed: int = 0, params: dict | None = None) -> lgb.LGBMRegressor:
    """Train the History model: the same as the Base model, with the HISTORY_FEATURES columns."""
    return _train(HISTORY_FEATURES, X_train, y_train, X_tune, y_tune, seed, params)


def train_quantile_model(features: Sequence[str], X_train: pd.DataFrame, y_train: pd.Series,
                         X_tune: pd.DataFrame, y_tune: pd.Series, quantile: float,
                         seed: int = 0, params: dict | None = None) -> lgb.LGBMRegressor:
    """Train a model of one quantile of the density (0.05 and 0.95 bound a 90% range), on the columns in features."""
    return _train(features, X_train, y_train, X_tune, y_tune, seed, params, quantile=quantile)


def features_fingerprint() -> str:
    """Return a short code for the feature-building code, so saved features are never used after it changes."""
    source = b"".join((ROOT / "ml" / name).read_bytes() for name in ("features.py", "prepare.py"))
    return hashlib.sha1(source).hexdigest()[:8]


def load_or_build_features(df: pd.DataFrame, path: Path,
                           build: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
                           columns: Sequence[str] = BASE_FEATURES) -> pd.DataFrame:
    """Return build(df) (make_features if none is given), reading it from path when a saved copy exists
    for exactly these rows and columns."""
    if path.exists():
        saved = pd.read_parquet(path)
        if list(saved.columns) == list(columns) and saved.index.equals(df.index):
            print(f"Features loaded from {path.name}.")
            return saved
        print(f"{path.name} does not match these rows; rebuilding it.")
    features = (build or make_features)(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(path)
    print(f"Features saved to {path.name}.")
    return features


def predict_rows(df: pd.DataFrame, predictions, mean_density: float) -> pd.DataFrame:
    """Return every row of df with the model's and the formulas' predicted densities.

    predictions are the model's densities, in the same order as the rows of df. A formula that
    gives no answer for a row leaves NaN there.
    """
    if len(predictions) != len(df):
        raise ValueError(f"{len(predictions)} predictions for {len(df)} rows.")
    return add_predictions(df, mean_density).assign(pred_model=list(predictions))


def compare_with_formulas(df: pd.DataFrame, predictions, mean_density: float) -> tuple[pd.DataFrame, int]:
    """Score the model and the formulas on the rows where every one of them gives an answer.

    Return (the score table, the number of rows scored).
    """
    common = keep_common_rows(predict_rows(df, predictions, mean_density))
    return score_methods(common, {**METHODS, MODEL_NAME: "pred_model"}), len(common)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the Base model and score it on the tune stations.")
    parser.add_argument("--defaults", action="store_true", help=f"ignore the tuned settings in {PARAMS_PATH.name}")
    args = parser.parse_args(argv)
    # The test group is never touched here: it is kept for the final score.
    df_train, df_tune, _ = prepare_data(load_data(), load_coordinates(), load_demo_sites())
    fingerprint = features_fingerprint()
    X_train = load_or_build_features(df_train, PROCESSED_DIR / f"train-{fingerprint}.parquet")
    X_tune = load_or_build_features(df_tune, PROCESSED_DIR / f"tune-{fingerprint}.parquet")

    params = {} if args.defaults else load_params()
    print("Using the tuned settings." if params else "Using the default settings.")
    started = time.perf_counter()
    model = train_base_model(X_train, df_train["Snow_Density"], X_tune, df_tune["Snow_Density"], params=params)
    seconds = time.perf_counter() - started
    print(f"\nTrained in {seconds:.0f} s: best iteration {model.best_iteration_} of at most {MAX_TREES} trees.")

    predictions = model.predict(X_tune)
    every_row = predict_rows(df_tune, predictions, df_train["Snow_Density"].mean())
    common = keep_common_rows(every_row)
    table = score_methods(common, {**METHODS, MODEL_NAME: "pred_model"})
    print(f"Tune group, {len(common):,} of {len(df_tune):,} rows where every method gives an answer:\n")
    print(table.to_string(index=False, formatters={
        "Density RMSE": "{:.3f}".format,
        "SWE RMSE (cm)": "{:.1f}".format,
        "SWE within 10%": "{:.0%}".format,
    }))
    print(f"\nAll {len(every_row):,} tune rows, model alone: density RMSE "
          f"{rmse(every_row['Snow_Density'], every_row['pred_model']):.3f}")
    for dimension in DIMENSIONS:
        print(f"\nBy {dimension.lower()}, all rows (Jonas is scored only where it answers):\n")
        print(format_breakdown(breakdown(every_row, dimension)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
