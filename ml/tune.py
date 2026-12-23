"""Search for LightGBM settings that give the lowest density error on the tune stations."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import optuna
import pandas as pd

from ml.params import PARAMS_PATH, save_params
from ml.prepare import load_coordinates, load_data, load_demo_sites, prepare_data
from ml.train import PROCESSED_DIR, features_fingerprint, load_or_build_features, train_base_model


def suggest_params(trial: optuna.Trial) -> dict:
    """Pick one set of settings for a trial."""
    params = {
        "num_leaves": trial.suggest_int("num_leaves", 8, 256, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 2_000, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.001, 100.0, log=True),
    }
    return params


def tune(X_train: pd.DataFrame, y_train: pd.Series, X_tune: pd.DataFrame, y_tune: pd.Series,
         n_trials: int, seed: int = 0) -> tuple[dict, float]:
    """Try n_trials sets of settings and return (the best settings, their tune density RMSE).

    Each trial trains on the training stations and is scored on the tune stations, so the test
    stations are never involved. The same data and seed give the same answer.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        model = train_base_model(X_train, y_train, X_tune, y_tune, seed=seed, params=suggest_params(trial))
        return float(model.best_score_["valid_0"]["rmse"])

    def report(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        print(f"Trial {trial.number + 1}/{n_trials}: {trial.value:.4f} (best so far {study.best_value:.4f})", flush=True)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, callbacks=[report])
    return study.best_params, study.best_value


def keep_if_better(default_score: float, params: dict, score: float, path: Path = PARAMS_PATH) -> bool:
    """Save params only if they beat the default settings' score, so a poor search never replaces them.

    Return True if they were saved.
    """
    if score >= default_score:
        return False
    save_params(params, path)
    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search for the best LightGBM settings on the tune stations.")
    parser.add_argument("--trials", type=int, default=30, help="how many sets of settings to try")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # The test group is never touched here: it is kept for the final score.
    df_train, df_tune, _ = prepare_data(load_data(), load_coordinates(), load_demo_sites())
    fingerprint = features_fingerprint()
    X_train = load_or_build_features(df_train, PROCESSED_DIR / f"train-{fingerprint}.parquet")
    X_tune = load_or_build_features(df_tune, PROCESSED_DIR / f"tune-{fingerprint}.parquet")
    y_train, y_tune = df_train["Snow_Density"], df_tune["Snow_Density"]

    default = train_base_model(X_train, y_train, X_tune, y_tune, seed=args.seed)
    default_score = float(default.best_score_["valid_0"]["rmse"])
    print(f"\nDefault settings: tune density RMSE {default_score:.4f}\n")

    params, score = tune(X_train, y_train, X_tune, y_tune, n_trials=args.trials, seed=args.seed)
    print(f"\nBest of {args.trials} trials: tune density RMSE {score:.4f} "
          f"({default_score - score:+.4f} better than the defaults)")
    for name, value in sorted(params.items()):
        print(f"  {name}: {value}")
    if keep_if_better(default_score, params, score):
        print(f"\nSaved to {PARAMS_PATH.name}.")
    else:
        print(f"\nNot saved: no better than the defaults.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
