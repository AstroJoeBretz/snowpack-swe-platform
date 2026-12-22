"""Search for LightGBM settings that give the lowest density error on the tune stations."""

import json
from pathlib import Path

import optuna
import pandas as pd

from ml.train import train_base_model

PARAMS_PATH = Path(__file__).resolve().parent / "best_params.json"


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

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value


def save_params(params: dict, path: Path = PARAMS_PATH) -> None:
    """Write the settings as JSON, so retraining later can reuse them."""
    path.write_text(json.dumps(params, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_params(path: Path = PARAMS_PATH) -> dict:
    """Read saved settings; return an empty dict (meaning: use the defaults) if there is no file."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
