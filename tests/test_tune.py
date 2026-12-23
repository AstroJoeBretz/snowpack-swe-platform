"""Tests for ml/tune.py: searching for LightGBM settings.

suggest_params(trial) -> dict of settings for one trial
tune(X_train, y_train, X_tune, y_tune, n_trials, seed=0) -> (best settings, their tune density RMSE)
keep_if_better(default_score, params, score, path) -> saves params only if score beats the default's; True if saved
save_params(params, path) / load_params(path) (ml/params.py) -> the best settings as a JSON file; {} if there is none
"""

import json

import optuna
import pytest

from helpers import make_table, rule
from ml.train import train_base_model
from ml.params import load_params, save_params
from ml.tune import keep_if_better, parse_args, suggest_params, tune

SETTINGS = {"num_leaves", "learning_rate", "min_child_samples", "colsample_bytree", "subsample", "reg_lambda"}
RANGES = {
    "num_leaves": (8, 256),
    "learning_rate": (0.02, 0.2),
    "min_child_samples": (20, 2000),
    "colsample_bytree": (0.5, 1.0),
    "subsample": (0.5, 1.0),
    "reg_lambda": (0.001, 100.0),
}


@pytest.fixture
def tables():
    X_train, X_tune = make_table(1500, 1), make_table(400, 2)
    return X_train, rule(X_train), X_tune, rule(X_tune)


# --- suggest_params -----------------------------------------------------------

def test_every_suggestion_has_the_same_settings_inside_their_ranges():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(40):
        params = suggest_params(study.ask())
        assert set(params) == SETTINGS
        for name, (low, high) in RANGES.items():
            assert low <= params[name] <= high, name


def test_whole_number_settings_are_whole_numbers():
    params = suggest_params(optuna.create_study().ask())
    assert isinstance(params["num_leaves"], int)
    assert isinstance(params["min_child_samples"], int)


def test_suggestions_are_accepted_by_the_trainer(tables):
    X_train, y_train, X_tune, y_tune = tables
    params = suggest_params(optuna.create_study().ask())
    model = train_base_model(X_train, y_train, X_tune, y_tune, params=params)
    assert model.get_params()["num_leaves"] == params["num_leaves"]


# --- tune ---------------------------------------------------------------------

def test_tune_returns_the_best_settings_and_their_score(tables):
    X_train, y_train, X_tune, y_tune = tables
    params, score = tune(X_train, y_train, X_tune, y_tune, n_trials=3, seed=4)
    assert set(params) == SETTINGS
    # Training again with those settings must give exactly the score tune reported
    model = train_base_model(X_train, y_train, X_tune, y_tune, seed=4, params=params)
    assert model.best_score_["valid_0"]["rmse"] == pytest.approx(score)


def test_the_same_seed_finds_the_same_settings(tables):
    X_train, y_train, X_tune, y_tune = tables
    first = tune(X_train, y_train, X_tune, y_tune, n_trials=3, seed=1)
    again = tune(X_train, y_train, X_tune, y_tune, n_trials=3, seed=1)
    assert first == again


def test_more_trials_never_do_worse(tables):
    X_train, y_train, X_tune, y_tune = tables
    _, one = tune(X_train, y_train, X_tune, y_tune, n_trials=1, seed=2)
    _, four = tune(X_train, y_train, X_tune, y_tune, n_trials=4, seed=2)
    assert four <= one  # the same seed makes the first trial identical, so the best can only improve


def test_the_best_trial_is_the_one_with_the_lowest_score(tables, monkeypatch):
    """Stand in for training: the score is how far num_leaves is from 100, so the best trial is known."""
    X_train, y_train, X_tune, y_tune = tables
    tried = []

    class FakeModel:
        def __init__(self, score):
            self.best_score_ = {"valid_0": {"rmse": score}}

    def fake_train(X_train, y_train, X_tune, y_tune, seed, params):
        score = abs(params["num_leaves"] - 100) / 1000
        tried.append((params, score))
        return FakeModel(score)

    monkeypatch.setattr("ml.tune.train_base_model", fake_train)
    params, score = tune(X_train, y_train, X_tune, y_tune, n_trials=15, seed=0)
    assert len(tried) == 15
    best_params, best_score = min(tried, key=lambda attempt: attempt[1])
    assert score == best_score
    assert params == best_params
    assert len({attempt[0]["num_leaves"] for attempt in tried}) > 1  # the trials really differ


@pytest.mark.parametrize("n_trials", [0, -1])
def test_at_least_one_trial_is_needed(tables, n_trials):
    X_train, y_train, X_tune, y_tune = tables
    with pytest.raises(ValueError):
        tune(X_train, y_train, X_tune, y_tune, n_trials=n_trials)


def test_tune_refuses_bad_tables_through_the_trainer(tables):
    X_train, y_train, X_tune, y_tune = tables
    X_train = X_train.copy()
    X_train.iloc[0, 0] = float("nan")
    with pytest.raises(ValueError):
        tune(X_train, y_train, X_tune, y_tune, n_trials=1)


# --- saving the settings ------------------------------------------------------

def test_saved_settings_load_back_unchanged(tmp_path):
    params = {"num_leaves": 31, "learning_rate": 0.0731, "min_child_samples": 412, "reg_lambda": 1.5e-3}
    save_params(params, tmp_path / "best.json")
    loaded = load_params(tmp_path / "best.json")
    assert loaded == params
    assert isinstance(loaded["num_leaves"], int)


def test_a_missing_file_means_use_the_defaults(tmp_path):
    assert load_params(tmp_path / "nothing.json") == {}


def test_the_file_is_plain_readable_json_that_ends_with_a_newline(tmp_path):
    save_params({"b": 2, "a": 1}, tmp_path / "best.json")
    text = (tmp_path / "best.json").read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert list(json.loads(text)) == ["a", "b"]  # sorted, so the file only changes when the settings do


# --- keeping only an improvement ----------------------------------------------

def test_better_settings_are_saved(tmp_path):
    path = tmp_path / "best.json"
    assert keep_if_better(0.0535, {"num_leaves": 31}, 0.0510, path)
    assert load_params(path) == {"num_leaves": 31}


@pytest.mark.parametrize("score", [0.0535, 0.0600])
def test_settings_that_are_no_better_are_not_saved(tmp_path, score):
    path = tmp_path / "best.json"
    assert not keep_if_better(0.0535, {"num_leaves": 31}, score, path)
    assert not path.exists()


def test_a_poor_search_leaves_earlier_settings_alone(tmp_path):
    path = tmp_path / "best.json"
    save_params({"num_leaves": 12}, path)
    keep_if_better(0.0535, {"num_leaves": 99}, 0.0700, path)
    assert load_params(path) == {"num_leaves": 12}


def test_thirty_trials_unless_told_otherwise():
    assert parse_args([]).trials == 30
    assert parse_args(["--trials", "5", "--seed", "3"]).trials == 5
