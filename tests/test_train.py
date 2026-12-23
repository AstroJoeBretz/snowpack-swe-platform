"""Tests for ml/train.py, checkpoint A: training the Base model on made-up data.

train_base_model(X_train, y_train, X_tune, y_tune, seed=0, params=None) -> a fitted lightgbm.LGBMRegressor

X tables have the BASE_FEATURES columns; y is snow density. The tune set is used only to decide
when to stop adding trees. The model must treat snow_class as a category, give the same
predictions for the same seed, and refuse any table or target with missing values.
"""

import numpy as np
import pandas as pd
import pytest

from helpers import make_history_table, make_table, rule, snowfall_rule
from ml import train
from ml.features import BASE_FEATURES, HISTORY_FEATURES
from ml.train import DEFAULT_PARAMS, FIXED_PARAMS, MODEL_NAME, compare_with_formulas, features_fingerprint, load_or_build_features, train_base_model, train_history_model


def rmse(truth, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(truth) - np.asarray(predicted)) ** 2)))


@pytest.fixture
def tables():
    """Train, tune and fresh rows, all following the rule exactly."""
    train, tune, fresh = make_table(3000, 1), make_table(600, 2), make_table(600, 3)
    return train, rule(train), tune, rule(tune), fresh, rule(fresh)


def test_it_learns_a_simple_rule(tables):
    X_train, y_train, X_tune, y_tune, X_fresh, y_fresh = tables
    model = train_base_model(X_train, y_train, X_tune, y_tune)
    guess_the_mean = rmse(y_fresh, np.full(len(y_fresh), y_train.mean()))
    assert rmse(y_fresh, model.predict(X_fresh)) < 0.25 * guess_the_mean


def test_it_remembers_the_column_order(tables):
    X_train, y_train, X_tune, y_tune, *_ = tables
    model = train_base_model(X_train, y_train, X_tune, y_tune)
    assert list(model.booster_.feature_name()) == list(BASE_FEATURES)


def test_same_seed_gives_identical_predictions(tables):
    X_train, y_train, X_tune, y_tune, X_fresh, _ = tables
    noisy = y_train + np.random.default_rng(0).normal(0, 0.02, len(y_train))
    first = train_base_model(X_train, noisy, X_tune, y_tune, seed=5).predict(X_fresh)
    again = train_base_model(X_train, noisy, X_tune, y_tune, seed=5).predict(X_fresh)
    assert np.array_equal(first, again)


def test_it_stops_adding_trees_when_the_tune_set_stops_improving():
    # The answer is pure noise, so the tune score cannot keep improving
    rng = np.random.default_rng(0)
    X_train, X_tune = make_table(2000, 1), make_table(500, 2)
    y_train = pd.Series(rng.normal(0.25, 0.05, 2000))
    y_tune = pd.Series(rng.normal(0.25, 0.05, 500))
    model = train_base_model(X_train, y_train, X_tune, y_tune)
    assert model.booster_.num_trees() < model.n_estimators


def test_snow_class_is_a_category_not_a_number_line(tables):
    X_train, y_train, X_tune, y_tune, *_ = tables
    model = train_base_model(X_train, y_train, X_tune, y_tune)
    info = model.booster_.dump_model()["feature_infos"]
    # LightGBM lists the values of a category; a numeric feature has an empty list and a range instead
    assert {0, 1, 2, 3, 4, 5} <= set(info["snow_class"]["values"])  # LightGBM also lists -1 for "other"
    assert info["depth_cm"]["values"] == []


def test_a_class_that_breaks_the_number_order_is_learned():
    # Classes 0, 2 and 4 are dense, 1, 3 and 5 are light: no single cut on the number line separates them
    X_train, X_tune, X_fresh = make_table(3000, 1), make_table(600, 2), make_table(600, 3)

    def density(table):
        return pd.Series(np.where(table["snow_class"] % 2 == 0, 0.35, 0.15))

    model = train_base_model(X_train, density(X_train), X_tune, density(X_tune))
    assert rmse(density(X_fresh), model.predict(X_fresh)) < 0.01


@pytest.mark.parametrize("which", ["X_train", "X_tune"])
def test_missing_values_in_the_inputs_are_refused(tables, which):
    X_train, y_train, X_tune, y_tune, *_ = tables
    bad = {"X_train": X_train, "X_tune": X_tune}[which].copy()
    bad.iloc[3, 1] = np.nan
    arguments = {"X_train": X_train, "X_tune": X_tune, which: bad}
    with pytest.raises(ValueError):
        train_base_model(arguments["X_train"], y_train, arguments["X_tune"], y_tune)


@pytest.mark.parametrize("which", ["y_train", "y_tune"])
def test_missing_values_in_the_answers_are_refused(tables, which):
    X_train, y_train, X_tune, y_tune, *_ = tables
    y = {"y_train": y_train, "y_tune": y_tune}[which].copy()
    y.iloc[3] = np.nan
    arguments = {"y_train": y_train, "y_tune": y_tune, which: y}
    with pytest.raises(ValueError):
        train_base_model(X_train, arguments["y_train"], X_tune, arguments["y_tune"])


def test_the_input_tables_are_not_changed(tables):
    X_train, y_train, X_tune, y_tune, *_ = tables
    before = [X_train.copy(), y_train.copy(), X_tune.copy(), y_tune.copy()]
    train_base_model(X_train, y_train, X_tune, y_tune)
    pd.testing.assert_frame_equal(before[0], X_train)
    pd.testing.assert_series_equal(before[1], y_train)
    pd.testing.assert_frame_equal(before[2], X_tune)
    pd.testing.assert_series_equal(before[3], y_tune)


@pytest.mark.parametrize("which", ["train", "tune"])
@pytest.mark.parametrize("change", ["reordered", "renamed", "extra", "missing"])
def test_wrong_columns_are_refused(tables, which, change):
    X_train, y_train, X_tune, y_tune, *_ = tables
    bad = {"train": X_train, "tune": X_tune}[which]
    bad = {
        "reordered": bad[list(reversed(BASE_FEATURES))],
        "renamed": bad.rename(columns={"depth_cm": "depth"}),
        "extra": bad.assign(SWE=1.0),
        "missing": bad.drop(columns="latitude"),
    }[change]
    arguments = {"train": X_train, "tune": X_tune, which: bad}
    with pytest.raises(ValueError):
        train_base_model(arguments["train"], y_train, arguments["tune"], y_tune)


# --- compare_with_formulas ----------------------------------------------------

@pytest.fixture
def scored_rows() -> pd.DataFrame:
    """Three rows from the formula tests: the second has no Sturm answer, the third no Jonas answer."""
    return pd.DataFrame(
        {
            "Site": ["1:XX:SNTL", "2:XX:SNTL", "3:XX:SNTL"],
            "Snow_Class": ["Alpine", "Ephemeral", "Maritime"],
            "Date": pd.to_datetime(["2021-01-01 08:00", "2021-02-01 08:00", "2021-07-01 08:00"], utc=True),
            "Snow_Depth": [100.0, 40.0, 30.0],
            "Elevation": [1000.0, 1500.0, 1000.0],
            "Sturm_DOWY": [1.0, 32.0, np.nan],
            "Pistochi_DOWY": [62, 93, 243],
            "SWE": [30.0, 12.0, 12.0],
            "Snow_Density": [0.3, 0.3, 0.4],
        },
        index=[7, 8, 9],
    )


def test_the_table_has_the_formulas_and_the_model(scored_rows):
    table, _ = compare_with_formulas(scored_rows, scored_rows["Snow_Density"], 0.25)
    assert list(table["Method"]) == ["Mean guess", "Pistocchi", "Sturm", "Jonas", MODEL_NAME]


def test_a_perfect_model_scores_perfectly(scored_rows):
    table, _ = compare_with_formulas(scored_rows.iloc[:1], scored_rows["Snow_Density"].iloc[:1], 0.25)
    model = table.set_index("Method").loc[MODEL_NAME]
    assert model["Density RMSE"] == pytest.approx(0)
    assert model["SWE RMSE (cm)"] == pytest.approx(0)
    assert model["SWE within 10%"] == 1.0
    assert table.set_index("Method").loc["Mean guess", "Density RMSE"] > 0


def test_the_model_is_scored_only_on_rows_every_formula_answers(scored_rows):
    # Row 8 has no Sturm answer and row 9 no Jonas answer, so only row 7 is left
    wild_guess = np.array([0.3, 0.9, 0.9])
    table, rows = compare_with_formulas(scored_rows, wild_guess, 0.25)
    assert rows == 1
    assert table.set_index("Method").loc[MODEL_NAME, "Density RMSE"] == pytest.approx(0)


def test_predictions_are_matched_to_rows_by_position(scored_rows):
    # The rows are indexed 7, 8, 9: the first prediction belongs to row 7, not to a row labelled 0
    table, rows = compare_with_formulas(scored_rows, np.array([0.3, 0.3, 0.4]), 0.25)
    assert rows == 1
    assert table.set_index("Method").loc[MODEL_NAME, "Density RMSE"] == pytest.approx(0)


@pytest.mark.parametrize("count", [0, 2, 4])
def test_the_wrong_number_of_predictions_is_refused(scored_rows, count):
    with pytest.raises(ValueError):
        compare_with_formulas(scored_rows, np.zeros(count), 0.25)


# --- saved features -----------------------------------------------------------

@pytest.fixture
def counted_builds(monkeypatch):
    """Replace make_features with one that returns made-up features and counts how often it runs."""
    calls = []

    def fake(df):
        calls.append(len(df))
        return make_table(len(df), 0).set_axis(df.index)

    monkeypatch.setattr(train, "make_features", fake)
    return calls


def test_features_are_built_once_then_read_back(tmp_path, counted_builds):
    rows = pd.DataFrame({"Site": ["a"] * 5}, index=[3, 4, 5, 6, 7])
    path = tmp_path / "features.parquet"
    first = load_or_build_features(rows, path)
    again = load_or_build_features(rows, path)
    assert counted_builds == [5]
    pd.testing.assert_frame_equal(first, again)


def test_saved_features_for_other_rows_are_rebuilt(tmp_path, counted_builds):
    path = tmp_path / "features.parquet"
    load_or_build_features(pd.DataFrame({"Site": ["a"] * 5}, index=[3, 4, 5, 6, 7]), path)
    other = pd.DataFrame({"Site": ["a"] * 5}, index=[3, 4, 5, 6, 8])
    rebuilt = load_or_build_features(other, path)
    assert counted_builds == [5, 5]
    assert list(rebuilt.index) == [3, 4, 5, 6, 8]
    assert load_or_build_features(other, path).index.equals(other.index)  # the new copy is now the saved one
    assert counted_builds == [5, 5]


def test_the_fingerprint_is_a_stable_short_code():
    assert features_fingerprint() == features_fingerprint()
    assert len(features_fingerprint()) == 8
    int(features_fingerprint(), 16)  # hexadecimal


def test_the_fingerprint_changes_when_the_feature_code_changes(tmp_path, monkeypatch):
    (tmp_path / "ml").mkdir()
    monkeypatch.setattr(train, "ROOT", tmp_path)
    for name in ("features.py", "prepare.py"):
        (tmp_path / "ml" / name).write_text("original", encoding="utf-8")
    before = features_fingerprint()
    (tmp_path / "ml" / "prepare.py").write_text("changed", encoding="utf-8")
    assert features_fingerprint() != before
    (tmp_path / "ml" / "prepare.py").write_text("original", encoding="utf-8")
    assert features_fingerprint() == before


# --- settings (params) --------------------------------------------------------

def test_the_default_settings_are_used_when_none_are_given(tables):
    X_train, y_train, X_tune, y_tune, *_ = tables
    settings = train_base_model(X_train, y_train, X_tune, y_tune).get_params()
    for name, value in DEFAULT_PARAMS.items():
        assert settings[name] == value


def test_given_settings_replace_only_those_defaults(tables):
    X_train, y_train, X_tune, y_tune, *_ = tables
    settings = train_base_model(X_train, y_train, X_tune, y_tune, params={"num_leaves": 4}).get_params()
    assert settings["num_leaves"] == 4
    assert settings["learning_rate"] == DEFAULT_PARAMS["learning_rate"]


def test_given_settings_change_the_model(tables):
    X_train, y_train, X_tune, y_tune, X_fresh, _ = tables
    noisy = y_train + np.random.default_rng(0).normal(0, 0.02, len(y_train))
    plain = train_base_model(X_train, noisy, X_tune, y_tune).predict(X_fresh)
    small = train_base_model(X_train, noisy, X_tune, y_tune, params={"num_leaves": 2}).predict(X_fresh)
    assert not np.array_equal(plain, small)


@pytest.mark.parametrize("name", FIXED_PARAMS)
def test_fixed_settings_cannot_be_changed(tables, name):
    X_train, y_train, X_tune, y_tune, *_ = tables
    with pytest.raises(ValueError):
        train_base_model(X_train, y_train, X_tune, y_tune, params={name: 1})


def test_the_seed_matters_once_rows_are_sampled(tables):
    X_train, y_train, X_tune, y_tune, X_fresh, _ = tables
    noisy = y_train + np.random.default_rng(0).normal(0, 0.02, len(y_train))
    sampled = {"subsample": 0.7}

    def predict(seed):
        return train_base_model(X_train, noisy, X_tune, y_tune, seed=seed, params=sampled).predict(X_fresh)

    assert np.array_equal(predict(1), predict(1))
    assert not np.array_equal(predict(1), predict(2))


# --- History model ------------------------------------------------------------

def test_the_history_model_learns_from_the_change_in_depth():
    X_train, X_tune, X_fresh = make_history_table(3000, 1), make_history_table(600, 2), make_history_table(600, 3)
    model = train_history_model(X_train, snowfall_rule(X_train), X_tune, snowfall_rule(X_tune))
    guess_the_mean = rmse(snowfall_rule(X_fresh), np.full(len(X_fresh), snowfall_rule(X_train).mean()))
    assert rmse(snowfall_rule(X_fresh), model.predict(X_fresh)) < 0.25 * guess_the_mean
    assert list(model.booster_.feature_name()) == list(HISTORY_FEATURES)


def test_the_base_model_cannot_use_the_change_in_depth():
    X_train, X_tune, X_fresh = make_history_table(3000, 1), make_history_table(600, 2), make_history_table(600, 3)
    base = list(BASE_FEATURES)
    model = train_base_model(X_train[base], snowfall_rule(X_train), X_tune[base], snowfall_rule(X_tune))
    history = train_history_model(X_train, snowfall_rule(X_train), X_tune, snowfall_rule(X_tune))
    assert rmse(snowfall_rule(X_fresh), history.predict(X_fresh)) < 0.5 * rmse(snowfall_rule(X_fresh), model.predict(X_fresh[base]))


def test_each_model_refuses_the_other_models_table():
    history_train, history_tune = make_history_table(500, 1), make_history_table(200, 2)
    base_train, base_tune = make_table(500, 1), make_table(200, 2)
    with pytest.raises(ValueError, match="columns must be"):
        train_base_model(history_train, rule(base_train), history_tune, rule(base_tune))
    with pytest.raises(ValueError, match="columns must be"):
        train_history_model(base_train, rule(base_train), base_tune, rule(base_tune))


def test_the_history_model_refuses_missing_values():
    X_train, X_tune = make_history_table(500, 1), make_history_table(200, 2)
    X_train.iloc[3, X_train.columns.get_loc("depth_change_7d")] = np.nan
    with pytest.raises(ValueError, match="Missing values in X train"):
        train_history_model(X_train, snowfall_rule(X_train).fillna(0.2), X_tune, snowfall_rule(X_tune))


def test_history_features_are_saved_and_read_back_with_their_own_columns(tmp_path):
    table = make_history_table(50, 1)
    frame = pd.DataFrame(index=table.index)
    calls = []

    def build(df):
        calls.append(len(df))
        return table.loc[df.index]

    path = tmp_path / "history.parquet"
    columns = list(HISTORY_FEATURES)
    first = load_or_build_features(frame, path, build=build, columns=columns)
    second = load_or_build_features(frame, path, build=build, columns=columns)
    pd.testing.assert_frame_equal(first, second)
    assert calls == [50]  # the second call read the saved copy
    # A copy saved with the Base columns is not a History table, so it is rebuilt
    table[list(BASE_FEATURES)].to_parquet(path)
    load_or_build_features(frame, path, build=build, columns=columns)
    assert calls == [50, 50]
