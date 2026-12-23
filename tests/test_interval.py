"""Tests for ml/interval.py: a 90% range around each density prediction.

conformity_scores(truth, lower, upper) -> how far outside the range each truth is (negative inside)
conformal_margin(scores, miss_rate) -> the margin that holds the truth on at least 1 - miss_rate of the rows
make_range(point, lower, upper, margin) -> table with low and high
coverage(truth, low, high) -> share of rows inside the range
train_range_models / calibrate -> the 5th and 95th percentile models and their margin
coverage_on_new_stations -> trials of picking the margin on some stations and scoring others
"""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st

from helpers import make_table, rule
from ml.features import BASE_FEATURES
from ml.interval import (
    HIGH_QUANTILE,
    LOW_QUANTILE,
    calibrate,
    conformal_margin,
    conformity_scores,
    coverage,
    coverage_on_new_stations,
    make_range,
    train_range_models,
)
from ml.train import train_base_model, train_quantile_model

finite = st.floats(min_value=-1, max_value=1, allow_nan=False)


# --- scores and margin --------------------------------------------------------

def test_the_score_is_the_distance_outside_the_range_or_negative_inside():
    truth = [0.30, 0.10, 0.50, 0.20, 0.40]
    scores = conformity_scores(truth, lower=[0.2] * 5, upper=[0.4] * 5)
    assert scores == pytest.approx([-0.10, 0.10, 0.10, 0.0, 0.0])  # inside by 0.1; 0.1 under; 0.1 over; on each end


def test_the_score_does_not_care_which_end_comes_first():
    truth, lower, upper = [0.1, 0.3, 0.5], [0.2, 0.2, 0.2], [0.4, 0.4, 0.4]
    assert conformity_scores(truth, lower, upper) == pytest.approx(conformity_scores(truth, upper, lower))


def test_scores_need_matching_lengths_and_no_missing_values():
    with pytest.raises(ValueError, match="same length"):
        conformity_scores([0.1, 0.2], [0.1], [0.3, 0.3])
    with pytest.raises(ValueError, match="Missing"):
        conformity_scores([0.1, np.nan], [0.1, 0.1], [0.3, 0.3])
    with pytest.raises(ValueError, match="Missing"):
        conformity_scores([0.1, 0.1], [0.1, np.nan], [0.3, 0.3])


def test_the_margin_is_the_rank_th_smallest_score():
    scores = np.arange(1, 20)  # 19 scores: rank = ceil(20 * 0.9) = 18
    assert conformal_margin(scores, 0.10) == 18
    assert conformal_margin(np.arange(1, 10), 0.10) == 9  # 9 scores: rank = ceil(10 * 0.9) = 9, the largest
    assert conformal_margin(np.arange(1, 101), 0.20) == 81  # rank = ceil(101 * 0.8) = 81


def test_the_margin_does_not_depend_on_the_order_of_the_scores():
    scores = np.random.default_rng(0).normal(size=200)
    assert conformal_margin(scores) == conformal_margin(scores[::-1]) == conformal_margin(np.sort(scores))


def test_a_margin_can_be_negative_when_the_models_range_is_too_wide():
    assert conformal_margin(np.full(50, -0.03)) == pytest.approx(-0.03)


def test_too_few_rows_for_the_range_is_an_error():
    with pytest.raises(ValueError, match="too few"):
        conformal_margin(np.arange(8), 0.10)  # rank = ceil(9 * 0.9) = 9 > 8
    with pytest.raises(ValueError, match="too few"):
        conformal_margin([], 0.10)


@pytest.mark.parametrize("miss_rate", [0, 1, -0.1, 1.5])
def test_miss_rate_must_be_between_0_and_1(miss_rate):
    with pytest.raises(ValueError, match="between 0 and 1"):
        conformal_margin(np.arange(100), miss_rate)


def test_missing_scores_are_an_error():
    with pytest.raises(ValueError, match="Missing"):
        conformal_margin([0.1] * 50 + [np.nan])


@given(st.lists(finite, min_size=9, max_size=300), st.sampled_from([0.05, 0.1, 0.2]))
def test_the_margin_holds_at_least_the_wanted_share_of_the_rows_it_was_chosen_on(scores, miss_rate):
    if math.ceil((len(scores) + 1) * (1 - miss_rate)) > len(scores):
        return
    margin = conformal_margin(scores, miss_rate)
    held = np.mean(np.asarray(scores) <= margin)
    assert held >= 1 - miss_rate - 1e-12


# --- the range ----------------------------------------------------------------

def test_the_range_is_widened_by_the_margin_on_each_side():
    result = make_range([0.30], [0.25], [0.35], margin=0.02)
    assert result["low"].tolist() == pytest.approx([0.23])
    assert result["high"].tolist() == pytest.approx([0.37])


def test_a_negative_margin_narrows_the_range_but_not_past_the_point_prediction():
    result = make_range([0.30, 0.26], [0.25, 0.25], [0.35, 0.35], margin=-0.04)
    assert result["low"].tolist() == pytest.approx([0.29, 0.26])  # the second point is below 0.29, so it stays inside
    assert result["high"].tolist() == pytest.approx([0.31, 0.31])


def test_a_point_outside_the_quantile_models_is_still_inside_the_range():
    result = make_range([0.50, 0.10], [0.2, 0.2], [0.3, 0.3], margin=0.0)
    assert result["high"][0] == pytest.approx(0.50) and result["low"][1] == pytest.approx(0.10)


def test_crossed_quantile_predictions_are_put_in_order():
    result = make_range([0.30], lower=[0.35], upper=[0.25], margin=0.0)
    assert result["low"][0] == pytest.approx(0.25) and result["high"][0] == pytest.approx(0.35)


def test_the_range_never_goes_below_zero():
    result = make_range([0.05], [0.02], [0.08], margin=0.05)
    assert result["low"][0] == 0.0
    assert result["high"][0] == pytest.approx(0.13)


def test_range_has_one_row_per_prediction_and_keeps_order():
    result = make_range([0.1, 0.2, 0.3], [0.05, 0.15, 0.25], [0.15, 0.25, 0.35], 0.0)
    assert list(result.columns) == ["low", "high"]
    assert result["low"].tolist() == pytest.approx([0.05, 0.15, 0.25])


@given(st.lists(st.tuples(st.floats(0, 0.6), st.floats(0, 0.6), st.floats(0, 0.6)), min_size=1, max_size=40),
       st.floats(-0.1, 0.1))
def test_the_range_always_holds_its_point_and_is_in_order(rows, margin):
    point, lower, upper = zip(*rows)
    result = make_range(point, lower, upper, margin)
    assert (result["low"] <= result["high"]).all()
    assert (result["low"] <= np.asarray(point) + 1e-12).all() and (result["high"] >= np.asarray(point) - 1e-12).all()
    assert (result["low"] >= 0).all()


def test_coverage_counts_the_ends_as_inside():
    assert coverage([0.1, 0.2, 0.3, 0.4], low=[0.1, 0.25, 0.2, 0.0], high=[0.1, 0.3, 0.3, 0.3]) == pytest.approx(0.5)
    assert coverage([0.2], [0.2], [0.2]) == 1.0


# --- the models and the margin ------------------------------------------------

def noisy(table: pd.DataFrame, seed: int) -> pd.Series:
    """The rule plus noise that is bigger late in the water year, so a good range gets wider with the day."""
    rng = np.random.default_rng(seed)
    return rule(table) + rng.normal(0, 1, len(table)) * (0.01 + 0.0001 * table["day_of_water_year"])


@pytest.fixture(scope="module")
def trained():
    train, tune, calibration, fresh = (make_table(n, s) for n, s in [(5000, 1), (1000, 2), (3000, 3), (6000, 4)])
    y = {name: noisy(table, i) for i, (name, table) in enumerate(
        [("train", train), ("tune", tune), ("calibration", calibration), ("fresh", fresh)], start=10)}
    lower, upper = train_range_models(BASE_FEATURES, train, y["train"], tune, y["tune"])
    point = train_base_model(train, y["train"], tune, y["tune"])
    margin = calibrate(lower, upper, calibration, y["calibration"])
    return {"tables": dict(train=train, tune=tune, calibration=calibration, fresh=fresh), "y": y,
            "lower": lower, "upper": upper, "point": point, "margin": margin}


def test_the_quantiles_are_the_5th_and_95th():
    assert (LOW_QUANTILE, HIGH_QUANTILE) == pytest.approx((0.05, 0.95))


def test_the_calibrated_range_holds_the_truth_about_nine_times_in_ten(trained):
    t = trained
    fresh = t["tables"]["fresh"]
    result = make_range(t["point"].predict(fresh), t["lower"].predict(fresh), t["upper"].predict(fresh), t["margin"])
    assert 0.87 <= coverage(t["y"]["fresh"], result["low"], result["high"]) <= 0.93


def test_the_range_is_wider_where_the_noise_is_bigger(trained):
    t = trained
    fresh = t["tables"]["fresh"]
    result = make_range(t["point"].predict(fresh), t["lower"].predict(fresh), t["upper"].predict(fresh), t["margin"])
    width = result["high"] - result["low"]
    early, late = (fresh["day_of_water_year"] < 100).to_numpy(), (fresh["day_of_water_year"] > 270).to_numpy()
    assert width[late].mean() > 1.5 * width[early].mean()


def test_the_margin_is_small_when_the_quantile_models_were_already_right(trained):
    assert abs(trained["margin"]) < 0.02


def test_the_low_model_predicts_below_the_high_model_almost_always(trained):
    fresh = trained["tables"]["fresh"]
    assert (trained["lower"].predict(fresh) < trained["upper"].predict(fresh)).mean() > 0.99


def test_calibrating_on_rows_the_range_misses_widens_it(trained):
    t = trained
    calibration = t["tables"]["calibration"]
    shifted = t["y"]["calibration"] + 0.1  # a calibration set that is much denser than the models expect
    assert calibrate(t["lower"], t["upper"], calibration, shifted) > t["margin"] + 0.05


def test_a_quantile_model_must_be_between_0_and_1():
    table = make_table(300, 1)
    for bad in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError, match="between 0 and 1"):
            train_quantile_model(BASE_FEATURES, table, rule(table), table, rule(table), bad)


def test_quantile_models_refuse_a_table_with_missing_values():
    table, tune = make_table(300, 1), make_table(100, 2)
    table.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="Missing values in X train"):
        train_quantile_model(BASE_FEATURES, table, rule(table).fillna(0.2), tune, rule(tune), 0.9)


# --- coverage on stations the margin was not chosen on ------------------------

@pytest.fixture
def stations():
    """40 stations of 50 rows each; the truth is 0.3 + noise, and the range is always 0.2 to 0.4."""
    rng = np.random.default_rng(0)
    sites = np.repeat([f"{i}:XX:SNTL" for i in range(40)], 50)
    truth = 0.3 + rng.normal(0, 0.06, len(sites))
    lower, upper = np.full(len(sites), 0.2), np.full(len(sites), 0.4)
    return sites, truth, lower, upper, conformity_scores(truth, lower, upper)


def test_coverage_on_new_stations_gives_one_value_per_trial(stations):
    sites, truth, lower, upper, scores = stations
    result = coverage_on_new_stations(sites, scores, truth, lower, upper, repeats=7)
    assert result.shape == (7,)
    assert ((0 <= result) & (result <= 1)).all()


def test_the_coverage_on_other_stations_is_close_to_the_target_when_stations_are_alike(stations):
    sites, truth, lower, upper, scores = stations
    result = coverage_on_new_stations(sites, scores, truth, lower, upper, repeats=30)
    assert 0.87 < result.mean() < 0.94


def test_the_same_seed_gives_the_same_trials(stations):
    sites, truth, lower, upper, scores = stations
    first = coverage_on_new_stations(sites, scores, truth, lower, upper, seed=3)
    assert np.array_equal(first, coverage_on_new_stations(sites, scores, truth, lower, upper, seed=3))
    assert not np.array_equal(first, coverage_on_new_stations(sites, scores, truth, lower, upper, seed=4))


def test_a_margin_from_other_stations_misses_when_stations_differ():
    """Half the stations are much noisier. Rows from the quiet half pick a margin that is too small for the noisy half."""
    rng = np.random.default_rng(0)
    sites = np.repeat([f"{i}:XX:SNTL" for i in range(40)], 50)
    noise = np.where(np.repeat(np.arange(40), 50) < 20, 0.02, 0.15)
    truth = 0.3 + rng.normal(0, 1, len(sites)) * noise
    lower, upper = np.full(len(sites), 0.25), np.full(len(sites), 0.35)
    scores = conformity_scores(truth, lower, upper)
    result = coverage_on_new_stations(sites, scores, truth, lower, upper, repeats=40)
    assert result.min() < 0.80  # a margin picked from mostly quiet stations misses most of the noisy ones
    assert result.max() > 0.92
    assert result.std() > 0.02


def test_one_station_cannot_be_split_in_two(stations):
    _, truth, lower, upper, scores = stations
    with pytest.raises(ValueError, match="two stations"):
        coverage_on_new_stations(np.full(len(truth), "1:XX:SNTL"), scores, truth, lower, upper)
