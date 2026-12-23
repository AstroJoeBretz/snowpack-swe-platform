"""A 90% range for each density prediction: the truth should fall inside it about 9 times out of 10.

Two quantile models (the 5th and 95th percentile of density) give a range that is wider where
the model is unsure. Their ranges are usually a little too narrow at stations the model has never
seen, so a margin is added to both ends, chosen on stations the model did not train on (conformalized
quantile regression): it is the smallest margin that would have held the truth for the wanted share
of those stations' rows. The range is for density; multiply by the depth for a range of SWE.
"""

import math
from collections.abc import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.train import train_quantile_model

MISS_RATE = 0.10  # a 90% range misses the truth 10% of the time
LOW_QUANTILE, HIGH_QUANTILE = MISS_RATE / 2, 1 - MISS_RATE / 2


def conformity_scores(truth, lower, upper) -> np.ndarray:
    """Return, per row, how far the truth is outside the range from lower to upper (negative if inside, by how much).

    lower and upper may be in either order. Raise ValueError if the lengths differ or any value is missing.
    """
    truth, lower, upper = (np.asarray(values, dtype=float) for values in (truth, lower, upper))
    if not truth.shape == lower.shape == upper.shape:
        raise ValueError(f"truth, lower and upper must have the same length, not {truth.shape}, {lower.shape}, {upper.shape}.")
    if np.isnan(truth).any() or np.isnan(lower).any() or np.isnan(upper).any():
        raise ValueError("Missing values in the truth or the range.")
    low, high = np.minimum(lower, upper), np.maximum(lower, upper)
    return np.maximum(low - truth, truth - high)


def conformal_margin(scores, miss_rate: float = MISS_RATE) -> float:
    """Return the margin to add to both ends of a range so it holds the truth on at least 1 - miss_rate of these rows.

    scores come from conformity_scores on rows the model did not train on. This is the
    ceil((n + 1) * (1 - miss_rate))-th smallest score, the usual rule that keeps the share
    from falling short on new rows. Raise ValueError if there are too few rows for the rule
    (the margin would have to be infinite) or miss_rate is not between 0 and 1.
    """
    if not 0 < miss_rate < 1:
        raise ValueError(f"miss_rate ({miss_rate}) must be between 0 and 1.")
    scores = np.asarray(scores, dtype=float)
    if np.isnan(scores).any():
        raise ValueError("Missing values in the scores.")
    rank = math.ceil((len(scores) + 1) * (1 - miss_rate))
    if rank > len(scores):
        raise ValueError(f"{len(scores)} rows are too few for a {1 - miss_rate:.0%} range.")
    return float(np.sort(scores)[rank - 1])


def make_range(point, lower, upper, margin: float) -> pd.DataFrame:
    """Return the final range as a table with columns low and high, one row per prediction.

    The two quantile predictions (either order) are widened by margin on each side, never narrowed
    past the point prediction, and the low end is never below 0. So low <= point <= high whenever the point is not negative.
    """
    point, lower, upper = (np.asarray(values, dtype=float) for values in (point, lower, upper))
    low = np.minimum(np.minimum(lower, upper) - margin, point)
    high = np.maximum(np.maximum(lower, upper) + margin, point)
    low = np.maximum(low, 0.0)
    return pd.DataFrame({"low": low, "high": np.maximum(high, low)})


def coverage(truth, low, high) -> float:
    """Return the share of rows whose truth is inside the range from low to high, ends included."""
    truth, low, high = (np.asarray(values, dtype=float) for values in (truth, low, high))
    return float(np.mean((truth >= low) & (truth <= high)))


def train_range_models(features: Sequence[str], X_train: pd.DataFrame, y_train: pd.Series,
                       X_tune: pd.DataFrame, y_tune: pd.Series,
                       seed: int = 0, params: dict | None = None) -> tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]:
    """Train the models of the 5th and 95th percentile of density (low, high)."""
    return tuple(
        train_quantile_model(features, X_train, y_train, X_tune, y_tune, quantile, seed=seed, params=params)
        for quantile in (LOW_QUANTILE, HIGH_QUANTILE)
    )


def calibrate(lower_model, upper_model, X_calibrate: pd.DataFrame, y_calibrate: pd.Series,
              miss_rate: float = MISS_RATE) -> float:
    """Return the margin that makes the two models' range hold the truth on 1 - miss_rate of these rows.

    The rows must be from stations the models did not train on.
    """
    scores = conformity_scores(y_calibrate, lower_model.predict(X_calibrate), upper_model.predict(X_calibrate))
    return conformal_margin(scores, miss_rate)


def coverage_on_new_stations(sites: Sequence[str], scores, truth, lower, upper, repeats: int = 20,
                             seed: int = 0, miss_rate: float = MISS_RATE) -> np.ndarray:
    """Estimate how well a margin chosen on some stations holds on others: return the coverage from each of repeats trials.

    Each trial shares the stations out at random into two halves, picks the margin on one half
    from its scores and measures the share of the other half's rows inside the widened range, so the
    stations being scored were not used to pick the margin. Spread across trials shows how much
    the coverage depends on which stations the margin came from.
    """
    sites = np.asarray(sites)
    scores, truth, lower, upper = (np.asarray(values, dtype=float) for values in (scores, truth, lower, upper))
    unique = np.unique(sites)
    if len(unique) < 2:
        raise ValueError("Need at least two stations to split into halves.")
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(repeats):
        chosen = set(rng.permutation(unique)[: len(unique) // 2])
        in_first = np.fromiter((site in chosen for site in sites), dtype=bool, count=len(sites))
        margin = conformal_margin(scores[in_first], miss_rate)
        other = ~in_first
        low, high = np.minimum(lower, upper)[other] - margin, np.maximum(lower, upper)[other] + margin
        results.append(coverage(truth[other], low, high))
    return np.array(results)
