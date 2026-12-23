"""Made-up tables shared by the training and tuning tests."""

import numpy as np
import pandas as pd

from ml.features import BASE_FEATURES, HISTORY_FEATURES


def make_table(n: int, seed: int) -> pd.DataFrame:
    """n made-up rows with the model's input columns."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "depth_cm": rng.uniform(10, 200, n),
            "day_of_water_year": rng.integers(1, 367, n),
            "elevation_m": rng.uniform(500, 3500, n),
            "snow_class": rng.integers(0, 6, n),
            "latitude": rng.uniform(35, 55, n),
            "longitude": rng.uniform(-120, -105, n),
        }
    )[list(BASE_FEATURES)]


def rule(table: pd.DataFrame) -> pd.Series:
    """A density that depends only on the day: 0.15 early in the water year, 0.33 at the end."""
    return 0.15 + 0.0005 * table["day_of_water_year"]


def make_history_table(n: int, seed: int) -> pd.DataFrame:
    """n made-up rows with the History model's input columns."""
    rng = np.random.default_rng(seed + 1000)
    table = make_table(n, seed)
    table["depth_change_1d"] = rng.uniform(-10, 10, n)
    table["depth_change_7d"] = rng.uniform(-40, 40, n)
    return table[list(HISTORY_FEATURES)]


def snowfall_rule(table: pd.DataFrame) -> pd.Series:
    """A density that depends only on the week's change in depth: fresh snow is light, settled snow is heavy."""
    return 0.30 - 0.003 * table["depth_change_7d"]
