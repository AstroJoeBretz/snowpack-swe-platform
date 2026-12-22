"""Get the dataset ready for the model: add each station's location and build the model's inputs."""

from pathlib import Path

import pandas as pd

from ml.features import BASE_FEATURES, base_features

COORDINATES_PATH = Path(__file__).resolve().parent.parent / "data" / "reference" / "station_coordinates.csv"


def load_coordinates(filename: Path = COORDINATES_PATH) -> pd.DataFrame:
    """Return the table of stations with columns site, latitude and longitude."""
    return pd.read_csv(filename)


def add_coordinates(df: pd.DataFrame, coordinates: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with latitude and longitude added, dropping stations that have none.

    Row order and index are kept. Raise ValueError if a station is listed twice in coordinates.
    """
    if coordinates["site"].duplicated().any():
        raise ValueError("A station is listed more than once in the coordinates.")
    by_site = coordinates.set_index("site")
    result = df.assign(
        latitude=df["Site"].map(by_site["latitude"]),
        longitude=df["Site"].map(by_site["longitude"]),
    )
    return result[result["latitude"].notna() & result["longitude"].notna()]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model's inputs: one row per row of df (same index), columns BASE_FEATURES.

    Every row goes through base_features, the function the live Lambda uses, so training and
    live predictions prepare their inputs identically. The day is counted from the UTC date.
    A bad row raises ValueError (or TypeError for a missing date) instead of being skipped.
    """
    rows = [
        base_features(depth, when.date(), elevation, snow_class, latitude, longitude)
        for depth, when, elevation, snow_class, latitude, longitude
        in zip(df["Snow_Depth"], df["Date"], df["Elevation"], df["Snow_Class"], df["latitude"], df["longitude"])
    ]
    return pd.DataFrame(rows, index=df.index, columns=list(BASE_FEATURES))
