"""Get the dataset ready for the model: add each station's location and build the model's inputs."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.features import BASE_FEATURES, base_features

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "clean_data_for_analysis.parquet"
STATIONS_PATH = Path(__file__).resolve().parent.parent / "simulator" / "stations.csv"
COORDINATES_PATH = Path(__file__).resolve().parent.parent / "data" / "reference" / "station_coordinates.csv"


def load_data(filename: Path = DATA_PATH) -> pd.DataFrame:
    """load parquet data"""
    if not filename.exists():
        raise FileNotFoundError(f"Data file not found: {filename}")
    return pd.read_parquet(filename)


def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Filter data by thresholds on depth, SWE, and density"""
    mask = (df["Snow_Depth"] > 5) & (df["SWE"] > 3) & (df["Snow_Density"].between(0.05, 0.6))
    return df[mask]


def load_demo_sites(filename: Path = STATIONS_PATH) -> set[str]:
    """Return the sites that play the demo sensors, which the model must never learn from"""
    return set(pd.read_csv(filename)["site"])


def split_data_by_site(df: pd.DataFrame, random_seed: int = 2, demo_sites: set[str] = frozenset()) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data by site - train:tune:test = 70:10:20
    Data is split by site, so a site is only present in a single split (no data leakage)
    Demo sites are then moved to test; every other site stays where the split put it."""
    df_sites = df[["Site", "Snow_Class"]].drop_duplicates("Site")  # Table of sites
    df_sites_train, df_sites_test = train_test_split(df_sites, test_size=0.2, random_state=random_seed, stratify=df_sites["Snow_Class"])
    df_sites_train, df_sites_tune = train_test_split(df_sites_train, test_size=0.125, random_state=random_seed+1, stratify=df_sites_train["Snow_Class"])

    is_demo = df["Site"].isin(demo_sites)
    df_train = df[df["Site"].isin(df_sites_train["Site"]) & ~is_demo]
    df_tune = df[df["Site"].isin(df_sites_tune["Site"]) & ~is_demo]
    df_test = df[df["Site"].isin(df_sites_test["Site"]) | is_demo]

    return df_train, df_tune, df_test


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


def prepare_data(df_raw: pd.DataFrame, coordinates: pd.DataFrame, demo_sites: set[str],
                 random_seed: int = 2) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the (train, tune, test) tables that scoring and training both use.

    Keeps rows that pass the paper's filters, drops stations without coordinates, then splits
    by station with the demo stations in test.
    """
    df = add_coordinates(filter_rows(df_raw), coordinates)
    return split_data_by_site(df, random_seed=random_seed, demo_sites=demo_sites)
