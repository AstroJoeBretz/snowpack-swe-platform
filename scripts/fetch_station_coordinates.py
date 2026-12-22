"""Save each station's latitude and longitude, which the model needs and the dataset lacks.

Reads the station list from the paper's parquet file, looks the stations up in the
NRCS station service (public, no key) and writes data/reference/station_coordinates.csv.
Stations the service does not know are listed and left out of the file.

Run from the project root:  uv run python -m scripts.fetch_station_coordinates
"""

import csv
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw" / "clean_data_for_analysis.parquet"
OUTPUT = ROOT / "data" / "reference" / "station_coordinates.csv"
URL = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/stations?stationTriplets=*:*:SNTL"


def fetch_stations() -> list[dict]:
    with urllib.request.urlopen(URL, timeout=120) as response:
        return json.load(response)


def match_coordinates(sites: list[str], stations: list[dict]) -> tuple[list[dict], list[str]]:
    """Return (rows, missing): a row per site that has coordinates, and the sites that do not."""
    known = {s["stationTriplet"]: s for s in stations
             if s.get("latitude") is not None and s.get("longitude") is not None}
    rows = [{"site": site, "latitude": known[site]["latitude"], "longitude": known[site]["longitude"]}
            for site in sites if site in known]
    missing = [site for site in sites if site not in known]
    return rows, missing


def main() -> int:
    sites = sorted(pd.read_parquet(DATA, columns=["Site"])["Site"].unique())
    rows, missing = match_coordinates(sites, fetch_stations())

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["site", "latitude", "longitude"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} of {len(sites)} stations to {OUTPUT.relative_to(ROOT)}")
    if missing:
        print(f"Not found, left out: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
