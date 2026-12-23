"""Save the outlines of the US states, for the background of the station map in the progress report.

Downloads the Census Bureau's 1:20,000,000 cartographic boundary file (public domain) and writes
data/reference/us_states.json: every state's outline as rings of points, each a list of [longitude, latitude].
The zip is read from memory and not kept.

Run from the project root:  uv run python -m scripts.fetch_state_outlines
"""

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import shapefile  # pyshp

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "reference" / "us_states.json"
URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip"
PARTS = ("shp", "shx", "dbf")


def rings_from_shapefile(reader: shapefile.Reader) -> list[list[list[float]]]:
    """Return every ring of every shape as a list of [longitude, latitude], rounded to 3 decimals (about 100 m)."""
    rings = []
    for shape in reader.shapes():
        starts = list(shape.parts) + [len(shape.points)]
        for begin, end in zip(starts[:-1], starts[1:]):
            rings.append([[round(x, 3), round(y, 3)] for x, y in shape.points[begin:end]])
    return rings


def main() -> int:
    with urllib.request.urlopen(URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    stem = next(name[:-4] for name in archive.namelist() if name.endswith(".shp"))
    reader = shapefile.Reader(**{part: io.BytesIO(archive.read(f"{stem}.{part}")) for part in PARTS})
    rings = rings_from_shapefile(reader)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(rings, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {len(rings)} rings from {len(reader)} states to {OUTPUT} ({OUTPUT.stat().st_size / 1e3:.0f} kB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
