import math
from datetime import date, datetime

BASE_FEATURES = ("depth_cm", "day_of_water_year", "elevation_m", "snow_class", "latitude", "longitude")
# The model is trained on each class's position in this tuple, so never reorder it: only append.
SNOW_CLASSES = ("Alpine", "Taiga", "Tundra", "Maritime", "Ephemeral", "Prairie")


def day_of_water_year(day: date) -> int:
    """Return 1 for October 1, counting up to 365 or 366 on September 30."""
    water_year_start = date(day.year if day.month >= 10 else day.year - 1, 10, 1)
    return (day - water_year_start).days + 1


def pistocchi_day(day: date) -> int:
    """Return days counted from the most recent November 1 (Nov 1 = 1), as the Pistocchi formula expects.

    October dates count up from the previous November, so they land at 335-366.
    """
    start = date(day.year if day.month >= 11 else day.year - 1, 11, 1)
    return (day - start).days + 1


def swe_cm(depth_cm: float, density_g_cm3: float) -> float:
    """Return snow water equivalent in cm given depth in cm and density in g/cm^3. Raise ValueError if either input is negative."""
    if depth_cm < 0 or density_g_cm3 < 0:
        raise ValueError("Depth and density must be non-negative.")
    return depth_cm * density_g_cm3


def _in_range(name: str, value: float, low: float, high: float) -> float:
    """Return value as a plain float, or raise ValueError if it is NaN, infinite or outside low..high."""
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} ({value}) must be a number from {low} to {high}.")
    return number


def base_features(depth_cm, observed_on, elevation_m, snow_class, latitude, longitude) -> dict:
    """Return the Base model's inputs as a dict keyed by BASE_FEATURES.

    snow_class becomes its position in SNOW_CLASSES. Raise ValueError for an unknown class or a
    value that is NaN, infinite or out of range, and TypeError if observed_on is not a plain date. Depth is not capped at 5 cm here: whether a reading
    is too shallow for a prediction is decided by the caller.
    """
    if isinstance(observed_on, datetime) or not isinstance(observed_on, date):
        raise TypeError(f"observed_on must be a date, not {type(observed_on).__name__}; use .date() on a datetime.")
    if snow_class not in SNOW_CLASSES:
        raise ValueError(f"snow_class ({snow_class!r}) not a valid value; expected {SNOW_CLASSES}.")
    return {
        "depth_cm": _in_range("depth_cm", depth_cm, 0, math.inf),
        "day_of_water_year": day_of_water_year(observed_on),
        "elevation_m": _in_range("elevation_m", elevation_m, -100, 6000),
        "snow_class": SNOW_CLASSES.index(snow_class),
        "latitude": _in_range("latitude", latitude, -90, 90),
        "longitude": _in_range("longitude", longitude, -180, 180),
    }
