from datetime import date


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
