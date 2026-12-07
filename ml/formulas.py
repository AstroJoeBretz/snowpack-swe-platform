import math

# Sturm et al. (2010) coefficients (rho_max, rho_0, k1, k2) in g/cm^3,
# from Table 4 of Sturm et al. (2010).
sturm_table = {
    "Alpine": (0.5975, 0.2237, 0.0012, 0.0038),
    "Maritime": (0.5979, 0.2578, 0.0010, 0.0038),
    "Prairie": (0.5940, 0.2332, 0.0016, 0.0031),
    "Tundra": (0.3630, 0.2425, 0.0029, 0.0049),
    "Taiga": (0.2170, 0.2170, 0.0000, 0.0000),
}

# Jonas et al. (2009) coefficients (b, a) in kg/m^3, from Table C1 of Alabi et al. (2026).
# Each month lists three elevation bands: below 1400 m, 1400 to below 2000 m, 2000 m and up.
# None means no coefficients were published for that month and band.
# March, middle band: the paper prints b = 218, but the authors' code uses 281. We follow the code and the published Jonas result.
jonas_table = {
    1: ((235, 31), (208, 47), (206, 52)),
    2: ((279, 9), (218, 52), (217, 46)),
    3: ((333, 3), (281, 31), (272, 26)),
    4: ((347, 25), (354, 15), (331, 9)),
    5: ((413, 19), (409, 29), (378, 21)),
    6: (None, None, (452, 8)),
    7: (None, None, (470, 15)),
    8: (None, None, None),
    9: (None, None, None),
    10: (None, None, None),
    11: ((149, 37), (183, 35), (206, 47)),
    12: ((201, 26), (190, 47), (203, 52)),
}


def pistocchi_density(pistocchi_doy: int) -> float:
    """Return snow density in g/cm^3 based on Pistocchi et al. (2016) model, given Pistocchi day of water year."""
    if not (1 <= pistocchi_doy <= 366):
        raise ValueError("Day of water year must be between 1 and 366.")
    return (200 + 1 * (pistocchi_doy + 61)) * 1e-3  # Convert from kg/m^3 to g/cm^3


def sturm_density(depth_cm: float, sturm_doy: int, snow_class: str) -> float:
    """Return snow density in g/cm^3 based on Sturm et al. (2010) model, given depth in cm, Sturm day of water year, and snow class."""
    if depth_cm < 0:
        raise ValueError("Depth must be non-negative.")
    if math.isnan(sturm_doy):
        return math.nan
    if snow_class == "Ephemeral":
        return math.nan
    if not (-92 <= sturm_doy <= 182):
        raise ValueError("Day of water year must be between -92 and 182.")
    if snow_class not in ["Alpine", "Maritime", "Prairie", "Tundra", "Taiga"]:
        raise ValueError("Snow class must be one of: Alpine, Maritime, Prairie, Tundra, Taiga.")
    
    rho_max, rho_0, k1, k2 = sturm_table[snow_class]
    return (rho_max - rho_0) * (1 - math.exp(-k1 * depth_cm - k2 * sturm_doy)) + rho_0


def jonas_density(depth_cm: float, month: int, elevation_m: float) -> float:
    """Return snow density in g/cm^3 based on Jonas et al. (2009) model, given depth in cm, month, and elevation in meters."""
    if depth_cm < 0:
        raise ValueError("Depth must be non-negative.")
    if not (1 <= month <= 12):
        raise ValueError("Month must be between 1 and 12.")
    if elevation_m < 0:
        raise ValueError("Elevation must be non-negative.")
    below, within, above = jonas_table[month]
    if elevation_m < 1400:
        b, a = below or (math.nan, math.nan)
    elif 1400 <= elevation_m < 2000:
        b, a = within or (math.nan, math.nan)
    else:
        b, a = above or (math.nan, math.nan)
    return (a * depth_cm * 1e-2 + b) * 1e-3  # Convert cm to m then kg/m^3 to g/cm^3