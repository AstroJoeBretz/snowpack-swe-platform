"""Tests for the older density formulas.

Expected values are worked by hand from Appendix C of Alabi et al. (2026).
All densities are in g/cm^3. A formula that does not apply returns nan.
"""

import math

import pytest

from ml.formulas import jonas_density, pistocchi_density, sturm_density


@pytest.mark.parametrize(
    "pistocchi_doy, expected",
    [
        (1, 0.262),  # November 1: 200 + (1 + 61) = 262 kg/m^3
        (93, 0.354),
        (182, 0.443),
    ],
)
def test_pistocchi_density(pistocchi_doy, expected):
    assert pistocchi_density(pistocchi_doy) == pytest.approx(expected)


@pytest.mark.parametrize(
    "snow_class, expected",
    [
        ("Alpine", 0.370779),
        ("Maritime", 0.387452),
        ("Prairie", 0.368499),
        ("Tundra", 0.307762),
        ("Taiga", 0.217),
    ],
)
def test_sturm_density_for_each_class(snow_class, expected):
    result = sturm_density(100, 100, snow_class)
    assert result == pytest.approx(expected, abs=1e-6)


def test_sturm_density_before_january():
    # Sturm's day count is negative from October to December (December 1 is -31).
    result = sturm_density(50, -31, "Maritime")
    assert result == pytest.approx(0.233942, abs=1e-6)


@pytest.mark.parametrize("depth_cm, sturm_doy", [(10, -92), (100, 1), (300, 181)])
def test_sturm_density_taiga_is_constant(depth_cm, sturm_doy):
    assert sturm_density(depth_cm, sturm_doy, "Taiga") == pytest.approx(0.217)


def test_sturm_density_very_deep_snow_reaches_maximum():
    assert sturm_density(100_000, 1, "Alpine") == pytest.approx(0.5975)


def test_sturm_density_is_nan_without_a_class_formula():
    assert math.isnan(sturm_density(100, 100, "Ephemeral"))


def test_sturm_density_is_nan_without_a_day():
    # The data has no Sturm day from July to September.
    assert math.isnan(sturm_density(100, math.nan, "Alpine"))


@pytest.mark.parametrize(
    "depth_cm, month, elevation_m, expected",
    [
        # density = a * depth in meters + b
        (100, 1, 1000, 0.266),  # 31 * 1.0 + 235
        (200, 3, 1500, 0.343),  # 31 * 2.0 + 281
        (50, 11, 2500, 0.2295),  # 47 * 0.5 + 206
        (100, 6, 2500, 0.460),  # 8 * 1.0 + 452
    ],
)
def test_jonas_density(depth_cm, month, elevation_m, expected):
    result = jonas_density(depth_cm, month, elevation_m)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "elevation_m, expected",
    [
        (1399.9, 0.266),
        (1400, 0.255),
        (1999.9, 0.255),
        (2000, 0.258),
    ],
)
def test_jonas_density_elevation_boundaries(elevation_m, expected):
    assert jonas_density(100, 1, elevation_m) == pytest.approx(expected)


@pytest.mark.parametrize("month, elevation_m", [(6, 1000), (7, 1500), (8, 2500), (10, 1000)])
def test_jonas_density_is_nan_without_coefficients(month, elevation_m):
    assert math.isnan(jonas_density(100, month, elevation_m))


def test_formulas_reject_impossible_inputs():
    with pytest.raises(ValueError):
        pistocchi_density(0)
    with pytest.raises(ValueError):
        sturm_density(-1, 100, "Alpine")
    with pytest.raises(ValueError):
        sturm_density(100, 100, "Swamp")
    with pytest.raises(ValueError):
        jonas_density(-1, 1, 1000)
    with pytest.raises(ValueError):
        jonas_density(100, 13, 1000)
