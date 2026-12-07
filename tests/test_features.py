import pytest
from hypothesis import given, example, strategies as st
from datetime import date, timedelta
from ml.features import day_of_water_year, swe_cm


def test_day_of_water_year():
    assert day_of_water_year(date(2020, 10, 1)) == 1
    assert day_of_water_year(date(2020, 9, 30)) == 366
    assert day_of_water_year(date(2021, 9, 30)) == 365
    assert day_of_water_year(date(2020, 12, 31)) == 92
    assert day_of_water_year(date(2021, 12, 31)) == 92
    assert day_of_water_year(date(2020, 1, 1)) == 93
    assert day_of_water_year(date(2021, 1, 1)) == 93


def test_swe_cm():
    assert swe_cm(100, 0.1) == pytest.approx(10)
    assert swe_cm(50, 0.2) == pytest.approx(10)
    assert swe_cm(0, 0.5) == pytest.approx(0)
    with pytest.raises(ValueError):
        swe_cm(-20, 0.5)
    with pytest.raises(ValueError):
        swe_cm(20, -0.5)


@given(st.dates(min_value=date(1900, 1, 1), max_value=date(2100, 12, 31)))
@example(date(2010, 9, 30))
def test_day_of_water_year_hypothesis(day):
    result = day_of_water_year(day)
    tomorrow = day + timedelta(days=1)
    tomorrow_result = day_of_water_year(tomorrow)
    assert 1 <= result <= 366
    if tomorrow == date(tomorrow.year, 10, 1):
        assert tomorrow_result == 1
    else:
        assert tomorrow_result == result + 1
