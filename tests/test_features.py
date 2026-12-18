import pytest
from hypothesis import given, example, strategies as st
from datetime import date, timedelta
from ml.features import day_of_water_year, pistocchi_day, swe_cm


def test_day_of_water_year():
    assert day_of_water_year(date(2020, 10, 1)) == 1
    assert day_of_water_year(date(2020, 9, 30)) == 366
    assert day_of_water_year(date(2021, 9, 30)) == 365
    assert day_of_water_year(date(2020, 12, 31)) == 92
    assert day_of_water_year(date(2021, 12, 31)) == 92
    assert day_of_water_year(date(2020, 1, 1)) == 93
    assert day_of_water_year(date(2021, 1, 1)) == 93


@pytest.mark.parametrize(
        "date_str, p_day",
        [
            ("2006-11-16", 16),
            ("2013-01-23", 84),
            ("2010-03-22", 142),
            ("2014-05-21", 202),
            ("2011-03-09", 129),
            # October wraps to the end of the Pistocchi year
            ("2013-10-01", 335),
            ("2006-10-31", 365),
            ("2012-10-31", 366),  # leap year (Feb 2012)
            # boundary: Oct 31 is the last day, Nov 1 starts again at 1
            ("2025-10-31", 365),
            ("2025-11-01", 1),
        ]
)
def test_pistocchi_day(date_str, p_day):
    dt_date = date.fromisoformat(date_str)
    assert pistocchi_day(dt_date) == p_day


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
