"""Tests for simulator/source.py: where the simulated sensor values come from.

The functions expected:

    read_samples(path) -> list of dicts with keys "observed_at" (aware datetime),
                          "depth_cm" (float) and "air_temp_c" (float), in file order.
                          Rows with a blank value are skipped.

    fake_device_values(rng) -> dict with keys "battery_v" (float) and "rssi_dbm" (int),
                               drawn from the random.Random object rng.
"""

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from services.ingest.handler import check_quality
from simulator.message import build_reading
from simulator.source import fake_device_values, read_samples

SAMPLE = Path(__file__).parent.parent / "simulator" / "sample" / "sim-001.csv"
HEADER = "observed_at,depth_cm,air_temp_c\n"
MOUNTAIN = timezone(timedelta(hours=-7))


def write_csv(tmp_path: Path, *rows: str) -> Path:
    path = tmp_path / "samples.csv"
    path.write_text(HEADER + "".join(row + "\n" for row in rows), encoding="utf-8")
    return path


#  Tests for read_samples()
def test_read_samples_first_row():
    first = read_samples(SAMPLE)[0]
    assert first == {
        "observed_at": datetime(2026, 12, 8, 12, 0, tzinfo=MOUNTAIN),
        "depth_cm": 42.5,
        "air_temp_c": -6.1,
    }


def test_read_samples_types():
    for row in read_samples(SAMPLE):
        assert row["observed_at"].tzinfo is not None
        assert type(row["depth_cm"]) is float
        assert type(row["air_temp_c"]) is float


def test_read_samples_skips_the_blank_row_and_keeps_order():
    rows = read_samples(SAMPLE)
    hours = [row["observed_at"].hour for row in rows]
    assert hours == [12, 13, 14, 16, 17]  # 15:00 has no depth


@pytest.mark.parametrize("row", [
    "2026-12-08T12:00:00-07:00,,-6.1",
    "2026-12-08T12:00:00-07:00,42.5,",
    ",42.5,-6.1",
])
def test_read_samples_skips_any_blank_field(tmp_path, row):
    assert read_samples(write_csv(tmp_path, row)) == []


def test_read_samples_keeps_a_zero(tmp_path):
    # 0 is a real value (bare ground, freezing point), not a missing one
    rows = read_samples(write_csv(tmp_path, "2026-05-01T12:00:00-06:00,0,0"))
    assert [(row["depth_cm"], row["air_temp_c"]) for row in rows] == [(0.0, 0.0)]


def test_read_samples_skips_a_cut_off_line(tmp_path):
    path = write_csv(tmp_path, "2026-12-08T12:00:00-07:00,42.5",
                     "2026-12-08T13:00:00-07:00,42.5,-5.4")
    assert [row["observed_at"].hour for row in read_samples(path)] == [13]


def test_read_samples_ignores_extra_columns(tmp_path):
    # Real station files carry more columns; a blank in one of those is not a gap
    path = tmp_path / "samples.csv"
    path.write_text("station,observed_at,depth_cm,air_temp_c,note\n"
                    "Adin Mtn,2026-12-08T12:00:00-07:00,42.5,-6.1,\n", encoding="utf-8")
    assert read_samples(path) == [{
        "observed_at": datetime(2026, 12, 8, 12, 0, tzinfo=MOUNTAIN),
        "depth_cm": 42.5,
        "air_temp_c": -6.1,
    }]


def test_read_samples_header_only(tmp_path):
    assert read_samples(write_csv(tmp_path)) == []


def test_read_samples_bad_number_raises(tmp_path):
    # A blank is expected in real data; text where a number belongs means a broken file
    with pytest.raises(ValueError):
        read_samples(write_csv(tmp_path, "2026-12-08T12:00:00-07:00,deep,-6.1"))


#  Tests for fake_device_values()
def test_fake_device_values_are_plausible():
    rng = random.Random(1)
    for _ in range(500):
        values = fake_device_values(rng)
        assert set(values) == {"battery_v", "rssi_dbm"}
        assert type(values["battery_v"]) is float
        assert type(values["rssi_dbm"]) is int
        assert 3.0 <= values["battery_v"] <= 4.2  # a single lithium cell
        assert -120 <= values["rssi_dbm"] <= -50  # a cellular signal


def test_fake_device_values_repeat_with_the_same_seed():
    first = [fake_device_values(rng) for rng in [random.Random(7)] for _ in range(5)]
    second = [fake_device_values(rng) for rng in [random.Random(7)] for _ in range(5)]
    assert first == second


def test_fake_device_values_vary():
    rng = random.Random(1)
    values = [fake_device_values(rng) for _ in range(20)]
    assert len({v["battery_v"] for v in values}) > 1
    assert len({v["rssi_dbm"] for v in values}) > 1


#  The source and the message builder together
def test_every_sample_row_builds_a_clean_reading():
    rng = random.Random(1)
    rows = read_samples(SAMPLE)
    assert rows
    for row in rows:
        reading = build_reading(sensor_id="sim-001", **row, **fake_device_values(rng))
        assert check_quality(reading) == []
