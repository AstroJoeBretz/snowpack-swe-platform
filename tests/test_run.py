"""Tests for simulator/run.py: turning sample rows into the messages a device sends.

make_messages(sensor_id, samples, rng) -> list of JSON strings, one per sample, in order.
"""

import json
import random
from datetime import datetime, timezone

import pytest

from services.ingest.handler import check_quality, parse_reading
from simulator import run
from simulator.run import make_messages, parse_args
from simulator.source import read_samples

SAMPLE_FILE = "simulator/sample/sim-001.csv"


def sample(hour=12, depth=50.0, temp=-3.0):
    return {"observed_at": datetime(2026, 12, 8, hour, tzinfo=timezone.utc),
            "depth_cm": depth, "air_temp_c": temp}


@pytest.fixture
def samples():
    return [sample(12, 50.0, -3.0), sample(13, 51.0, -2.5), sample(14, 52.5, -2.0)]


def test_one_message_per_sample(samples):
    assert len(make_messages("sim-001", samples, random.Random(1))) == 3


def test_no_samples_gives_no_messages():
    assert make_messages("sim-001", [], random.Random(1)) == []


def test_messages_are_json_strings(samples):
    for message in make_messages("sim-001", samples, random.Random(1)):
        assert isinstance(message, str)
        assert isinstance(json.loads(message), dict)


def test_every_message_passes_the_ingest_parser(samples):
    for message in make_messages("sim-001", samples, random.Random(1)):
        assert parse_reading(message)["sensor_id"] == "sim-001"


def test_sensor_id_is_the_one_passed_in(samples):
    messages = make_messages("sim-007", samples, random.Random(1))
    assert all(json.loads(m)["sensor_id"] == "sim-007" for m in messages)


def test_messages_keep_the_sample_order_and_values(samples):
    bodies = [json.loads(m) for m in make_messages("sim-001", samples, random.Random(1))]
    assert [b["observed_at"] for b in bodies] == [
        "2026-12-08T12:00:00Z", "2026-12-08T13:00:00Z", "2026-12-08T14:00:00Z"]
    assert [b["depth_cm"] for b in bodies] == [50.0, 51.0, 52.5]
    assert [b["air_temp_c"] for b in bodies] == [-3.0, -2.5, -2.0]


def test_same_seed_gives_identical_messages(samples):
    assert (make_messages("sim-001", samples, random.Random(42))
            == make_messages("sim-001", samples, random.Random(42)))


def test_different_seed_changes_the_device_values(samples):
    first = make_messages("sim-001", samples, random.Random(1))
    second = make_messages("sim-001", samples, random.Random(2))
    assert first != second


def test_each_message_draws_its_own_device_values():
    # One draw per row: the random generator must advance between messages.
    bodies = [json.loads(m) for m in
              make_messages("sim-001", [sample(h) for h in range(10, 20)], random.Random(1))]
    assert len({(b["battery_v"], b["rssi_dbm"]) for b in bodies}) > 1


def test_messages_do_not_contain_topic_sensor_id(samples):
    # The IoT rule adds it; a device must not send it.
    for message in make_messages("sim-001", samples, random.Random(1)):
        assert "topic_sensor_id" not in json.loads(message)


def test_the_input_samples_are_not_changed(samples):
    before = [dict(s) for s in samples]
    make_messages("sim-001", samples, random.Random(1))
    assert samples == before


def test_out_of_range_depth_is_still_sent_so_the_lambda_can_flag_it():
    (message,) = make_messages("sim-001", [sample(depth=2000.0)], random.Random(1))
    body = json.loads(message)
    assert body["depth_cm"] == 2000.0
    assert "depth_cm" in check_quality(parse_reading(message))


def test_the_sample_file_makes_clean_messages():
    samples = read_samples(SAMPLE_FILE)
    messages = make_messages("sim-001", samples, random.Random(1))
    assert len(messages) == 5  # six rows, one with a blank depth
    for message in messages:
        assert check_quality(parse_reading(message)) == []


def test_default_sample_follows_the_sensor():
    assert parse_args([]).sample.name == "sim-001.csv"
    assert parse_args(["--sensor", "sim-002"]).sample.name == "sim-002.csv"
    assert parse_args(["--sample", "other.csv"]).sample.name == "other.csv"


class FakeDevice:
    """Stands in for the MQTT connection; publish returns the scripted answers."""

    def __init__(self, accepted=True, answers=()):
        self.accepted = accepted
        self.answers = list(answers)
        self.sent = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def publish(self, sensor_id, payload):
        self.sent.append((sensor_id, payload))
        return self.answers.pop(0) if self.answers else True


def run_main(monkeypatch, device):
    monkeypatch.setattr(run, "Device", lambda endpoint, client_id: device)
    monkeypatch.setattr(run, "get_endpoint", lambda: "example.invalid")
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    return run.main([])


def test_main_publishes_every_message_and_returns_0(monkeypatch):
    device = FakeDevice()
    assert run_main(monkeypatch, device) == 0
    assert len(device.sent) == 5
    assert all(sensor_id == "sim-001" for sensor_id, _ in device.sent)
    assert device.closed


@pytest.mark.parametrize("failed", [0, 4])
def test_main_returns_1_if_any_publish_fails(monkeypatch, failed):
    device = FakeDevice(answers=[i != failed for i in range(5)])
    assert run_main(monkeypatch, device) == 1
    assert len(device.sent) == 5  # one failure does not stop the rest


def test_main_stops_if_the_connection_is_refused(monkeypatch):
    device = FakeDevice(accepted=False)
    assert run_main(monkeypatch, device) == 1
    assert device.sent == []
    assert device.closed
