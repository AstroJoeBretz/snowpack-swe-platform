"""Tests for the snowpack readings queue Lambda handler"""

import json
import logging
import math
import sys
import types
from decimal import Decimal
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from hypothesis import given, example, strategies as st

from services.ingest.handler import parse_reading, check_quality, check_sender, predict, to_dynamodb, store_reading, REQUIRED_KEYS, SCHEMA_VERSIONS
from services.ingest import handler as handler_module
from ml.formulas import pistocchi_density

EXAMPLE = Path(__file__).parent.parent / "contracts" / "sensor_reading.example.json"

@pytest.fixture
def example_reading() -> dict:
    """Return an example reading"""
    with EXAMPLE.open("r", encoding="utf-8") as f:
        data: dict = json.load(f)

    return data


#  Tests for parse_reading()
@pytest.mark.parametrize(
    "reading", [
        "abc",
        "{incorrect json}",
        "[1,2]",
        "null",
        "27",
        '"text"'
    ]
)
def test_parse_reading_invalid_body(reading):
    with pytest.raises(ValueError):
        parse_reading(reading)


def test_parse_reading_accepts_the_example(example_reading):
    result = parse_reading(json.dumps(example_reading))
    assert result == example_reading


@pytest.mark.parametrize("version", SCHEMA_VERSIONS)
def test_parse_reading_accepts_valid_versions(example_reading, version):
    result = parse_reading(json.dumps(example_reading | {"schema_version": version}))
    assert result == example_reading | {"schema_version": version}


@pytest.mark.parametrize(
    "mods",
    [
        # ({"schema_version": 2}),
        ({"sensor_id": "a"}),
        ({"depth_cm": 0}),
        ({"depth_cm": 41}),
        ({"air_temp_c": -21}),
        ({"rssi_dbm": 0}),
    ]
)
def test_parse_reading_accepts_valid_variations(example_reading, mods):
    result = parse_reading(json.dumps(example_reading | mods))
    assert result == example_reading | mods


@pytest.mark.parametrize(
    "mods",
    [
        ({"schema_version": "a"}),
        ({"schema_version": True}),
        ({"schema_version": False}),
        ({"schema_version": 50}),
        ({"sensor_id": ""}),
        ({"sensor_id": "a 2"}),
        ({"sensor_id": 123}),
        ({"sensor_id": "c"*65}),
        ({"sensor_id": "test-01\n"}),
        ({"observed_at": "2021-02-29T10:00:00Z"}),
        ({"observed_at": "21-02-28T10:00:00Z"}),
        ({"observed_at": "2021-2-28T10:00:00Z"}),
        ({"observed_at": 123}),
        ({"rssi_dbm": True}),
        ({"rssi_dbm": -10.2}),
    ]
)
def test_parse_reading_invalid_inputs(example_reading, mods):
    test_reading = example_reading | mods
    with pytest.raises(ValueError):
        parse_reading(json.dumps(test_reading))


@pytest.mark.parametrize("field", ["depth_cm", "air_temp_c", "battery_v"])
@pytest.mark.parametrize("val", ["abc", None, True, math.nan, 1e400])
def test_parse_reading_invalid_number_field(example_reading, field, val):
    with pytest.raises(ValueError):
        parse_reading(json.dumps(example_reading | {field: val}))


def test_parse_reading_extra_field(example_reading):
    result = parse_reading(json.dumps(example_reading | {"extra": 10}))
    assert result == example_reading


@pytest.mark.parametrize("field", list(REQUIRED_KEYS))
def test_parse_reading_one_field_removed(example_reading, field):
    test_reading = {k: v for k, v in example_reading.items() if k != field}
    with pytest.raises(ValueError):
        parse_reading(json.dumps(test_reading))


@given(st.text())
@example("")
@example('{"key": "value"}')
@example("[]")
def test_parse_reading_any_text(text: str):
    try:
        result = parse_reading(text)
    except ValueError:
        return
    assert isinstance(result, dict)


#  Tests for check_quality()
def test_check_quality_within_range(example_reading):
    assert check_quality(example_reading) == []


@pytest.mark.parametrize(
    "mods", [
        {"depth_cm": 0},
        {"depth_cm": 1500},
        {"air_temp_c": -60},
        {"air_temp_c": 50},
        {"battery_v": 0},
        {"battery_v": 6},
        {"rssi_dbm": -140},
        {"rssi_dbm": 0},
    ]
)
def test_check_quality_range_boundary(example_reading, mods):
    results = check_quality(example_reading | mods)
    assert results == []


@pytest.mark.parametrize(
    "mods", [
        {"depth_cm": -0.001},
        {"depth_cm": 1500.001},
        {"air_temp_c": -60.001},
        {"air_temp_c": 50.001},
        {"battery_v": -0.001},
        {"battery_v": 6.001},
        {"rssi_dbm": -141},
        {"rssi_dbm": 1},
    ]
)
def test_check_quality_outside_range(example_reading, mods):
    results = check_quality(example_reading | mods)
    assert results == list(mods.keys())


#  Tests for check_sender()
def test_check_sender(example_reading):
    with pytest.raises(ValueError):
        check_sender(json.dumps(example_reading), example_reading["sensor_id"])


#  Tests for predict()
def test_predict_valid_input(example_reading):
    preds = predict(example_reading)
    assert preds["density_g_cm3"] == pytest.approx((200 + 38 + 61) * 1e-3)
    assert preds["swe_cm"] == pytest.approx(preds["density_g_cm3"] * 42.5)


@pytest.mark.parametrize(
    "observed_at, density",
    [
        ("2013-01-23T19:00:00Z", (200 + 84 + 61) * 1e-3),
        ("2014-05-21T19:00:00Z", (200 + 202 + 61) * 1e-3),
        ("2013-10-01T19:00:00Z", (200 + 335 + 61) * 1e-3),  # October wraps to the end of the year
    ],
)
def test_predict_density_by_date(example_reading, observed_at, density):
    preds = predict(example_reading | {"observed_at": observed_at})
    assert preds["density_g_cm3"] == pytest.approx(density)


@pytest.mark.parametrize("mods", [{"depth_cm": 4.999}, {"depth_cm": 5}])
def test_predict_depth_boundary(example_reading, mods):
    preds = predict(example_reading | mods)
    if mods["depth_cm"] < 5:
        assert preds["swe_cm"] is None
        assert preds["status"] == "too_shallow"
    else:
        assert preds["swe_cm"] == pytest.approx(preds["density_g_cm3"] * mods["depth_cm"])
        assert preds["status"] == "ok"


#  Tests for to_dynamodb() and store_reading()
def client_error(code):
    return ClientError({"Error": {"Code": code, "Message": "test"}}, "PutItem")


class FakeTable:
    """Stands in for a DynamoDB table: remembers items by key and enforces the repeat rule."""

    def __init__(self, error=None):
        self.items = {}
        self.calls = []
        self.error = error

    def put_item(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        item = kwargs["Item"]
        key = (item["sensor_id"], item["observed_at"])
        if key in self.items:
            raise client_error("ConditionalCheckFailedException")
        self.items[key] = item


def has_float(value):
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(has_float(v) for v in value.values())
    if isinstance(value, list):
        return any(has_float(v) for v in value)
    return False


def test_to_dynamodb_converts_floats_exactly():
    # Decimal(0.1) would carry binary noise; Decimal(str(0.1)) is exactly 0.1
    assert to_dynamodb(0.1) == Decimal("0.1")
    assert to_dynamodb(-6.1) == Decimal("-6.1")


def test_to_dynamodb_nested_and_unchanged_values():
    result = to_dynamodb({"a": 1.5, "b": [2.5, {"c": 3.5}], "d": 7, "e": "x", "f": None, "g": True})
    assert result == {"a": Decimal("1.5"), "b": [Decimal("2.5"), {"c": Decimal("3.5")}],
                      "d": 7, "e": "x", "f": None, "g": True}
    assert type(result["d"]) is int
    assert result["g"] is True


def test_to_dynamodb_does_not_change_input():
    original = {"a": 1.5, "b": [2.5]}
    to_dynamodb(original)
    assert original == {"a": 1.5, "b": [2.5]}


@given(st.recursive(
    st.one_of(st.floats(allow_nan=False, allow_infinity=False), st.integers(), st.text(), st.none()),
    lambda children: st.lists(children) | st.dictionaries(st.text(), children),
))
def test_to_dynamodb_leaves_no_floats(value):
    assert not has_float(to_dynamodb(value))


def test_store_reading_new_reading(example_reading):
    table = FakeTable()
    assert store_reading(table, example_reading) is True
    stored = table.items[("sim-001", "2026-12-08T19:00:00Z")]
    assert stored["depth_cm"] == Decimal("42.5")


def test_store_reading_repeat_is_dropped(example_reading):
    table = FakeTable()
    assert store_reading(table, example_reading) is True
    assert store_reading(table, example_reading) is False
    assert len(table.items) == 1


@pytest.mark.parametrize("mods", [
    {"observed_at": "2026-12-08T20:00:00Z"},
    {"sensor_id": "sim-002"},
])
def test_store_reading_different_key_is_new(example_reading, mods):
    table = FakeTable()
    assert store_reading(table, example_reading) is True
    assert store_reading(table, example_reading | mods) is True
    assert len(table.items) == 2


def test_store_reading_sends_the_condition(example_reading):
    # The fake enforces repeats itself, so check the real table would be told to as well.
    table = FakeTable()
    store_reading(table, example_reading)
    assert table.calls[0]["ConditionExpression"] == "attribute_not_exists(sensor_id)"


def test_store_reading_sends_no_floats(example_reading):
    table = FakeTable()
    store_reading(table, example_reading | {"density_g_cm3": 0.299, "swe_cm": 12.7075})
    assert not has_float(table.calls[0]["Item"])


def test_store_reading_other_errors_are_raised(example_reading):
    table = FakeTable(error=client_error("ProvisionedThroughputExceededException"))
    with pytest.raises(ClientError):
        store_reading(table, example_reading)


#  Tests for handler()
@pytest.fixture
def table(monkeypatch):
    fake = FakeTable()
    monkeypatch.setattr(handler_module, "get_table", lambda: fake)
    return fake


def make_event(*bodies):
    return {"Records": [{"messageId": f"m{i}", "body": b} for i, b in enumerate(bodies)]}


def make_body(reading, **mods):
    merged = reading | mods
    return json.dumps({"topic_sensor_id": merged["sensor_id"]} | merged)


def test_handler_stores_new_reading(table, example_reading):
    response = handler_module.handler(event=make_event(make_body(example_reading)), context=None)
    assert response["batchItemFailures"] == []
    assert len(table.items) == 1
    key = (example_reading["sensor_id"], example_reading["observed_at"])
    assert table.items[key]["status"] == "ok"
    assert table.items[key]["density_g_cm3"] == Decimal("0.299")


def test_handler_stores_shallow_reading_without_swe(table, example_reading):
    body = make_body(example_reading | {"depth_cm": 2})
    response = handler_module.handler(make_event(body), None)
    assert response == {"batchItemFailures": []}
    item = next(iter(table.items.values()))
    assert item["status"] == "too_shallow"
    assert item["swe_cm"] is None


@pytest.mark.parametrize("depth", [2000, -3, 10**400])
def test_handler_stores_flagged_reading_without_prediction(table, example_reading, depth):
    # 10**400 is too big for DynamoDB, so the bad field must not be sent at all
    body = make_body(example_reading | {"depth_cm": depth})
    response = handler_module.handler(make_event(body), None)
    assert response == {"batchItemFailures": []}
    item = next(iter(table.items.values()))
    assert item["status"] == "flagged"
    assert item["problem_fields"] == ["depth_cm"]
    assert item["raw_body"] == body
    assert "depth_cm" not in item
    assert "density_g_cm3" not in item
    assert "swe_cm" not in item
    assert item["air_temp_c"] == Decimal(str(example_reading["air_temp_c"]))


def test_handler_flagged_keeps_the_other_good_fields(table, example_reading):
    body = make_body(example_reading | {"battery_v": 9})
    handler_module.handler(make_event(body), None)
    item = next(iter(table.items.values()))
    assert item["problem_fields"] == ["battery_v"]
    assert "battery_v" not in item
    assert item["depth_cm"] == Decimal(str(example_reading["depth_cm"]))


@pytest.mark.parametrize("bad_body", ["not json", "[1, 2]", json.dumps({"sensor_id": "sim-001"})])
def test_handler_reports_malformed_message_as_failed(table, bad_body):
    response = handler_module.handler(make_event(bad_body), None)
    assert response == {"batchItemFailures": [{"itemIdentifier": "m0"}]}
    assert table.items == {}


def test_handler_bad_message_does_not_fail_the_rest(table, example_reading):
    first = make_body(example_reading)
    third = make_body(example_reading | {"sensor_id": "sim-002"})
    response = handler_module.handler(make_event(first, "not json", third), None)
    assert response == {"batchItemFailures": [{"itemIdentifier": "m1"}]}
    assert len(table.items) == 2


def test_handler_repeat_is_not_a_failure(table, example_reading, caplog):
    caplog.set_level(logging.INFO, logger=handler_module.logger.name)
    body = make_body(example_reading)
    response = handler_module.handler(make_event(body, body), None)
    assert response == {"batchItemFailures": []}
    assert len(table.items) == 1
    assert "Repeat reading dropped" in caplog.text


def test_handler_repeat_across_batches_is_dropped(table, example_reading):
    body = make_body(example_reading)
    handler_module.handler(make_event(body), None)
    response = handler_module.handler(make_event(body), None)
    assert response == {"batchItemFailures": []}
    assert len(table.items) == 1


def test_handler_reports_dynamodb_error_as_failed(monkeypatch, example_reading):
    throttled = FakeTable(error=client_error("ProvisionedThroughputExceededException"))
    monkeypatch.setattr(handler_module, "get_table", lambda: throttled)
    response = handler_module.handler(make_event(make_body(example_reading)), None)
    assert response == {"batchItemFailures": [{"itemIdentifier": "m0"}]}


def test_handler_empty_batch(table):
    assert handler_module.handler({"Records": []}, None) == {"batchItemFailures": []}


def test_handler_matching_ids_is_stored(table, example_reading):
    body = make_body(example_reading)
    response = handler_module.handler(make_event(body), None)
    item = next(iter(table.items.values()))
    assert len(table.items) == 1
    assert response["batchItemFailures"] == []
    assert "topic_sensor_id" not in item.keys()


def test_handler_mismatch_fails(table, example_reading):
    body = make_body(example_reading, topic_sensor_id="sim-003")
    response = handler_module.handler(make_event(body), None)
    assert len(table.items) == 0
    assert response == {"batchItemFailures": [{"itemIdentifier": "m0"}]}


def test_handler_missing_topic_id_fails(table, example_reading):
    body = json.dumps(example_reading)
    response = handler_module.handler(make_event(body), None)
    assert len(table.items) == 0
    assert response == {"batchItemFailures": [{"itemIdentifier": "m0"}]}


def test_handler_spoof_fails_then_genuine_stored(table, example_reading):
    body_spoof = make_body(example_reading | {"topic_sensor_id": "sim-003", "depth_cm": example_reading["depth_cm"]+1})
    body_genuine = make_body(example_reading)
    response = handler_module.handler(make_event(body_spoof, body_genuine), None)
    assert len(table.items) == 1
    assert response == {"batchItemFailures": [{"itemIdentifier": "m0"}]}
    item = next(iter(table.items.values()))
    assert item["depth_cm"] == example_reading["depth_cm"]


#  Tests for get_table()
def test_get_table_uses_table_name_env_var(monkeypatch):
    seen = {}

    class FakeResource:
        def Table(self, name):
            seen["name"] = name
            return "the-table"

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(resource=lambda service: FakeResource()))
    monkeypatch.setenv("TABLE_NAME", "snowpack-readings")
    assert handler_module.get_table() == "the-table"
    assert seen["name"] == "snowpack-readings"
