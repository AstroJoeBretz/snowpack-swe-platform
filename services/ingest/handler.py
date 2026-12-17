import json
import logging
import os
import re
import math
from datetime import datetime
from decimal import Decimal

from botocore.exceptions import ClientError

from ml import formulas, features

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# Required keys in sensor reading
REQUIRED_KEYS = {
    "schema_version",
    "sensor_id",
    "observed_at",
    "depth_cm",
    "air_temp_c",
    "battery_v",
    "rssi_dbm"
    }
# Supported schema_version values
SCHEMA_VERSIONS = [1]
# Supported sensor_id pattern
SENSOR_ID_PATTERN = r"[A-Za-z0-9-]{1,64}"
# Standard UTC date format pattern
DATE_PATTERN = "%Y-%m-%dT%H:%M:%SZ"


def is_finite_number(val):
    is_finite_int = (
        isinstance(val, int)
        and not isinstance(val, bool)
    )
    is_finite_float = (
        isinstance(val, float)
        and math.isfinite(val)
    )
    return is_finite_int or is_finite_float


def parse_reading(body) -> dict:
    """Convert json string into dict."""
    try:
        contents = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError("Failed to load content.") from exc
    if not isinstance(contents, dict):
        raise ValueError(f"dict type expected; {type(contents)} type was passed.")
    missing_keys = REQUIRED_KEYS - contents.keys()
    if missing_keys:
        raise ValueError(f"Missing required keys: {sorted(missing_keys)}.")

    version = contents["schema_version"]
    if type(version) is not int:
        raise ValueError(f"schema_version must be int, not {type(version)}.")
    if version not in SCHEMA_VERSIONS:
        raise ValueError(f"schema_version ({version}) is not supported: ({SCHEMA_VERSIONS}).")

    sensor_id = contents["sensor_id"]
    if not isinstance(sensor_id, str):
        raise ValueError(f"sensor_id must be str, not {type(sensor_id)}.")
    if not re.fullmatch(SENSOR_ID_PATTERN, sensor_id):
        raise ValueError(f"sensor_id ({sensor_id}) is not supported.")

    observed_at = contents["observed_at"]
    if not isinstance(observed_at, str):
        raise ValueError(f"observed_at must be a str, not {type(observed_at)}.")
    if not datetime.strptime(observed_at, DATE_PATTERN).strftime(DATE_PATTERN) == observed_at:
        raise ValueError(f"observed_at in incorrect format. Expected 'YYYY-MM-DDTHH:MM:SSZ', but got '{contents['observed_at']}'.")

    depth = contents["depth_cm"]
    if not is_finite_number(depth):
        raise ValueError(f"depth_cm must be a finite number, not {depth}.")

    air_temp = contents["air_temp_c"]
    if not is_finite_number(air_temp):
        raise ValueError(f"air_temp_c must be a finite number, not {air_temp}.")

    battery_v = contents["battery_v"]
    if not is_finite_number(battery_v):
        raise ValueError(f"battery_v must be a finite number, not {battery_v}.")

    rssi_dbm = contents["rssi_dbm"]
    if not type(rssi_dbm) is int:
        raise ValueError(f"rssi_dbm must be an int, not {rssi_dbm}.")

    return {k: contents[k] for k in REQUIRED_KEYS}


def check_quality(reading: dict) -> list:
    """Checks ranges of reading values, returns list of problems (empty means fine)"""
    problems = []
    if reading["depth_cm"] < 0 or reading["depth_cm"] > 1500:
        problems.append("depth_cm")
    if reading["air_temp_c"] < -60 or reading["air_temp_c"] > 50:
        problems.append("air_temp_c")
    if reading["battery_v"] < 0 or reading["battery_v"] > 6:
        problems.append("battery_v")
    if reading["rssi_dbm"] < -140 or reading["rssi_dbm"] > 0:
        problems.append("rssi_dbm")
    return problems


def check_sender(body: str, sensor_id: str) -> None:
    """Checks if the reading was sent to the iot topic which matches its sensor_id"""
    contents = json.loads(body)
    if contents.get("topic_sensor_id") != sensor_id:
        raise ValueError(f"Mismatched sensor_id: {sensor_id} and topic_sensor_id: {contents.get("topic_sensor_id")}")


def predict(reading: dict) -> dict:
    """Return density and SWE from checked reading."""
    observed_date = datetime.strptime(reading["observed_at"], DATE_PATTERN).date()
    pistocchi_dowy = features.pistocchi_day(observed_date)
    depth_cm = reading["depth_cm"]
    density = formulas.pistocchi_density(pistocchi_dowy)
    if depth_cm < 5:
        return {
            "density_g_cm3": density,
            "swe_cm": None,
            "status": "too_shallow"
        }
    else:
        return {
            "density_g_cm3": density,
            "swe_cm": features.swe_cm(depth_cm, density),
            "status": "ok"
        }


def to_dynamodb(value):
    """Return a copy of value with every float replaced by Decimal(str(float)), as DynamoDB requires.

    Works through nested dicts and lists. Ints, bools, strings and None are unchanged.
    """
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: to_dynamodb(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_dynamodb(v) for v in value]
    return value


def store_reading(table, item: dict) -> bool:
    """Write item to the DynamoDB table. Return True if it is new, False if a reading
    with the same sensor_id and observed_at is already stored (a repeat, not an error).

    Any other DynamoDB error is raised so the message is retried.
    """
    try:
        table.put_item(
            Item=to_dynamodb(item),
            ConditionExpression="attribute_not_exists(sensor_id)",
        )
    except ClientError as err:
        if err.response["Error"]["Code"] == "ConditionalCheckFailedException":
            return False
        raise
    return True


def process_record(body: str, table) -> bool:
    """Parse, check, predict and store one message body.

    Return True if the reading is new, False if it repeats one already stored.
    Raise ValueError for a malformed reading, ClientError for a DynamoDB failure.

    The stored item has status "ok" or "too_shallow" (with a prediction), or "flagged"
    (no prediction; the out-of-range fields are dropped and the raw body is kept as a string).
    """
    reading = parse_reading(body)
    check_sender(body, reading["sensor_id"])
    problem_fields = check_quality(reading)
    if not problem_fields:
        item = reading | predict(reading)
    else:
        good_fields = {k: v for k, v in reading.items() if k not in problem_fields}
        item = good_fields | {
            "status": "flagged",
            "problem_fields": problem_fields,
            "raw_body": body,
        }
    is_new = store_reading(table, item)
    if not is_new:
        logger.info("Repeat reading dropped: %s at %s", item["sensor_id"], item["observed_at"])
    return is_new


def get_table():
    """Return the readings table named by the TABLE_NAME environment variable."""
    import boto3

    return boto3.resource("dynamodb").Table(os.environ["TABLE_NAME"])


def handler(event, context):
    """Process each SQS record; return the messageIds that failed so only those are retried."""
    table = get_table()
    failures = []
    for record in event["Records"]:
        try:
            process_record(record["body"], table)
        except Exception:
            logger.exception("Failed to process message %s", record["messageId"])
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}
