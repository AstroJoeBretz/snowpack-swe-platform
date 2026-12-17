"""Check that a sensor's certificate can do what it is allowed to, and nothing else.

Four cases, run against the real AWS account:
  1. The sensor publishes to its own topic       -> the reading reaches DynamoDB.
  2. It publishes to another sensor's topic      -> refused, nothing reaches DynamoDB.
  3. It connects with another sensor's client ID -> refused.
  4. It publishes to its own topic but claims to be another sensor, forging the
     topic_sensor_id field too -> the Lambda rejects it, nothing reaches DynamoDB.

Needs certs/<sensor>.pem, certs/<sensor>.key, certs/AmazonRootCA1.pem, a signed-in AWS CLI
and an applied Terraform stack. Case 1 writes one test item and deletes it again.
The message rejected in case 4 is retried and ends up in the dead-letter queue
after about 15 minutes.

Run:  uv run python scripts/check_device_policy.py
"""

import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parent.parent
CERTS = ROOT / "certs"
TABLE = "snowpack-readings"
LOG_GROUP = "/aws/lambda/snowpack-ingest"
SENSOR = "sim-001"
OTHER_SENSOR = "sim-002"
TIMEOUT = 10  # seconds to wait for AWS to answer
ARRIVAL_WAIT = 30  # seconds to wait for a reading to reach DynamoDB


def run(*args: str) -> str:
    """Run a command and return its output, stopping the script if it fails."""
    program = shutil.which(args[0])
    if program is None:
        sys.exit(f"{args[0]} is not on the PATH")
    result = subprocess.run([program, *args[1:]], capture_output=True, text=True, cwd=ROOT / "infra")
    if result.returncode != 0:
        sys.exit(f"{args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def item_key(observed_at: str, sensor_id: str = SENSOR) -> str:
    return json.dumps({"sensor_id": {"S": sensor_id}, "observed_at": {"S": observed_at}})


def item_exists(observed_at: str, sensor_id: str = SENSOR) -> bool:
    output = run("aws", "dynamodb", "get-item", "--table-name", TABLE,
                 "--key", item_key(observed_at, sensor_id), "--consistent-read", "--output", "json")
    return bool(output) and "Item" in json.loads(output)


def wait_for_item(observed_at: str) -> bool:
    deadline = time.monotonic() + ARRIVAL_WAIT
    while time.monotonic() < deadline:
        if item_exists(observed_at):
            return True
        time.sleep(2)
    return False


def wait_for_log(text: str, since: datetime) -> bool:
    """Return True once the ingest Lambda has logged text after the given time."""
    deadline = time.monotonic() + ARRIVAL_WAIT
    while time.monotonic() < deadline:
        output = run("aws", "logs", "filter-log-events", "--log-group-name", LOG_GROUP,
                     "--start-time", str(int(since.timestamp() * 1000)),
                     "--filter-pattern", f'"{text}"', "--output", "json")
        if json.loads(output).get("events"):
            return True
        time.sleep(3)
    return False


def reading(observed_at: str, sensor_id: str = SENSOR, **extra) -> str:
    example = json.loads((ROOT / "contracts" / "sensor_reading.example.json").read_text(encoding="utf-8"))
    return json.dumps(example | {"sensor_id": sensor_id, "observed_at": observed_at} | extra)


class Device:
    """One MQTT connection that uses the sensor's certificate."""

    def __init__(self, endpoint: str, client_id: str):
        self.accepted = False
        self.answered = threading.Event()  # set on a connect reply or a disconnect
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id,
                                  reconnect_on_failure=False)
        self.client.tls_set(ca_certs=str(CERTS / "AmazonRootCA1.pem"),
                            certfile=str(CERTS / f"{SENSOR}.pem"),
                            keyfile=str(CERTS / f"{SENSOR}.key"))
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = lambda *args: self.answered.set()
        self.client.connect(endpoint, 8883)
        self.client.loop_start()
        self.answered.wait(TIMEOUT)

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        self.accepted = not reason_code.is_failure
        self.answered.set()

    def publish(self, sensor_id: str, payload: str) -> bool:
        """Publish and return True only if AWS acknowledged the message (QoS 1)."""
        info = self.client.publish(f"snowpack/sensors/{sensor_id}/readings", payload, qos=1)
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            if info.is_published():
                return True
            if not self.client.is_connected():
                return False  # AWS IoT drops a client that publishes where it may not
            time.sleep(0.1)
        return False

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()


def report(passed: bool, text: str) -> bool:
    print(f"{'PASS' if passed else 'FAIL'}  {text}")
    return passed


def main() -> int:
    endpoint = run("terraform", "output", "-raw", "endpoint_address")
    start = datetime.now(timezone.utc).replace(microsecond=0)
    own_time = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    other_time = (start + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    results = []

    device = Device(endpoint, SENSOR)
    acknowledged = device.accepted and device.publish(SENSOR, reading(own_time))
    device.close()
    arrived = acknowledged and wait_for_item(own_time)
    results.append(report(arrived, f"own topic: acknowledged={acknowledged}, stored={arrived}"))
    if arrived:
        run("aws", "dynamodb", "delete-item", "--table-name", TABLE, "--key", item_key(own_time))

    device = Device(endpoint, SENSOR)
    connected = device.accepted
    acknowledged = connected and device.publish(OTHER_SENSOR, reading(other_time))
    device.close()
    time.sleep(ARRIVAL_WAIT / 2)  # give a wrongly accepted message time to arrive
    stored = item_exists(other_time)
    results.append(report(connected and not acknowledged and not stored,
                          f"{OTHER_SENSOR}'s topic: connected={connected}, "
                          f"acknowledged={acknowledged}, stored={stored}"))

    device = Device(endpoint, OTHER_SENSOR)
    accepted = device.accepted
    device.close()
    results.append(report(not accepted, f"client ID {OTHER_SENSOR}: accepted={accepted}"))

    spoof_start = datetime.now(timezone.utc)
    spoof_time = (start + timedelta(seconds=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    forged = reading(spoof_time, OTHER_SENSOR, topic_sensor_id=OTHER_SENSOR)
    device = Device(endpoint, SENSOR)
    acknowledged = device.accepted and device.publish(SENSOR, forged)
    device.close()
    # The log line shows the message got to the Lambda and that the rule's value
    # (the real topic) replaced the forged one.
    rejected = acknowledged and wait_for_log(
        f"Mismatched sensor_id: {OTHER_SENSOR} and topic_sensor_id: {SENSOR}", spoof_start)
    stored = item_exists(spoof_time, OTHER_SENSOR)
    results.append(report(rejected and not stored,
                          f"forged {OTHER_SENSOR} on own topic: acknowledged={acknowledged}, "
                          f"rejected={rejected}, stored={stored}"))
    if stored:
        run("aws", "dynamodb", "delete-item", "--table-name", TABLE,
            "--key", item_key(spoof_time, OTHER_SENSOR))

    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
