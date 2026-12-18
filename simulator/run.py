import argparse
import json
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from simulator.message import build_reading
from simulator.source import fake_device_values, read_samples
from simulator.device import Device

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "simulator" / "sample"


def make_messages(sensor_id, samples, rng) -> list[str]:
    """Construct device messages from sensor_id, samples, and random number generator.

    Returns messages as list of str.
    """
    results = []
    for row in samples:
        reading = build_reading(sensor_id=sensor_id, **row, **fake_device_values(rng))
        results.append(json.dumps(reading))
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run simulated sensor device.")

    parser.add_argument("--sensor", type=str, default="sim-001", help="Sensor ID")
    parser.add_argument("--sample", type=Path, help="CSV to replay (default: the sensor's sample file)")

    args = parser.parse_args(argv)
    if args.sample is None:
        args.sample = SAMPLE_DIR / f"{args.sensor}.csv"
    return args


def get_endpoint() -> str:
    """Read the IoT endpoint from the applied Terraform stack."""
    response = subprocess.run(
        ["terraform", "output", "-raw", "endpoint_address"],
        cwd=ROOT / "infra",
        capture_output=True,
        text=True,
        check=True
    )
    return response.stdout.strip()


def main(argv: Sequence[str] | None = None) -> int:
    """Publish one sensor's sample rows. Return 0 only if every message was acknowledged."""
    args = parse_args(argv)

    samples = read_samples(args.sample)
    messages = make_messages(args.sensor, samples, random.Random(1))
    endpoint = get_endpoint()

    failures_count = 0
    with Device(endpoint, args.sensor) as device:
        if not device.accepted:
            print(f"AWS did not accept the connection for {args.sensor}.", file=sys.stderr)
            return 1
        for message in messages:
            observed_at = json.loads(message)["observed_at"]
            if device.publish(args.sensor, message):
                print(f"Published {args.sensor} {observed_at}")
            else:
                print(f"FAILED    {args.sensor} {observed_at}", file=sys.stderr)
                failures_count += 1
            time.sleep(1)

    print(f"{len(messages) - failures_count} of {len(messages)} messages published.")
    return 1 if failures_count else 0


if __name__ == "__main__":
    sys.exit(main())
