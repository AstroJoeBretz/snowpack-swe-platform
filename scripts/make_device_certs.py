"""Make each sensor's private key and signing request, then save its certificate.

The sensors are the ones listed in simulator/stations.csv. Run this twice:

  1. Before `terraform apply`: writes certs/<sensor>.key (private, git-ignored) and
     infra/csr/<sensor>.csr (public, committed) for every sensor that lacks them.
  2. After `terraform apply`: writes certs/<sensor>.pem from the Terraform output.

Running it again is safe: an existing key or request is never replaced.

Run from the project root:  uv run python -m scripts.make_device_certs
"""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIONS = ROOT / "simulator" / "stations.csv"
CERTS = ROOT / "certs"
CSRS = ROOT / "infra" / "csr"
GIT_OPENSSL = Path("C:/Program Files/Git/usr/bin/openssl.exe")  # not on PowerShell's PATH


def sensor_ids() -> list[str]:
    with open(STATIONS, newline="", encoding="utf-8") as f:
        return [row["sensor_id"] for row in csv.DictReader(f)]


def find_openssl() -> str:
    program = shutil.which("openssl")
    if program:
        return program
    if GIT_OPENSSL.exists():
        return str(GIT_OPENSSL)
    sys.exit("openssl was not found. It is installed with Git for Windows.")


def make_request(openssl: str, sensor_id: str) -> str:
    """Create the key and signing request if they are missing; say what happened."""
    key = CERTS / f"{sensor_id}.key"
    csr = CSRS / f"{sensor_id}.csr"
    if csr.exists():
        # A new key would not match the certificate AWS signed for this request
        return "already made" if key.exists() else "request exists but its KEY IS MISSING"
    if not key.exists():
        subprocess.run([openssl, "ecparam", "-name", "prime256v1", "-genkey", "-noout",
                        "-out", str(key)], check=True)
    subprocess.run([openssl, "req", "-new", "-key", str(key), "-subj", f"/CN={sensor_id}",
                    "-out", str(csr)], check=True)
    return "new signing request"


def applied_certificates() -> dict:
    """Return {sensor_id: certificate} from Terraform; empty if it cannot be read."""
    result = subprocess.run(["terraform", "output", "-json", "certificates"],
                            cwd=ROOT / "infra", capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Could not read the certificates from Terraform: {result.stderr.strip()}",
              file=sys.stderr)
        return {}
    return json.loads(result.stdout)


def main() -> int:
    CERTS.mkdir(exist_ok=True)
    CSRS.mkdir(parents=True, exist_ok=True)
    openssl = find_openssl()
    ids = sensor_ids()

    requests = {sensor_id: make_request(openssl, sensor_id) for sensor_id in ids}
    certificates = applied_certificates()

    for sensor_id in ids:
        if sensor_id in certificates:
            (CERTS / f"{sensor_id}.pem").write_text(certificates[sensor_id], encoding="utf-8", newline="\n")
            certificate = "certificate saved"
        else:
            certificate = "no certificate yet (run terraform apply, then this again)"
        print(f"{sensor_id}: {requests[sensor_id]}; {certificate}")

    return 1 if any("MISSING" in text for text in requests.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
