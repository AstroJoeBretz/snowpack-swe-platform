import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parent.parent
CERTS = ROOT / "certs"
TIMEOUT = 10  # seconds to wait for AWS to answer


class Device:
    """One MQTT connection that uses the sensor's certificate."""

    def __init__(self, endpoint: str, client_id: str, cert_name: str | None = None):
        cert_name = cert_name or client_id  # which certificate files to present
        self.accepted = False
        self.answered = threading.Event()  # set on a connect reply or a disconnect
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id,
                                  reconnect_on_failure=False)
        self.client.tls_set(ca_certs=str(CERTS / "AmazonRootCA1.pem"),
                            certfile=str(CERTS / f"{cert_name}.pem"),
                            keyfile=str(CERTS / f"{cert_name}.key"))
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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
