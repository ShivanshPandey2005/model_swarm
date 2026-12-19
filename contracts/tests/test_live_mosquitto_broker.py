"""Live Eclipse Mosquitto broker test: spins up a real mosquitto process (not a mock, not
InMemorySwarmBus) using the repo's actual deploy/certs/*.crt and deploy/mosquitto/acl, then
drives it with the project's own PahoSwarmBus over a real mTLS socket. Skipped automatically
on a machine without a mosquitto binary (e.g. CI without Homebrew) so it never blocks the
offline unit suite; run it directly where mosquitto is installed to get a real, non-mocked
verification of mTLS + ACL enforcement.
"""

from __future__ import annotations

import shutil
import socket
import ssl
import subprocess
import time
import uuid
from pathlib import Path

import pytest
from contracts import make_envelope
from swarm_common.config import REPO_ROOT
from swarm_common.mqtt_client import MqttConfig, PahoSwarmBus

MOSQUITTO_BIN = shutil.which("mosquitto")
pytestmark = pytest.mark.skipif(
    MOSQUITTO_BIN is None,
    reason="mosquitto binary not installed on this machine; install via `brew install mosquitto` to run this live test",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def live_broker(tmp_path: Path):
    certs = REPO_ROOT / "deploy" / "certs"
    acl = REPO_ROOT / "deploy" / "mosquitto" / "acl"
    port = _free_port()
    data_dir = tmp_path / "mosq_data"
    data_dir.mkdir()
    conf = tmp_path / "mosquitto_live.conf"
    conf.write_text(
        "\n".join(
            [
                "persistence true",
                f"persistence_location {data_dir}/",
                f"listener {port}",
                f"cafile {certs / 'ca.crt'}",
                f"certfile {certs / 'broker.crt'}",
                f"keyfile {certs / 'broker.key'}",
                "require_certificate true",
                "use_identity_as_username true",
                "allow_anonymous false",
                "tls_version tlsv1.2",
                f"acl_file {acl}",
                "max_packet_size 262144",
                "",
            ]
        ),
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [MOSQUITTO_BIN, "-c", str(conf)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 5.0
        connected = False
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    connected = True
                    break
            except OSError:
                time.sleep(0.1)
        assert connected, "live mosquitto broker did not open its listener in time"
        yield port, certs
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_paho_swarm_bus_round_trip_over_live_broker(live_broker) -> None:
    port, certs = live_broker

    c1_cfg = MqttConfig(
        host="127.0.0.1",
        port=port,
        client_id="live-child1",
        role="child1",
        tls_ca=str(certs / "ca.crt"),
        tls_cert=str(certs / "child1.crt"),
        tls_key=str(certs / "child1.key"),
    )
    orch_cfg = MqttConfig(
        host="127.0.0.1",
        port=port,
        client_id="live-orchestrator",
        role="orchestrator",
        tls_ca=str(certs / "ca.crt"),
        tls_cert=str(certs / "orchestrator.crt"),
        tls_key=str(certs / "orchestrator.key"),
    )
    c1_bus = PahoSwarmBus(c1_cfg, connect_timeout_s=3.0)
    orch_bus = PahoSwarmBus(orch_cfg, connect_timeout_s=3.0)
    try:
        assert c1_bus.is_connected, c1_bus.connect_error
        assert orch_bus.is_connected, orch_bus.connect_error

        received: list[dict] = []
        orch_bus.subscribe("swarm/c1/result", lambda _t, m: received.append(m), role="orchestrator")
        time.sleep(0.3)

        env = make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="child1_perception",
            model_version="v1",
            payload={"detections": []},
            payload_schema="c1_result",
        )
        c1_bus.publish("swarm/c1/result", env, role="child1")

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not received:
            time.sleep(0.05)
        assert len(received) == 1
        assert received[0]["trace_id"] == env["trace_id"]
    finally:
        c1_bus.close()
        orch_bus.close()


def test_live_broker_rejects_cross_role_publish(live_broker) -> None:
    """child2 is not allowed to publish to swarm/c1/request; the real ACL must enforce this."""
    port, certs = live_broker

    child1_cfg = MqttConfig(
        host="127.0.0.1",
        port=port,
        client_id="live-child1-sub",
        role="child1",
        tls_ca=str(certs / "ca.crt"),
        tls_cert=str(certs / "child1.crt"),
        tls_key=str(certs / "child1.key"),
    )
    child1_bus = PahoSwarmBus(child1_cfg, connect_timeout_s=3.0)
    try:
        received: list[dict] = []
        child1_bus.subscribe("swarm/c1/request", lambda _t, m: received.append(m), role="child1")
        time.sleep(0.3)

        # Publish raw (bypassing our own BusPermissionError client-side guard) so the
        # *broker's* ACL, not our Python code, is what gets exercised here.
        import paho.mqtt.client as mqtt

        raw = mqtt.Client(
            client_id="raw-child2",
            protocol=mqtt.MQTTv311,
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        )
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cafile=str(certs / "ca.crt"))
        ctx.load_cert_chain(certfile=str(certs / "child2.crt"), keyfile=str(certs / "child2.key"))
        raw.tls_set_context(ctx)
        raw.connect("127.0.0.1", port, keepalive=10)
        raw.loop_start()
        time.sleep(0.5)
        raw.publish("swarm/c1/request", b'{"forbidden": true}', qos=1).wait_for_publish(timeout=3)
        time.sleep(1.0)
        raw.loop_stop()
        raw.disconnect()

        assert received == [], "broker ACL should have silently dropped child2's publish to swarm/c1/request"
    finally:
        child1_bus.close()
