"""Child 1 perception MQTT service."""

from __future__ import annotations

import os
import time
from typing import Any

from child1_perception.detector import Child1Detector
from contracts import make_envelope, utc_now_iso
from swarm_common.http_health import start_health_server
from swarm_common.mqtt_client import MqttConfig, PahoSwarmBus, SwarmBus


class Child1Service:
    """Listens on swarm/c1/request, runs detection, saves crops, publishes swarm/c1/result."""

    def __init__(self, bus: SwarmBus, detector: Child1Detector | None = None) -> None:
        self.bus = bus
        self.detector = detector or Child1Detector()
        self.bus.subscribe("swarm/c1/request", self._on_request, role="child1")

    def _on_request(self, _topic: str, msg: dict[str, Any]) -> None:
        payload = msg["payload"]
        detections, latency_ms = self.detector.detect_and_crop(
            frame_ref=payload["frame_ref"],
            trace_id=msg["trace_id"],
        )
        out_env = make_envelope(
            trace_id=msg["trace_id"],
            frame_ts=msg["frame_ts"],
            producer="child1_perception",
            model_version=self.detector.model_version,
            payload={"detections": detections, "latency_ms": latency_ms},
            payload_schema="c1_result",
        )
        self.bus.publish("swarm/c1/result", out_env, role="child1")

    def publish_health(self) -> dict[str, Any]:
        probe = self.detector.health_probe()
        payload = {
            "service": "child1_perception",
            "status": probe["status"],
            "model_version": probe["model_version"],
            "ts": utc_now_iso(),
        }
        env = make_envelope(
            trace_id="00000000-0000-4000-8000-000000000011",
            producer="child1_perception",
            model_version=self.detector.model_version,
            payload=payload,
            payload_schema="health",
        )
        self.bus.publish("swarm/health", env, role="child1")
        return payload


def main() -> None:  # pragma: no cover
    detector = Child1Detector()
    detector.health_probe()
    port = int(os.environ.get("SWARM_HEALTH_PORT", "8081"))
    start_health_server(port, detector.health_probe)
    bus = PahoSwarmBus(MqttConfig.from_env("child1-perception", "child1"))
    svc = Child1Service(bus, detector)
    try:
        while True:
            svc.publish_health()
            time.sleep(1.0)
    except KeyboardInterrupt:
        bus.close()


if __name__ == "__main__":  # pragma: no cover
    main()
