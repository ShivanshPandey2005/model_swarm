"""Child 2 catalog matching MQTT service."""

from __future__ import annotations

import os
import time
from typing import Any

from child2_matching.matcher import Child2Matcher
from contracts import make_envelope, utc_now_iso
from swarm_common.http_health import start_health_server
from swarm_common.mqtt_client import MqttConfig, PahoSwarmBus, SwarmBus


class Child2Service:
    """Listens on swarm/c2/request, matches crops via FAISS, publishes swarm/c2/result."""

    def __init__(self, bus: SwarmBus, matcher: Child2Matcher | None = None) -> None:
        self.bus = bus
        self.matcher = matcher or Child2Matcher()
        self.bus.subscribe("swarm/c2/request", self._on_request, role="child2")

    def _on_request(self, _topic: str, msg: dict[str, Any]) -> None:
        matches, latency_ms = self.matcher.match_crops(msg["payload"]["crops"])
        out_env = make_envelope(
            trace_id=msg["trace_id"],
            frame_ts=msg["frame_ts"],
            producer="child2_matching",
            model_version=self.matcher.model_version,
            payload={"matches": matches, "latency_ms": latency_ms},
            payload_schema="c2_result",
        )
        self.bus.publish("swarm/c2/result", out_env, role="child2")

    def publish_health(self) -> dict[str, Any]:
        probe = self.matcher.health_probe()
        payload = {
            "service": "child2_matching",
            "status": probe["status"],
            "model_version": probe["model_version"],
            "ts": utc_now_iso(),
        }
        env = make_envelope(
            trace_id="00000000-0000-4000-8000-000000000022",
            producer="child2_matching",
            model_version=self.matcher.model_version,
            payload=payload,
            payload_schema="health",
        )
        self.bus.publish("swarm/health", env, role="child2")
        return payload


def main() -> None:  # pragma: no cover
    matcher = Child2Matcher()
    matcher.health_probe()
    port = int(os.environ.get("SWARM_HEALTH_PORT", "8082"))
    start_health_server(port, matcher.health_probe)
    bus = PahoSwarmBus(MqttConfig.from_env("child2-matching", "child2"))
    svc = Child2Service(bus, matcher)
    try:
        while True:
            svc.publish_health()
            time.sleep(1.0)
    except KeyboardInterrupt:
        bus.close()


if __name__ == "__main__":  # pragma: no cover
    main()
