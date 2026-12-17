"""Child 3 reasoning and tool-proposal MQTT service."""

from __future__ import annotations

import os
import time
from typing import Any

from child3_action.reasoner import Child3Reasoner
from contracts import make_envelope, utc_now_iso
from swarm_common.db import SwarmDatabase
from swarm_common.http_health import start_health_server
from swarm_common.mqtt_client import MqttConfig, PahoSwarmBus, SwarmBus


class Child3Service:
    """Listens on swarm/c3/request, inspects DB tools, proposes decision JSON."""

    def __init__(self, bus: SwarmBus, reasoner: Child3Reasoner) -> None:
        self.bus = bus
        self.reasoner = reasoner
        self.bus.subscribe("swarm/c3/request", self._on_request, role="child3")

    def _on_request(self, _topic: str, msg: dict[str, Any]) -> None:
        payload = msg["payload"]
        decision, latency_ms = self.reasoner.decide(
            matches=payload["matches"],
            scene_context=payload["scene_context"],
        )
        out_env = make_envelope(
            trace_id=msg["trace_id"],
            frame_ts=msg["frame_ts"],
            producer="child3_action",
            model_version=self.reasoner.model_version,
            payload={"decision": decision, "latency_ms": latency_ms},
            payload_schema="c3_result",
        )
        self.bus.publish("swarm/c3/result", out_env, role="child3")

    def publish_health(self) -> dict[str, Any]:
        probe = self.reasoner.health_probe()
        payload = {
            "service": "child3_action",
            "status": probe["status"],
            "model_version": probe["model_version"],
            "ts": utc_now_iso(),
        }
        env = make_envelope(
            trace_id="00000000-0000-4000-8000-000000000033",
            producer="child3_action",
            model_version=self.reasoner.model_version,
            payload=payload,
            payload_schema="health",
        )
        self.bus.publish("swarm/health", env, role="child3")
        return payload


def main() -> None:  # pragma: no cover
    db = SwarmDatabase()
    reasoner = Child3Reasoner(db)
    reasoner.health_probe()
    port = int(os.environ.get("SWARM_HEALTH_PORT", "8083"))
    start_health_server(port, reasoner.health_probe)
    bus = PahoSwarmBus(MqttConfig.from_env("child3-action", "child3"))
    svc = Child3Service(bus, reasoner)
    try:
        while True:
            svc.publish_health()
            time.sleep(1.0)
    except KeyboardInterrupt:
        bus.close()


if __name__ == "__main__":  # pragma: no cover
    main()
