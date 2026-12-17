"""Off-device mother escalation listener running on the GPU server."""

from __future__ import annotations

import base64
import contextlib
import os
import time
from pathlib import Path
from typing import Any

from contracts import make_envelope, utc_now_iso
from mother.label import call_ollama_chat
from mother.prompts import ESCALATION_SYSTEM_PROMPT
from swarm_common.db import DatabaseUnavailableError, SwarmDatabase
from swarm_common.http_health import start_health_server
from swarm_common.mqtt_client import MqttConfig, PahoSwarmBus, SwarmBus


class MotherEscalationService:
    """Listens on swarm/escalations and enriches unknown crops for human review."""

    def __init__(
        self,
        bus: SwarmBus,
        db: SwarmDatabase,
        *,
        use_ollama: bool = False,
        model_version: str = "mother-qwen3vl-32b",
    ) -> None:
        self.bus = bus
        self.db = db
        self.use_ollama = use_ollama
        self.model_version = model_version
        self.processed_count = 0
        self.error_count = 0
        self.bus.subscribe("swarm/escalations", self._on_escalation, role="mother")

    def describe_crop(self, crop_ref: str, reason: str) -> str:
        crop_path = Path(crop_ref)
        if self.use_ollama and crop_path.exists():
            encoded = base64.b64encode(crop_path.read_bytes()).decode("ascii")
            try:
                res = call_ollama_chat(
                    prompt=f"Escalation reason: {reason}. Describe this part crop.",
                    system_prompt=ESCALATION_SYSTEM_PROMPT,
                    images_b64=[encoded],
                )
                return str(res.get("text", "")).strip() or "No description returned"
            except Exception as exc:
                return f"Mother unavailable ({exc}); queued for human review"
        return f"Queued unknown/uncertain crop ({crop_path.name or 'none'}) for operator review: {reason}"

    def _on_escalation(self, _topic: str, msg: dict[str, Any]) -> None:
        payload = msg["payload"]
        crop_refs: list[str] = payload.get("crop_refs", [])
        desc = self.describe_crop(crop_refs[0] if crop_refs else "", payload["reason"])
        try:
            self.db.enrich_escalation(
                trace_id=msg["trace_id"],
                stage=payload["stage"],
                reason=payload["reason"],
                crop_refs=crop_refs,
                trace=payload.get("trace", {}),
                mother_description=desc,
            )
            self.processed_count += 1
        except DatabaseUnavailableError:
            self.error_count += 1

    def health_status(self) -> dict[str, Any]:
        return {
            "service": "mother",
            "status": "ok",
            "model_version": self.model_version,
            "use_ollama": self.use_ollama,
            "processed_count": self.processed_count,
            "error_count": self.error_count,
            "ts": utc_now_iso(),
        }

    def publish_health(self) -> dict[str, Any]:
        health = self.health_status()
        env = make_envelope(
            trace_id="00000000-0000-4000-8000-000000000001",
            producer="mother",
            model_version=self.model_version,
            payload={
                "service": "mother",
                "status": health["status"],
                "model_version": self.model_version,
                "ts": health["ts"],
            },
            payload_schema="health",
        )
        self.bus.publish("swarm/health", env, role="mother")
        return health


def main() -> None:  # pragma: no cover
    use_ollama = os.environ.get("SWARM_MOTHER_USE_OLLAMA", "1") != "0"
    bus = PahoSwarmBus(MqttConfig.from_env("mother-service", "mother"))
    db = SwarmDatabase()
    svc = MotherEscalationService(bus, db, use_ollama=use_ollama)
    port = int(os.environ.get("SWARM_HEALTH_PORT", "8084"))
    server = start_health_server(port, svc.health_status)
    try:
        while True:
            svc.publish_health()
            time.sleep(1.0)
    except KeyboardInterrupt:
        with contextlib.suppress(Exception):
            server.shutdown()
        bus.close()


if __name__ == "__main__":  # pragma: no cover
    main()
