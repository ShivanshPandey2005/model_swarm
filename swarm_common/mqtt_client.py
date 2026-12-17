"""MQTT bus abstraction supporting Mosquitto (mTLS) and deterministic in-memory testing."""

from __future__ import annotations

import json
import os
import queue
import ssl
import threading
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import paho.mqtt.client as mqtt
from contracts import ContractError, make_envelope, validate_topic_message

# Mirrors deploy/mosquitto/acl per Rule 2.
SERVICE_PUBLISH_ACLS: dict[str, set[str]] = {
    "camera": {"swarm/frames", "swarm/health", "swarm/errors"},
    "orchestrator": {
        "swarm/c1/request",
        "swarm/c2/request",
        "swarm/c3/request",
        "swarm/escalations",
        "swarm/health",
        "swarm/errors",
    },
    "child1": {"swarm/c1/result", "swarm/health", "swarm/errors"},
    "child2": {"swarm/c2/result", "swarm/health", "swarm/errors"},
    "child3": {"swarm/c3/result", "swarm/health", "swarm/errors"},
    "mother": {"swarm/health", "swarm/errors"},
}

SERVICE_SUBSCRIBE_ACLS: dict[str, set[str]] = {
    "camera": set(),
    "orchestrator": {
        "swarm/frames",
        "swarm/c1/result",
        "swarm/c2/result",
        "swarm/c3/result",
        "swarm/health",
        "swarm/errors",
    },
    "child1": {"swarm/c1/request"},
    "child2": {"swarm/c2/request"},
    "child3": {"swarm/c3/request"},
    "mother": {"swarm/escalations"},
    "review": {"swarm/escalations"},
}


class BusPermissionError(PermissionError):
    """Raised when a service attempts to publish or subscribe outside its ACL."""


MessageHandler = Callable[[str, dict[str, Any]], None]


class SwarmBus(Protocol):
    """Transport-agnostic message bus interface."""

    def subscribe(self, topic: str, handler: MessageHandler, role: str | None = None) -> None:
        ...

    def publish(self, topic: str, message: dict[str, Any], role: str | None = None) -> None:
        ...

    def publish_raw(self, topic: str, raw: bytes | str, role: str | None = None) -> None:
        ...

    def close(self) -> None:
        ...


@dataclass(slots=True)
class MqttConfig:
    """Connection and optional mTLS settings read from environment."""

    host: str = "localhost"
    port: int = 8883
    client_id: str = "swarm-service"
    role: str = "orchestrator"
    tls_ca: str | None = None
    tls_cert: str | None = None
    tls_key: str | None = None

    @classmethod
    def from_env(cls, default_client_id: str, default_role: str) -> MqttConfig:
        return cls(
            host=os.environ.get("SWARM_MQTT_HOST", "localhost"),
            port=int(os.environ.get("SWARM_MQTT_PORT", "1883")),
            client_id=os.environ.get("SWARM_CLIENT_ID", default_client_id),
            role=os.environ.get("SWARM_SERVICE_ROLE", default_role),
            tls_ca=os.environ.get("SWARM_TLS_CA") or None,
            tls_cert=os.environ.get("SWARM_TLS_CERT") or None,
            tls_key=os.environ.get("SWARM_TLS_KEY") or None,
        )


def _check_acl(role: str | None, topic: str, table: dict[str, set[str]], verb: str) -> None:
    if role is None:
        return
    allowed = table.get(role)
    if allowed is None or topic not in allowed:
        raise BusPermissionError(f"Role '{role}' is not allowed to {verb} topic '{topic}'")


class InMemorySwarmBus:
    """Thread-safe local bus that enforces contracts and Mosquitto ACL parity."""

    def __init__(self, enforce_acls: bool = True) -> None:
        self._enforce_acls = enforce_acls
        self._lock = threading.RLock()
        self._subs: dict[str, list[MessageHandler]] = defaultdict(list)
        self.dropped_errors: list[dict[str, Any]] = []
        self._closed = False

    def subscribe(self, topic: str, handler: MessageHandler, role: str | None = None) -> None:
        if self._enforce_acls:
            _check_acl(role, topic, SERVICE_SUBSCRIBE_ACLS, "subscribe")
        with self._lock:
            self._subs[topic].append(handler)

    def publish(self, topic: str, message: dict[str, Any], role: str | None = None) -> None:
        raw = json.dumps(message).encode("utf-8")
        self.publish_raw(topic, raw, role=role)

    def publish_raw(self, topic: str, raw: bytes | str, role: str | None = None) -> None:
        if self._closed:
            return
        if self._enforce_acls:
            _check_acl(role, topic, SERVICE_PUBLISH_ACLS, "publish")
        try:
            validated = validate_topic_message(topic, raw)
        except ContractError as exc:
            raw_len = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
            err_msg = make_envelope(
                trace_id="00000000-0000-4000-8000-000000000000",
                producer=role or "bus",
                model_version="bus-1.0",
                payload={
                    "topic": topic,
                    "error": str(exc),
                    "raw_size_bytes": raw_len,
                },
                payload_schema="error",
            )
            self.dropped_errors.append(err_msg)
            self._dispatch("swarm/errors", err_msg)
            return
        self._dispatch(topic, validated)

    def _dispatch(self, topic: str, msg: dict[str, Any]) -> None:
        with self._lock:
            handlers = list(self._subs.get(topic, ()))
        for handler in handlers:
            handler(topic, msg)

    def close(self) -> None:
        self._closed = True


def validate_tls_paths(config: MqttConfig) -> None:
    """Ensure configured CA and client certificate/key files exist and are properly paired."""
    has_cert = bool(config.tls_cert)
    has_key = bool(config.tls_key)
    if has_cert != has_key:
        raise ValueError("mTLS requires both tls_cert and tls_key to be provided together")
    if has_cert and not config.tls_ca:
        raise ValueError("mTLS requires tls_ca whenever tls_cert/tls_key are configured")
    for label, raw_path in (("tls_ca", config.tls_ca), ("tls_cert", config.tls_cert), ("tls_key", config.tls_key)):
        if raw_path and not Path(raw_path).is_file():
            raise FileNotFoundError(f"Configured {label} file does not exist: {raw_path}")


def build_mqtt_ssl_context(config: MqttConfig) -> ssl.SSLContext | None:
    """Build a strict TLS >= 1.2 client context with optional mutual-TLS client identity."""
    validate_tls_paths(config)
    if not config.tls_ca:
        return None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.load_verify_locations(cafile=config.tls_ca)
    if config.tls_cert and config.tls_key:
        ctx.load_cert_chain(certfile=config.tls_cert, keyfile=config.tls_key)
    return ctx


class PahoSwarmBus:
    """Mosquitto-backed swarm bus with contract validation and optional mTLS."""

    def __init__(
        self,
        config: MqttConfig,
        *,
        connect_timeout_s: float = 10.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._config = config
        self._handlers: dict[str, list[MessageHandler]] = defaultdict(list)
        self._lock = threading.RLock()
        self._connected = threading.Event()
        self.connect_error: str | None = None
        self._inbound: queue.Queue[tuple[str, bytes]] = queue.Queue()
        self._stop = threading.Event()

        ssl_ctx = build_mqtt_ssl_context(config)
        factory = client_factory or mqtt.Client
        self._client = factory(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=config.client_id,
        )
        if ssl_ctx is not None:
            self._client.tls_set_context(ssl_ctx)
            self._client.tls_insecure_set(False)
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._client.reconnect_delay_set(min_delay=1, max_delay=5)
        self._client.connect(config.host, config.port, keepalive=30)
        self._client.loop_start()
        self._connected.wait(timeout=connect_timeout_s)

        self._worker = threading.Thread(target=self._dispatch_loop, daemon=True)
        self._worker.start()

    @property
    def is_connected(self) -> bool:
        return self._connected.is_set() and self.connect_error is None

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any = None,
    ) -> None:
        is_failure = bool(getattr(reason_code, "is_failure", False))
        if not is_failure and isinstance(reason_code, int) and reason_code != 0:
            is_failure = True
        if is_failure:
            self.connect_error = f"MQTT connection rejected: {reason_code}"
            self._connected.clear()
            return
        self.connect_error = None
        self._connected.set()
        with self._lock:
            for topic in self._handlers:
                client.subscribe(topic, qos=1)

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        self._inbound.put((msg.topic, bytes(msg.payload)))

    def _dispatch_loop(self) -> None:
        while not self._stop.is_set():
            try:
                topic, raw = self._inbound.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                validated = validate_topic_message(topic, raw)
            except ContractError as exc:
                err_env = make_envelope(
                    trace_id="00000000-0000-4000-8000-000000000000",
                    producer=self._config.client_id,
                    model_version="bus-1.0",
                    payload={
                        "topic": topic,
                        "error": str(exc),
                        "raw_size_bytes": len(raw),
                    },
                    payload_schema="error",
                )
                self._client.publish("swarm/errors", json.dumps(err_env), qos=0)
                continue
            with self._lock:
                handlers = list(self._handlers.get(topic, ()))
            for handler in handlers:
                handler(topic, validated)

    def subscribe(self, topic: str, handler: MessageHandler, role: str | None = None) -> None:
        effective_role = role or self._config.role
        _check_acl(effective_role, topic, SERVICE_SUBSCRIBE_ACLS, "subscribe")
        with self._lock:
            self._handlers[topic].append(handler)
        self._client.subscribe(topic, qos=1)

    def publish(self, topic: str, message: dict[str, Any], role: str | None = None) -> None:
        effective_role = role or self._config.role
        _check_acl(effective_role, topic, SERVICE_PUBLISH_ACLS, "publish")
        validated = validate_topic_message(topic, message)
        self.publish_raw(topic, json.dumps(validated).encode("utf-8"), role=role)

    def publish_raw(self, topic: str, raw: bytes | str, role: str | None = None) -> None:
        effective_role = role or self._config.role
        _check_acl(effective_role, topic, SERVICE_PUBLISH_ACLS, "publish")
        payload = raw.encode("utf-8") if isinstance(raw, str) else raw
        self._client.publish(topic, payload, qos=1)

    def close(self) -> None:
        self._stop.set()
        self._client.loop_stop()
        self._client.disconnect()
