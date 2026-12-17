"""Tests for OpenSSL mutual TLS handshakes, Mosquitto ACL parity, and PahoSwarmBus behavior."""

from __future__ import annotations

import json
import socket
import ssl
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

import pytest
from contracts import make_envelope
from swarm_common.config import REPO_ROOT
from swarm_common.mqtt_client import (
    SERVICE_PUBLISH_ACLS,
    SERVICE_SUBSCRIBE_ACLS,
    BusPermissionError,
    MqttConfig,
    PahoSwarmBus,
    build_mqtt_ssl_context,
    validate_tls_paths,
)


def _parse_mosquitto_acl(acl_path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    pub: dict[str, set[str]] = {}
    sub: dict[str, set[str]] = {}
    current_user: str | None = None
    for raw_line in acl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "user":
            current_user = parts[1]
            pub.setdefault(current_user, set())
            sub.setdefault(current_user, set())
        elif parts[0] == "topic" and current_user is not None:
            mode, topic = parts[1], parts[2]
            if mode in {"write", "readwrite"}:
                pub[current_user].add(topic)
            if mode in {"read", "readwrite"}:
                sub[current_user].add(topic)
    return pub, sub


def test_mosquitto_acl_matches_python_acls() -> None:
    acl_path = REPO_ROOT / "deploy" / "mosquitto" / "acl"
    conf_path = REPO_ROOT / "deploy" / "mosquitto" / "mosquitto.conf"

    mosq_pub, mosq_sub = _parse_mosquitto_acl(acl_path)
    assert set(mosq_pub) >= set(SERVICE_PUBLISH_ACLS)
    for role, topics in SERVICE_PUBLISH_ACLS.items():
        assert mosq_pub[role] == topics
    for role, topics in SERVICE_SUBSCRIBE_ACLS.items():
        assert mosq_sub[role] == topics

    conf_txt = conf_path.read_text(encoding="utf-8")
    for expected in (
        "listener 8883",
        "require_certificate true",
        "use_identity_as_username true",
        "allow_anonymous false",
        "tls_version tlsv1.2",
        "max_packet_size 262144",
    ):
        assert expected in conf_txt


def _run_tls_handshake(
    server_ctx: ssl.SSLContext,
    client_ctx: ssl.SSLContext,
    *,
    server_hostname: str = "broker",
    payload: bytes = b"ping",
) -> tuple[str | None, bytes]:
    s_sock, c_sock = socket.socketpair()
    s_sock.settimeout(3.0)
    c_sock.settimeout(3.0)
    server_err: list[BaseException] = []
    server_cn: list[str | None] = []
    received: list[bytes] = []

    def _server() -> None:
        try:
            with server_ctx.wrap_socket(s_sock, server_side=True) as tls_s:
                cert = tls_s.getpeercert()
                cn = None
                if cert:
                    for rdn in cert.get("subject", ()):
                        for key, val in rdn:
                            if key == "commonName":
                                cn = val
                server_cn.append(cn)
                data = tls_s.recv(4096)
                received.append(data)
                tls_s.sendall(b"ok:" + data)
        except BaseException as exc:
            server_err.append(exc)
        finally:
            s_sock.close()

    t = threading.Thread(target=_server, daemon=True)
    t.start()
    client_exc: BaseException | None = None
    reply = b""
    try:
        with client_ctx.wrap_socket(c_sock, server_hostname=server_hostname) as tls_c:
            tls_c.sendall(payload)
            reply = tls_c.recv(4096)
    except BaseException as exc:
        client_exc = exc
    finally:
        c_sock.close()
        t.join(timeout=3.0)

    if isinstance(client_exc, ssl.SSLError):
        raise client_exc
    if server_err:
        raise server_err[0]
    if client_exc is not None:
        raise client_exc
    assert received == [payload]
    return (server_cn[0] if server_cn else None), reply


def test_real_openssl_mtls_handshake_with_repo_certs(tmp_path: Path) -> None:
    certs_dir = REPO_ROOT / "deploy" / "certs"
    assert (certs_dir / "ca.crt").exists()

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    server_ctx.verify_mode = ssl.CERT_REQUIRED
    server_ctx.load_verify_locations(cafile=str(certs_dir / "ca.crt"))
    server_ctx.load_cert_chain(certfile=str(certs_dir / "broker.crt"), keyfile=str(certs_dir / "broker.key"))

    for role in ("camera", "orchestrator", "child1", "child2", "child3", "mother", "review"):
        cfg = MqttConfig(
            host="broker",
            port=8883,
            client_id=f"{role}-test",
            role=role,
            tls_ca=str(certs_dir / "ca.crt"),
            tls_cert=str(certs_dir / f"{role}.crt"),
            tls_key=str(certs_dir / f"{role}.key"),
        )
        client_ctx = build_mqtt_ssl_context(cfg)
        assert client_ctx is not None
        peer_cn, reply = _run_tls_handshake(server_ctx, client_ctx, server_hostname="broker", payload=role.encode("utf-8"))
        assert peer_cn == role
        assert reply == f"ok:{role}".encode()

    # Wrong hostname SAN must be rejected by strict hostname check.
    bad_host_ctx = build_mqtt_ssl_context(
        MqttConfig(
            host="evil-broker.local",
            port=8883,
            tls_ca=str(certs_dir / "ca.crt"),
            tls_cert=str(certs_dir / "child1.crt"),
            tls_key=str(certs_dir / "child1.key"),
        )
    )
    assert bad_host_ctx is not None
    with pytest.raises(ssl.SSLError):
        _run_tls_handshake(server_ctx, bad_host_ctx, server_hostname="evil-broker.local")

    # Client without client certificate must fail mTLS CERT_REQUIRED handshake.
    no_client_cert_ctx = build_mqtt_ssl_context(
        MqttConfig(host="broker", port=8883, tls_ca=str(certs_dir / "ca.crt"))
    )
    assert no_client_cert_ctx is not None
    with pytest.raises(ssl.SSLError):
        _run_tls_handshake(server_ctx, no_client_cert_ctx, server_hostname="broker")

    # Untrusted self-signed client certificate must be rejected by server CA.
    rogue_key = tmp_path / "rogue.key"
    rogue_crt = tmp_path / "rogue.crt"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(rogue_key),
            "-out",
            str(rogue_crt),
            "-days",
            "1",
            "-subj",
            "/CN=orchestrator",
        ],
        check=True,
        capture_output=True,
    )
    rogue_ctx = build_mqtt_ssl_context(
        MqttConfig(
            host="broker",
            port=8883,
            tls_ca=str(certs_dir / "ca.crt"),
            tls_cert=str(rogue_crt),
            tls_key=str(rogue_key),
        )
    )
    assert rogue_ctx is not None
    with pytest.raises(ssl.SSLError):
        _run_tls_handshake(server_ctx, rogue_ctx, server_hostname="broker")


def test_tls_path_validation_and_paho_client_lifecycle(tmp_path: Path) -> None:
    certs_dir = REPO_ROOT / "deploy" / "certs"
    with pytest.raises(ValueError, match="together"):
        validate_tls_paths(MqttConfig(tls_ca=str(certs_dir / "ca.crt"), tls_cert=str(certs_dir / "child1.crt")))
    with pytest.raises(ValueError, match="requires tls_ca"):
        validate_tls_paths(MqttConfig(tls_cert=str(certs_dir / "child1.crt"), tls_key=str(certs_dir / "child1.key")))
    with pytest.raises(FileNotFoundError):
        validate_tls_paths(MqttConfig(tls_ca=str(tmp_path / "missing-ca.crt")))

    class _FakeReasonCode:
        def __init__(self, is_failure: bool, label: str) -> None:
            self.is_failure = is_failure
            self._label = label

        def __str__(self) -> str:
            return self._label

    class _FakePahoClient:
        instances: list[_FakePahoClient] = []
        fail_connect = False

        def __init__(self, **_kwargs: Any) -> None:
            self.on_connect = None
            self.on_message = None
            self.ssl_ctx = None
            self.tls_insecure: bool | None = None
            self.subscribed: list[str] = []
            self.published: list[tuple[str, bytes, int]] = []
            self.loop_stopped = False
            self.disconnected = False
            _FakePahoClient.instances.append(self)

        def tls_set_context(self, ctx: ssl.SSLContext) -> None:
            self.ssl_ctx = ctx

        def tls_insecure_set(self, value: bool) -> None:
            self.tls_insecure = value

        def reconnect_delay_set(self, **_kwargs: Any) -> None:
            return None

        def connect(self, _host: str, _port: int, keepalive: int = 30) -> None:
            assert keepalive == 30

        def loop_start(self) -> None:
            if self.on_connect is not None:
                rc = _FakeReasonCode(self.fail_connect, "Not authorized" if self.fail_connect else "Success")
                self.on_connect(self, None, None, rc, None)

        def subscribe(self, topic: str, qos: int = 1) -> None:
            assert qos == 1
            self.subscribed.append(topic)

        def publish(self, topic: str, payload: Any, qos: int = 1) -> None:
            raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
            self.published.append((topic, raw, qos))

        def loop_stop(self) -> None:
            self.loop_stopped = True

        def disconnect(self) -> None:
            self.disconnected = True

    # Failed CONNACK (e.g. bad ACL / cert rejection) stays disconnected with clear error.
    _FakePahoClient.fail_connect = True
    failed_bus = PahoSwarmBus(
        MqttConfig(host="broker", port=8883, client_id="c1-fail", role="child1"),
        connect_timeout_s=0.05,
        client_factory=_FakePahoClient,
    )
    try:
        assert not failed_bus.is_connected
        assert failed_bus.connect_error is not None and "Not authorized" in failed_bus.connect_error
    finally:
        failed_bus.close()

    # Successful mTLS connection validates inbound messages, drops bad JSON to swarm/errors, and checks ACLs.
    _FakePahoClient.fail_connect = False
    bus = PahoSwarmBus(
        MqttConfig(
            host="broker",
            port=8883,
            client_id="orch-test",
            role="orchestrator",
            tls_ca=str(certs_dir / "ca.crt"),
            tls_cert=str(certs_dir / "orchestrator.crt"),
            tls_key=str(certs_dir / "orchestrator.key"),
        ),
        connect_timeout_s=0.5,
        client_factory=_FakePahoClient,
    )
    client = _FakePahoClient.instances[-1]
    received: list[dict[str, Any]] = []
    try:
        assert bus.is_connected
        assert client.ssl_ctx is not None
        assert client.tls_insecure is False

        bus.subscribe("swarm/c1/result", lambda _t, m: received.append(m), role="orchestrator")
        with pytest.raises(BusPermissionError):
            bus.subscribe("swarm/c1/request", lambda _t, m: None, role="orchestrator")
        with pytest.raises(BusPermissionError):
            bus.publish(
                "swarm/c1/result",
                make_envelope(
                    trace_id=str(uuid.uuid4()),
                    producer="orchestrator",
                    model_version="v1",
                    payload={"detections": []},
                    payload_schema="c1_result",
                ),
                role="orchestrator",
            )

        valid_msg = make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="child1_perception",
            model_version="v1",
            payload={"detections": []},
            payload_schema="c1_result",
        )
        bus._on_message(
            client,
            None,
            type("FakeMsg", (), {"topic": "swarm/c1/result", "payload": json.dumps(valid_msg).encode("utf-8")})(),
        )
        bus._on_message(
            client,
            None,
            type("FakeMsg", (), {"topic": "swarm/c1/result", "payload": b"{broken-json"})(),
        )
        # Wait briefly for worker thread to drain inbound queue.
        deadline = threading.Event()
        for _ in range(40):
            if received and any(t == "swarm/errors" for t, _, _ in client.published):
                break
            deadline.wait(0.05)

        assert len(received) == 1
        assert received[0]["trace_id"] == valid_msg["trace_id"]
        assert any(t == "swarm/errors" for t, _, _ in client.published)
    finally:
        bus.close()
    assert client.loop_stopped and client.disconnected
