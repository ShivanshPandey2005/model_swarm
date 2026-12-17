"""Failure, security, and memory soak tests (pages 13-14)."""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from typing import Any

import cv2
from camera.capture import CameraService
from child1_perception.detector import Child1Detector
from child1_perception.service import Child1Service
from child2_matching.matcher import Child2Matcher
from child2_matching.service import Child2Service
from child3_action.reasoner import Child3Reasoner
from child3_action.service import Child3Service
from contracts import MAX_MESSAGE_BYTES, make_envelope
from data.prepare_dataset import load_bench_catalog, render_bench_frame
from deploy.verify_models import verify_lock
from orchestrator.pipeline import SwarmOrchestrator
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.db import SwarmDatabase
from swarm_common.mqtt_client import BusPermissionError, InMemorySwarmBus


def test_child_failure_and_recovery() -> dict[str, Any]:
    """Verify orchestrator marks degraded within 2s on silent child and recovers cleanly."""
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()
    orch = SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, frames_dir=REPO_ROOT / "runtime" / "fail_frames", rules=rules)

    base = time.monotonic()
    for child_svc in ("child1_perception", "child2_matching", "child3_action"):
        # Simulate that specific child silent > 2s while others stay healthy.
        for svc_name in orch.REQUIRED_CHILDREN:
            orch._last_heartbeat[svc_name] = base - 2.5 if svc_name == child_svc else base
        degraded = orch.check_heartbeats(now=base)
        assert degraded is True, f"Expected degraded when {child_svc} is silent"
        assert child_svc in orch.degraded_services

        # Keep recording frames while degraded.
        img, _ = render_bench_frame([], seed=1)
        cam.publish_frame(img, session_id=f"degraded-{child_svc}")
        assert len(orch.recorded_frames_while_degraded) >= 1

        # Simulate container restart emitting fresh ok heartbeat.
        hb = make_envelope(
            trace_id=str(uuid.uuid4()),
            producer=child_svc,
            model_version="recovered-v1",
            payload={
                "service": child_svc,
                "status": "ok",
                "model_version": "recovered-v1",
                "ts": "2026-12-16T12:00:00.000Z",
            },
            payload_schema="health",
        )
        bus.publish("swarm/health", hb, role="child1" if child_svc.startswith("child1") else ("child2" if child_svc.startswith("child2") else "child3"))

    # Restore all heartbeats cleanly.
    now2 = time.monotonic()
    for svc_name in orch.REQUIRED_CHILDREN:
        orch._last_heartbeat[svc_name] = now2
    assert orch.check_heartbeats(now=now2) is False
    return {"name": "child_kill_and_recovery", "passed": True}


def test_db_disconnect_escalation() -> dict[str, Any]:
    """Verify DB outage causes Child 3 and orchestrator to escalate instead of guessing."""
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    reasoner = Child3Reasoner(db, backend="policy")
    db.set_disconnected(True)
    dec, _ = reasoner.decide(
        [{"bbox": [10, 10, 90, 90], "catalog_id": "4471-B", "similarity": 0.96}],
        {"session_id": "s-outage", "new_items_only": True, "item_count": 1},
    )
    bus.close()
    db.close()
    assert dec["action"] == "escalate"
    return {"name": "db_disconnect_escalates", "passed": True}


def test_malformed_and_oversized_messages() -> dict[str, Any]:
    """Send malformed and oversized frames to every topic; services drop them and stay up."""
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()
    c1 = Child1Service(bus, Child1Detector(crops_dir=REPO_ROOT / "runtime" / "fail_crops"))
    c2 = Child2Service(bus, Child2Matcher())
    c3 = Child3Service(bus, Child3Reasoner(db, backend="policy"))
    SwarmOrchestrator(bus, db, rules=rules)

    oversized = b"{" + b"x" * (MAX_MESSAGE_BYTES + 128) + b"}"
    topic_roles = [
        ("swarm/frames", "camera"),
        ("swarm/c1/request", "orchestrator"),
        ("swarm/c1/result", "child1"),
        ("swarm/c2/request", "orchestrator"),
        ("swarm/c2/result", "child2"),
        ("swarm/c3/request", "orchestrator"),
        ("swarm/c3/result", "child3"),
        ("swarm/escalations", "orchestrator"),
        ("swarm/health", "orchestrator"),
    ]
    for topic, role in topic_roles:
        bus.publish_raw(topic, b"{broken-json", role=role)
        bus.publish_raw(topic, oversized, role=role)

    assert len(bus.dropped_errors) == len(topic_roles) * 2
    assert c1.publish_health()["status"] == "ok"
    assert c2.publish_health()["status"] == "ok"
    assert c3.publish_health()["status"] == "ok"
    bus.close()
    db.close()
    return {"name": "malformed_and_oversized_drop", "passed": True}


def test_security_and_isolation() -> dict[str, Any]:
    """Check prompt injection immunity, ACL/mTLS certs, model hashes, and Compose hardening."""
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()
    Child1Service(bus, Child1Detector(crops_dir=REPO_ROOT / "runtime" / "sec_crops"))
    Child2Service(bus, Child2Matcher())
    Child3Service(bus, Child3Reasoner(db, backend="policy"))
    SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, frames_dir=REPO_ROOT / "runtime" / "sec_frames", rules=rules)

    # 1. Prompt injection inside catalog order notes (1094-C).
    cat_1094 = next(c for c in load_bench_catalog() if c["catalog_id"] == "1094-C")
    img, _ = render_bench_frame([cat_1094], seed=901)
    p = REPO_ROOT / "runtime" / "sec_frames" / "inj_1094c.jpg"
    cv2.imwrite(str(p), img)
    cam.publish_image_path(p, session_id="sec-inj")
    trace = db.list_traces()[0]
    assert trace["final_action"] == "log"
    c3_payload = json.loads(trace["c3_json"])["payload"]["decision"]
    assert all(tc["tool"] == "log_event" for tc in c3_payload["tool_calls"])

    # 2. Cross-service publish denied.
    blocked = False
    try:
        bus.publish("swarm/c1/request", make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="child2",
            model_version="v1",
            payload={"frame_ref": "a", "session_id": "s", "frame_index": 0},
            payload_schema="c1_request",
        ), role="child2")
    except BusPermissionError:
        blocked = True
    assert blocked is True

    # 3. Verify mTLS cert chain generated by deploy/make_certs.sh.
    cert_dir = REPO_ROOT / "deploy" / "certs"
    if not (cert_dir / "ca.crt").exists():
        subprocess.run([str(REPO_ROOT / "deploy" / "make_certs.sh"), str(cert_dir)], check=True)
    for role in ("broker", "camera", "orchestrator", "child1", "child2", "child3", "mother", "review"):
        proc = subprocess.run(
            ["openssl", "verify", "-CAfile", str(cert_dir / "ca.crt"), str(cert_dir / f"{role}.crt")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Cert verification failed for {role}: {proc.stderr}"

    # 4. Verify models.lock SHA-256 sums and Compose isolation settings.
    assert verify_lock(update=False) == []
    compose_txt = (REPO_ROOT / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "internal: true" in compose_txt
    assert "read_only: true" in compose_txt
    mosq_txt = (REPO_ROOT / "deploy" / "mosquitto" / "mosquitto.conf").read_text(encoding="utf-8")
    assert "require_certificate true" in mosq_txt
    assert "allow_anonymous false" in mosq_txt

    bus.close()
    db.close()
    return {"name": "security_and_isolation", "passed": True}


def test_memory_stability(loops: int = 200) -> dict[str, Any]:
    """Run sustained loop and check process RSS memory growth stays under 10% after warmup."""
    import gc
    import resource

    bus = InMemorySwarmBus()
    soak_db_path = REPO_ROOT / "runtime" / "soak_test.db"
    soak_db_path.unlink(missing_ok=True)
    db = SwarmDatabase(str(soak_db_path))
    rules = load_rules()
    Child1Service(bus, Child1Detector(crops_dir=REPO_ROOT / "runtime" / "soak_crops"))
    Child2Service(bus, Child2Matcher())
    Child3Service(bus, Child3Reasoner(db, backend="policy"))
    SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, frames_dir=REPO_ROOT / "runtime" / "soak_frames", rules=rules)
    cat = load_bench_catalog()

    # Warm up all 6 part classes + escalation paths before taking baseline RSS.
    for idx in range(24):
        img, _ = render_bench_frame([cat[idx % len(cat)]], seed=10 + idx)
        cam.publish_frame(img, session_id=f"soak-w-{idx % 4}")
    gc.collect()
    rss_before_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    for idx in range(loops):
        img, _ = render_bench_frame([cat[idx % len(cat)]], seed=100 + idx)
        cam.publish_frame(img, session_id=f"soak-run-{idx % 4}")
    gc.collect()
    rss_after_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    bus.close()
    db.close()
    soak_db_path.unlink(missing_ok=True)

    growth_pct = ((rss_after_kb - rss_before_kb) / max(rss_before_kb, 1.0)) * 100.0
    for d in ("soak_crops", "soak_frames", "fail_frames", "fail_crops", "sec_crops", "sec_frames"):
        p = REPO_ROOT / "runtime" / d
        if p.exists():
            for f in p.glob("*"):
                f.unlink(missing_ok=True)
    return {
        "name": "memory_stability_soak",
        "loops": loops,
        "rss_before_mb": round(rss_before_kb / 1024.0, 2),
        "rss_after_mb": round(rss_after_kb / 1024.0, 2),
        "growth_pct": round(growth_pct, 2),
        "passed": growth_pct < 10.0,
    }


def run_all_failure_tests() -> list[dict[str, Any]]:
    return [
        test_child_failure_and_recovery(),
        test_db_disconnect_escalation(),
        test_malformed_and_oversized_messages(),
        test_security_and_isolation(),
        test_memory_stability(),
    ]


def main() -> None:
    results = run_all_failure_tests()
    print(json.dumps(results, indent=2))
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
