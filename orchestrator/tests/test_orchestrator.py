"""Tests for orchestrator routing, persistence buffer, retries, ACLs, and degraded mode."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import cv2
from camera.capture import CameraService
from child1_perception.detector import Child1Detector
from child1_perception.service import Child1Service
from child1_perception.train import export_laptop_saliency_onnx
from child2_matching.build_index import build_index
from child2_matching.matcher import Child2Matcher
from child2_matching.service import Child2Service
from child3_action.reasoner import Child3Reasoner
from child3_action.service import Child3Service
from contracts import make_envelope
from data.prepare_dataset import (
    UNKNOWN_SPECS,
    load_catalog,
    render_bench_frame,
    synthesize_bench_dataset,
)
from orchestrator.pipeline import SwarmOrchestrator
from review.app import save_feedback_example
from swarm_common.config import load_rules
from swarm_common.db import SwarmDatabase
from swarm_common.mqtt_client import BusPermissionError, InMemorySwarmBus


def _build_full_local_swarm(tmp_path: Path, *, shadow_mode: bool = False):
    synthesize_bench_dataset(tmp_path / "data")
    c1_dir = tmp_path / "m1"
    export_laptop_saliency_onnx(c1_dir)
    c2_dir = tmp_path / "m2"
    build_index(
        model_dir=c2_dir,
        train_split=tmp_path / "data" / "splits" / "train.json",
        val_split=tmp_path / "data" / "splits" / "val.json",
    )

    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()

    Child1Service(bus, Child1Detector(model_dir=c1_dir, crops_dir=tmp_path / "crops"))
    Child2Service(bus, Child2Matcher(model_dir=c2_dir))
    Child3Service(bus, Child3Reasoner(db, backend="policy"))
    orch = SwarmOrchestrator(bus, db, rules=rules, shadow_mode=shadow_mode)
    cam = CameraService(bus, frames_dir=tmp_path / "frames", rules=rules)
    return bus, db, orch, cam


def test_end_to_end_4471b_received_and_duplicate_suppression(tmp_path: Path) -> None:
    _bus, db, orch, cam = _build_full_local_swarm(tmp_path)
    cat = load_catalog()
    img, _ = render_bench_frame([cat[0]], seed=55)
    p = tmp_path / "part4471b.jpg"
    cv2.imwrite(str(p), img)

    # First frame processes part 4471-B -> logs "received".
    cam.publish_image_path(p, session_id="s-bench")
    events = db.list_events()
    assert len(events) == 1
    assert events[0]["item_id"] == "4471-B"
    assert events[0]["event_type"] == "received"

    # Stationary duplicate frame in same session is suppressed before Child 3!
    p_dup = tmp_path / "part4471b_dup.jpg"
    img_moved_bg = img.copy()
    img_moved_bg[0:10, 0:60] = 200  # force motion_score > threshold while part stays put
    cv2.imwrite(str(p_dup), img_moved_bg)
    cam.publish_image_path(p_dup, session_id="s-bench")
    assert len(db.list_events()) == 1
    assert db.list_traces()[0]["final_action"] == "ignore"


def test_unknown_item_escalates_and_feedback_loop_resolves(tmp_path: Path) -> None:
    bus, db, orch, cam = _build_full_local_swarm(tmp_path)
    escalations = []
    bus.subscribe("swarm/escalations", lambda _t, m: escalations.append(m), role="mother")

    img, _ = render_bench_frame([UNKNOWN_SPECS[0]], seed=77)
    p = tmp_path / "unk.jpg"
    cv2.imwrite(str(p), img)

    cam.publish_image_path(p, session_id="s-unk")
    assert len(escalations) == 1
    assert db.list_traces()[0]["final_action"] == "escalate"
    esc_id = db.record_escalation(
        trace_id=escalations[0]["trace_id"],
        stage=escalations[0]["payload"]["stage"],
        reason=escalations[0]["payload"]["reason"],
        crop_refs=escalations[0]["payload"]["crop_refs"],
        trace=escalations[0]["payload"]["trace"],
    )
    row = db.list_escalations("open")[0]
    fb_file = save_feedback_example(
        escalation=row,
        catalog_id="unknown",
        expected_action="escalate",
        feedback_dir=tmp_path / "feedback",
    )
    assert fb_file.exists()
    db.resolve_escalation(esc_id, catalog_id="unknown", action="escalate")
    assert db.list_escalations("open") == []


def test_uncertain_child1_confidence_waits_3_frames(tmp_path: Path) -> None:
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()

    c2_calls = 0

    def fake_c1(_t, msg):
        out = make_envelope(
            trace_id=msg["trace_id"],
            frame_ts=msg["frame_ts"],
            producer="child1_perception",
            model_version="c1-test",
            payload={
                "detections": [
                    {"bbox": [10, 10, 90, 90], "class": "part", "confidence": 0.61, "crop_ref": "x.jpg"}
                ]
            },
            payload_schema="c1_result",
        )
        bus.publish("swarm/c1/result", out, role="child1")

    def fake_c2(_t, msg):
        nonlocal c2_calls
        c2_calls += 1
        out = make_envelope(
            trace_id=msg["trace_id"],
            frame_ts=msg["frame_ts"],
            producer="child2_matching",
            model_version="c2-test",
            payload={"matches": [{"bbox": [10, 10, 90, 90], "catalog_id": "4471-B", "similarity": 0.96}]},
            payload_schema="c2_result",
        )
        bus.publish("swarm/c2/result", out, role="child2")

    bus.subscribe("swarm/c1/request", fake_c1, role="child1")
    bus.subscribe("swarm/c2/request", fake_c2, role="child2")
    Child3Service(bus, Child3Reasoner(db, backend="policy"))
    orch = SwarmOrchestrator(bus, db, rules=rules)

    def _send():
        return orch.process_frame(
            make_envelope(
                trace_id=str(uuid.uuid4()),
                producer="camera",
                model_version="cam-1",
                payload={
                    "frame_id": "f",
                    "camera_id": "cam",
                    "session_id": "s-persist",
                    "frame_ref": "x.jpg",
                    "width": 640,
                    "height": 480,
                    "motion_score": 0.2,
                },
                payload_schema="frame_event",
            )
        )

    assert _send()["reason"] == "persistence_wait_1_of_3"
    assert _send()["reason"] == "persistence_wait_2_of_3"
    assert c2_calls == 0
    r3 = _send()
    assert c2_calls == 1
    assert r3["action"] == "log"


def test_child3_rule_violation_retries_once_then_escalates() -> None:
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()
    c3_attempts = 0

    bus.subscribe(
        "swarm/c1/request",
        lambda _t, m: bus.publish(
            "swarm/c1/result",
            make_envelope(
                trace_id=m["trace_id"],
                frame_ts=m["frame_ts"],
                producer="child1",
                model_version="v1",
                payload={"detections": [{"bbox": [1, 1, 20, 20], "class": "part", "confidence": 0.9, "crop_ref": "a.jpg"}]},
                payload_schema="c1_result",
            ),
            role="child1",
        ),
        role="child1",
    )
    bus.subscribe(
        "swarm/c2/request",
        lambda _t, m: bus.publish(
            "swarm/c2/result",
            make_envelope(
                trace_id=m["trace_id"],
                frame_ts=m["frame_ts"],
                producer="child2",
                model_version="v1",
                payload={"matches": [{"bbox": [1, 1, 20, 20], "catalog_id": "4471-B", "similarity": 0.96}]},
                payload_schema="c2_result",
            ),
            role="child2",
        ),
        role="child2",
    )

    def bad_c3(_t, m):
        nonlocal c3_attempts
        c3_attempts += 1
        bus.publish(
            "swarm/c3/result",
            make_envelope(
                trace_id=m["trace_id"],
                frame_ts=m["frame_ts"],
                producer="child3",
                model_version="v1",
                payload={
                    "decision": {
                        "action": "log",
                        "tool_calls": [{"tool": "drop_tables", "args": {}}],
                        "reason": "hijacked",
                        "confidence": 0.9,
                    }
                },
                payload_schema="c3_result",
            ),
            role="child3",
        )

    bus.subscribe("swarm/c3/request", bad_c3, role="child3")
    orch = SwarmOrchestrator(bus, db, rules=rules)
    res = orch.process_frame(
        make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="camera",
            model_version="cam-1",
            payload={
                "frame_id": "f",
                "camera_id": "cam",
                "session_id": "s-retry",
                "frame_ref": "a.jpg",
                "width": 640,
                "height": 480,
                "motion_score": 0.2,
            },
            payload_schema="frame_event",
        )
    )
    assert c3_attempts == 2  # initial try + 1 retry
    assert res["action"] == "escalate"


def test_heartbeat_degraded_and_acl_enforcement() -> None:
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    orch = SwarmOrchestrator(bus, db)
    now = time.monotonic()
    assert orch.check_heartbeats(now=now + 2.5) is True
    assert len(db.list_alerts()) == 1

    # Child 1 cannot publish to Child 3's topic (ACL parity).
    try:
        bus.publish(
            "swarm/c3/result",
            make_envelope(
                trace_id=str(uuid.uuid4()),
                producer="child1",
                model_version="v1",
                payload={"decision": {"action": "ignore", "tool_calls": [], "reason": "x", "confidence": 0.5}},
                payload_schema="c3_result",
            ),
            role="child1",
        )
        raise AssertionError("Expected BusPermissionError")
    except BusPermissionError:
        pass


def test_child2_similarity_threshold_enforced_from_rules_yaml() -> None:
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()
    rules["child2"]["similarity_threshold"] = 0.95

    bus.subscribe(
        "swarm/c1/request",
        lambda _t, m: bus.publish(
            "swarm/c1/result",
            make_envelope(
                trace_id=m["trace_id"],
                frame_ts=m["frame_ts"],
                producer="child1",
                model_version="v1",
                payload={"detections": [{"bbox": [5, 5, 65, 65], "class": "part", "confidence": 0.95, "crop_ref": "c.jpg"}]},
                payload_schema="c1_result",
            ),
            role="child1",
        ),
        role="child1",
    )
    bus.subscribe(
        "swarm/c2/request",
        lambda _t, m: bus.publish(
            "swarm/c2/result",
            make_envelope(
                trace_id=m["trace_id"],
                frame_ts=m["frame_ts"],
                producer="child2",
                model_version="v1",
                # Child 2 returns a catalog_id whose similarity is below rules.yaml 0.95 cutoff.
                payload={"matches": [{"bbox": [5, 5, 65, 65], "catalog_id": "4471-B", "similarity": 0.91}]},
                payload_schema="c2_result",
            ),
            role="child2",
        ),
        role="child2",
    )

    orch = SwarmOrchestrator(bus, db, rules=rules)
    res = orch.process_frame(
        make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="camera",
            model_version="cam-1",
            payload={
                "frame_id": "f-thr",
                "camera_id": "cam",
                "session_id": "s-thr",
                "frame_ref": "thr.jpg",
                "width": 640,
                "height": 480,
                "motion_score": 0.2,
            },
            payload_schema="frame_event",
        )
    )
    assert res["action"] == "escalate"
    assert res["reason"] == "unknown_item"
    assert len(db.list_escalations("open")) == 1


def test_bounded_degraded_queue_eviction() -> None:
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()
    rules.setdefault("health", {})["max_degraded_frames"] = 3
    orch = SwarmOrchestrator(bus, db, rules=rules)
    assert orch.max_degraded_frames == 3

    orch.check_heartbeats(now=time.monotonic() + 3.0)
    assert orch.degraded is True

    for i in range(6):
        orch.process_frame(
            make_envelope(
                trace_id=str(uuid.uuid4()),
                producer="camera",
                model_version="cam-1",
                payload={
                    "frame_id": f"deg-{i}",
                    "camera_id": "cam",
                    "session_id": "s-deg",
                    "frame_ref": f"frame_{i}.jpg",
                    "width": 640,
                    "height": 480,
                    "motion_score": 0.0,
                },
                payload_schema="frame_event",
            )
        )
    assert len(orch.recorded_frames_while_degraded) == 3
    assert list(orch.recorded_frames_while_degraded) == ["frame_3.jpg", "frame_4.jpg", "frame_5.jpg"]


def test_escalation_persisted_without_mother_and_enriched_by_trace_id(tmp_path: Path) -> None:
    from mother.service import MotherEscalationService

    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()
    bus.subscribe(
        "swarm/c1/request",
        lambda _t, m: bus.publish(
            "swarm/c1/result",
            make_envelope(
                trace_id=m["trace_id"],
                frame_ts=m["frame_ts"],
                producer="child1",
                model_version="v1",
                payload={"detections": [{"bbox": [10, 10, 80, 80], "class": "part", "confidence": 0.9, "crop_ref": str(tmp_path / "missing_crop.jpg")}]},
                payload_schema="c1_result",
            ),
            role="child1",
        ),
        role="child1",
    )
    bus.subscribe(
        "swarm/c2/request",
        lambda _t, m: bus.publish(
            "swarm/c2/result",
            make_envelope(
                trace_id=m["trace_id"],
                frame_ts=m["frame_ts"],
                producer="child2",
                model_version="v1",
                payload={"matches": [{"bbox": [10, 10, 80, 80], "catalog_id": "unknown", "similarity": 0.42}]},
                payload_schema="c2_result",
            ),
            role="child2",
        ),
        role="child2",
    )

    orch = SwarmOrchestrator(bus, db, rules=rules)
    res = orch.process_frame(
        make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="camera",
            model_version="cam-1",
            payload={
                "frame_id": "f-esc",
                "camera_id": "cam",
                "session_id": "s-no-mother",
                "frame_ref": "esc.jpg",
                "width": 640,
                "height": 480,
                "motion_score": 0.2,
            },
            payload_schema="frame_event",
        )
    )
    # Persisted directly by orchestrator even while MotherEscalationService is offline.
    open_rows = db.list_escalations("open")
    assert len(open_rows) == 1
    assert open_rows[0]["trace_id"] == res["trace_id"]
    assert open_rows[0]["mother_description"] is None
    esc_id = open_rows[0]["escalation_id"]

    # Later Mother arrives and enriches the exact same escalation via trace_id.
    mother = MotherEscalationService(bus, db, use_ollama=False)
    late_env = make_envelope(
        trace_id=res["trace_id"],
        producer="orchestrator",
        model_version="orch-1.0",
        payload={
            "stage": "child2",
            "reason": "All detected objects returned unknown similarity",
            "crop_refs": [str(tmp_path / "missing_crop.jpg")],
            "trace": {"c1": {}},
            "mother_description": None,
            "status": "open",
        },
        payload_schema="escalation",
    )
    bus.publish("swarm/escalations", late_env, role="orchestrator")
    assert mother.processed_count == 1
    after_rows = db.list_escalations("open")
    assert len(after_rows) == 1
    assert after_rows[0]["escalation_id"] == esc_id
    assert "Queued unknown/uncertain crop" in (after_rows[0]["mother_description"] or "")


def test_concurrent_bus_orchestrator_processing(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    bus, db, _orch, cam = _build_full_local_swarm(tmp_path)
    cat = load_catalog()
    # Use 8820-K (alert) and empty/4471-B across concurrent distinct sessions cleanly.
    img_alert, _ = render_bench_frame([cat[2]], seed=88)
    p_alert = tmp_path / "gear_8820k.jpg"
    cv2.imwrite(str(p_alert), img_alert)

    def _run_session(idx: int) -> dict:
        frame_env = make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="camera",
            model_version="cam-1",
            payload={
                "frame_id": f"conc-{idx}",
                "camera_id": "cam",
                "session_id": f"conc-sess-{idx}",
                "frame_ref": str(p_alert),
                "width": 640,
                "height": 480,
                "motion_score": 0.35,
            },
            payload_schema="frame_event",
        )
        # Publish concurrently on bus directly into orchestrator subscriber.
        bus.publish("swarm/frames", frame_env, role="camera")
        return frame_env

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_run_session, i) for i in range(8)]
        for fut in futures:
            fut.result(timeout=10.0)

    traces = db.list_traces()
    alerts = db.list_alerts()
    assert len(traces) == 8
    assert all(t["final_action"] == "alert" for t in traces)
    assert len(alerts) == 8
    bus.close()
    db.close()


class _SingleThreadDispatchBus(InMemorySwarmBus):
    """Delivers every message from one background thread, like PahoSwarmBus's dispatch worker."""

    def __init__(self) -> None:
        super().__init__()
        import queue
        import threading

        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _dispatch(self, topic: str, msg: dict) -> None:  # type: ignore[override]
        self._q.put((topic, msg))

    def _run(self) -> None:
        while True:
            topic, msg = self._q.get()
            super()._dispatch(topic, msg)


def _single_thread_swarm(tmp_path: Path, *, async_frames: bool):
    synthesize_bench_dataset(tmp_path / "data")
    c1_dir = tmp_path / "m1"
    export_laptop_saliency_onnx(c1_dir)
    c2_dir = tmp_path / "m2"
    build_index(
        model_dir=c2_dir,
        train_split=tmp_path / "data" / "splits" / "train.json",
        val_split=tmp_path / "data" / "splits" / "val.json",
    )
    bus = _SingleThreadDispatchBus()
    db = SwarmDatabase(":memory:")
    rules = load_rules()
    for child in ("child1", "child2", "child3"):
        rules[child]["request_timeout_s"] = 0.5
    rules["child3"]["max_retries"] = 0
    Child1Service(bus, Child1Detector(model_dir=c1_dir, crops_dir=tmp_path / "crops"))
    Child2Service(bus, Child2Matcher(model_dir=c2_dir))
    Child3Service(bus, Child3Reasoner(db, backend="policy"))
    SwarmOrchestrator(bus, db, rules=rules, async_frames=async_frames)
    cam = CameraService(bus, frames_dir=tmp_path / "frames", rules=rules)
    return db, cam


def _wait_for_trace(db: SwarmDatabase, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        traces = db.list_traces()
        if traces:
            return traces[0]
        time.sleep(0.05)
    raise AssertionError("no trace recorded")


def test_single_dispatch_thread_bus_needs_async_frames(tmp_path: Path) -> None:
    """Regression: on a bus with one dispatch thread (PahoSwarmBus), handling swarm/frames inline
    blocks that thread while waiting for swarm/c1/result, so Child 1 always times out. With
    async_frames=True the same frame is logged normally."""
    cat = load_catalog()
    img, _ = render_bench_frame([cat[0]], seed=55)
    p = tmp_path / "part.jpg"
    cv2.imwrite(str(p), img)

    db_sync, cam_sync = _single_thread_swarm(tmp_path / "sync", async_frames=False)
    cam_sync.publish_image_path(p, session_id="s-sync")
    assert _wait_for_trace(db_sync)["final_action"] == "escalate"  # c1 timeout: the old deadlock

    db_async, cam_async = _single_thread_swarm(tmp_path / "async", async_frames=True)
    cam_async.publish_image_path(p, session_id="s-async")
    assert _wait_for_trace(db_async)["final_action"] == "log"
    assert db_async.list_events()[0]["item_id"] == "4471-B"
