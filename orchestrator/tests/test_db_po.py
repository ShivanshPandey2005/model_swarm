"""Tests for transactional purchase order consistency, idempotency, failures, and least privilege."""

from __future__ import annotations

import uuid
from pathlib import Path

import cv2
import pytest
from camera.capture import CameraService
from child1_perception.detector import Child1Detector
from child1_perception.service import Child1Service
from child1_perception.train import export_laptop_saliency_onnx
from child2_matching.build_index import build_index
from child2_matching.matcher import Child2Matcher
from child2_matching.service import Child2Service
from child3_action.reasoner import Child3Reasoner
from child3_action.service import Child3Service
from child3_action.tools import SwarmTools
from data.prepare_dataset import load_catalog, render_bench_frame, synthesize_bench_dataset
from orchestrator.pipeline import SwarmOrchestrator
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.db import DatabaseUnavailableError, SwarmDatabase
from swarm_common.mqtt_client import InMemorySwarmBus


def test_partial_and_complete_receipts_update_orders_consistently() -> None:
    db = SwarmDatabase(":memory:")

    # 4471-A starts at expected=3, received=1, status='open' (PO-2026-4470).
    res1 = db.record_receiving_event(
        item_id="4471-A",
        event_type="partial_received",
        note="Second unit arrived",
        trace_id=str(uuid.uuid4()),
        quantity=1,
    )
    assert res1["order_updated"] is True
    assert res1["received_qty"] == 2
    assert res1["status"] == "open"
    po_4470 = db.get_order("PO-2026-4470")
    assert po_4470 is not None
    assert po_4470["received_qty"] == 2
    assert po_4470["status"] == "open"

    # Third unit completes PO-2026-4470 cleanly.
    res2 = db.record_receiving_event(
        item_id="4471-A",
        event_type="received",
        note="Final unit completed PO",
        trace_id=str(uuid.uuid4()),
        quantity=1,
    )
    assert res2["received_qty"] == 3
    assert res2["status"] == "complete"
    po_4470_done = db.get_order("PO-2026-4470")
    assert po_4470_done is not None
    assert po_4470_done["received_qty"] == 3
    assert po_4470_done["status"] == "complete"
    assert db.get_open_orders("4471-A") == []


def test_orchestrator_complete_receipt_then_unexpected_alert(tmp_path: Path) -> None:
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
    SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, frames_dir=tmp_path / "frames", rules=rules)

    cat = load_catalog()
    img, _ = render_bench_frame([cat[0]], seed=55)
    p = tmp_path / "p4471b.jpg"
    cv2.imwrite(str(p), img)

    # First arrival of 4471-B receives and completes PO-2026-4471.
    cam.publish_image_path(p, session_id="s-po-1")
    po = db.get_order("PO-2026-4471")
    assert po is not None
    assert po["received_qty"] == 1
    assert po["status"] == "complete"

    # Next arrival in a new session finds no open PO and alerts rather than over-receiving.
    cam.reset_motion_state()
    cam.publish_image_path(p, session_id="s-po-2")
    alerts = db.list_alerts()
    assert len(alerts) == 1
    assert "no open order" in alerts[0]["message"].lower()


def test_duplicate_events_do_not_double_increment_orders() -> None:
    db = SwarmDatabase(":memory:")
    tid = str(uuid.uuid4())

    first = db.record_receiving_event(
        item_id="4471-A",
        event_type="partial_received",
        note="Unit 2",
        trace_id=tid,
        quantity=1,
    )
    second = db.record_receiving_event(
        item_id="4471-A",
        event_type="partial_received",
        note="Unit 2 retry",
        trace_id=tid,
        quantity=1,
    )
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert second["order_updated"] is False
    assert len(db.list_events()) == 1
    po = db.get_order("PO-2026-4470")
    assert po is not None
    assert po["received_qty"] == 2

    # Insert-only log_event is also idempotent per trace_id.
    le1 = db.log_event("8820-K", "inspected", "Hold check", trace_id="trace-dup-log")
    le2 = db.log_event("8820-K", "inspected", "Hold check retry", trace_id="trace-dup-log")
    assert le1["duplicate"] is False
    assert le2["duplicate"] is True


def test_invalid_quantities_hold_and_ambiguous_orders_fail_safely() -> None:
    db = SwarmDatabase(":memory:")

    for bad_qty in (0, -3, True, 99):
        with pytest.raises(ValueError):
            db.record_receiving_event(
                item_id="4471-A",
                event_type="partial_received",
                note="bad qty",
                trace_id=str(uuid.uuid4()),
                quantity=bad_qty,  # type: ignore[arg-type]
            )

    # Hold order (8820-K) and ambiguous open orders (7750-R) must be rejected cleanly.
    with pytest.raises(ValueError, match="No open purchase order"):
        db.record_receiving_event(
            item_id="8820-K",
            event_type="received",
            note="hold item",
            trace_id=str(uuid.uuid4()),
            quantity=1,
        )
    with pytest.raises(ValueError, match="Ambiguous open orders"):
        db.record_receiving_event(
            item_id="7750-R",
            event_type="partial_received",
            note="ambiguous",
            trace_id=str(uuid.uuid4()),
            quantity=1,
        )

    assert db.list_events() == []
    po = db.get_order("PO-2026-4470")
    assert po is not None
    assert po["received_qty"] == 1
    assert po["status"] == "open"


def test_transaction_rollback_on_database_failures() -> None:
    db = SwarmDatabase(":memory:")

    # Inject mid-transaction failure after INSERT INTO events and before UPDATE orders commits.
    db.set_fail_after_event_insert(True)
    with pytest.raises(DatabaseUnavailableError, match="Simulated failure"):
        db.record_receiving_event(
            item_id="4471-B",
            event_type="received",
            note="Should roll back completely",
            trace_id=str(uuid.uuid4()),
            quantity=1,
        )
    assert db.list_events() == []
    po = db.get_order("PO-2026-4471")
    assert po is not None
    assert po["received_qty"] == 0
    assert po["status"] == "open"

    # Full outage cleanly raises DatabaseUnavailableError.
    db.set_disconnected(True)
    with pytest.raises(DatabaseUnavailableError):
        db.record_receiving_event(
            item_id="4471-B",
            event_type="received",
            note="Disconnected",
            trace_id=str(uuid.uuid4()),
            quantity=1,
        )


def test_least_privilege_grants_and_child3_tool_surface() -> None:
    init_sql = (REPO_ROOT / "deploy" / "postgres" / "init.sql").read_text(encoding="utf-8")
    assert "GRANT SELECT ON catalog, orders TO swarm_child3;" in init_sql
    assert "GRANT INSERT ON events, alerts TO swarm_child3;" in init_sql
    assert "UPDATE ON orders TO swarm_child3" not in init_sql
    assert "ALL ON orders TO swarm_child3" not in init_sql

    # Child 3's SwarmTools interface exposes no PO mutation methods.
    assert not hasattr(SwarmTools, "record_receiving_event")
    assert not hasattr(SwarmTools, "update_order")
