"""Automated tests for Review UI navigation persistence, escalation resolution, and Trace Inspector."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import cv2
import numpy as np
from review.app import NAV_OPTIONS, save_feedback_example
from streamlit.testing.v1 import AppTest
from swarm_common.config import REPO_ROOT
from swarm_common.db import SwarmDatabase


def _seed_review_db(tmp_path: Path) -> tuple[Path, Path, str, int]:
    db_path = tmp_path / "review_test.db"
    fb_dir = tmp_path / "feedback"
    crop_path = tmp_path / "sample_crop.jpg"
    cv2.imwrite(str(crop_path), np.full((32, 32, 3), 180, dtype=np.uint8))

    trace_id = str(uuid.uuid4())
    db = SwarmDatabase(str(db_path))
    db.record_trace(
        trace_id=trace_id,
        frame_ts="2026-12-17T10:00:00Z",
        session_id="ui-sess-1",
        c1_msg={"payload": {"detections": [{"bbox": [10, 10, 42, 42], "confidence": 0.96}]}},
        c2_msg={"payload": {"matches": [{"catalog_id": "unknown", "similarity": 0.45}]}},
        c3_msg={"payload": {"decision": {"action": "escalate", "confidence": 0.95, "reason": "Unknown"}}},
        final_action="escalate",
        latency_ms=14.2,
    )
    esc_id = db.record_escalation(
        trace_id=trace_id,
        stage="child2",
        reason="All detected objects returned unknown similarity",
        crop_refs=[str(crop_path)],
        trace={"c1": {"detections": []}, "c2": {"matches": []}},
        mother_description="Metal coupling with blue anodized collar",
    )
    db.close()
    return db_path, fb_dir, trace_id, esc_id


def test_save_feedback_example_writes_json_and_crop(tmp_path: Path) -> None:
    crop_path = tmp_path / "crop.jpg"
    cv2.imwrite(str(crop_path), np.zeros((16, 16, 3), dtype=np.uint8))
    esc = {
        "trace_id": "trace-fb-1",
        "stage": "child2",
        "reason": "Low similarity",
        "crop_refs_json": json.dumps([str(crop_path)]),
    }
    out_json = save_feedback_example(
        escalation=esc,
        catalog_id="4471-B",
        expected_action="log",
        notes="Confirmed blue collar",
        feedback_dir=tmp_path / "fb",
    )
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["resolved_catalog_id"] == "4471-B"
    assert data["expected_action"] == "log"
    assert data["notes"] == "Confirmed blue collar"
    assert (tmp_path / "fb" / "trace-fb-1_crop0.jpg").exists()


def test_review_ui_navigation_persists_across_reruns(tmp_path: Path, monkeypatch) -> None:
    db_path, fb_dir, _tid, _esc_id = _seed_review_db(tmp_path)
    monkeypatch.setenv("SWARM_DB_DSN", str(db_path))
    monkeypatch.setenv("SWARM_FEEDBACK_DIR", str(fb_dir))

    app_file = str(REPO_ROOT / "review" / "app.py")
    at = AppTest.from_file(app_file).run()
    assert not at.exception
    assert at.radio("active_view").value == "Escalation Review"

    # Switch to Resolved & Trace Inspector, change trace selection, verify navigation does NOT reset.
    at.radio("active_view").set_value("Resolved & Trace Inspector").run()
    assert not at.exception
    assert at.radio("active_view").value == "Resolved & Trace Inspector"

    # Switch to Events, Alerts & Orders and rerun.
    at.radio("active_view").set_value("Events, Alerts & Orders").run()
    assert not at.exception
    assert at.radio("active_view").value == "Events, Alerts & Orders"

    # Trigger another widget change while on Resolved & Trace Inspector -> must stay there.
    at.radio("active_view").set_value(NAV_OPTIONS[1]).run()
    at.selectbox("inspected_trace_id").select_index(0).run()
    assert not at.exception
    assert at.radio("active_view").value == "Resolved & Trace Inspector"


def test_review_ui_resolves_escalation_and_inspects_trace_json(tmp_path: Path, monkeypatch) -> None:
    db_path, fb_dir, trace_id, esc_id = _seed_review_db(tmp_path)
    monkeypatch.setenv("SWARM_DB_DSN", str(db_path))
    monkeypatch.setenv("SWARM_FEEDBACK_DIR", str(fb_dir))

    at = AppTest.from_file(str(REPO_ROOT / "review" / "app.py")).run()
    assert not at.exception
    assert at.metric[0].value == "1"  # Open Escalations
    assert at.metric[1].value == "0"  # Resolved Escalations

    at.selectbox(f"cat_{esc_id}").set_value("4471-B")
    at.selectbox(f"act_{esc_id}").set_value("log")
    at.text_input(f"note_{esc_id}").set_value("Verified unit matches 4471-B")
    at.button(f"btn_{esc_id}").click().run()

    assert not at.exception
    assert at.radio("active_view").value == "Escalation Review"
    assert at.metric[0].value == "0"
    assert at.metric[1].value == "1"

    fb_file = fb_dir / f"{trace_id}.json"
    assert fb_file.exists()
    fb_data = json.loads(fb_file.read_text(encoding="utf-8"))
    assert fb_data["resolved_catalog_id"] == "4471-B"
    assert fb_data["notes"] == "Verified unit matches 4471-B"

    db = SwarmDatabase(str(db_path))
    try:
        resolved = db.list_escalations("resolved")
        assert len(resolved) == 1
        assert resolved[0]["resolved_catalog_id"] == "4471-B"
        # Preserves Mother's image description instead of overwriting with reviewer notes.
        assert resolved[0]["mother_description"] == "Metal coupling with blue anodized collar"
    finally:
        db.close()

    # Verify Resolved Escalations and Trace JSON Inspector view renders cleanly.
    at.radio("active_view").set_value("Resolved & Trace Inspector").run()
    assert not at.exception
    assert any("Resolved Escalations" in sub.value for sub in at.subheader)
    assert any("Trace JSON Inspector" in sub.value for sub in at.subheader)
    assert len(at.json) >= 2
