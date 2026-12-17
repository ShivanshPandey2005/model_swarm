"""Tests for mother pre-labeling, non-overwrite guarantee, error rate, and escalation service."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from contracts import make_envelope
from data.prepare_dataset import load_catalog, render_bench_frame
from mother.label import compute_label_error_rate, prelabel_image
from mother.match_pairs import audit_crop_counts
from mother.service import MotherEscalationService
from swarm_common.db import SwarmDatabase
from swarm_common.mqtt_client import InMemorySwarmBus


def test_prelabel_writes_once_without_overwriting(tmp_path: Path) -> None:
    import cv2

    cat = load_catalog()[0]
    img, _ = render_bench_frame([cat], seed=7)
    img_path = tmp_path / "bench.jpg"
    cv2.imwrite(str(img_path), img)

    out_path = prelabel_image(img_path, use_ollama=False)
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(data["objects"]) >= 1

    sentinel = {"custom": "keep-me"}
    out_path.write_text(json.dumps(sentinel), encoding="utf-8")
    prelabel_image(img_path, use_ollama=False, overwrite=False)
    assert json.loads(out_path.read_text(encoding="utf-8")) == sentinel


def test_label_error_rate_and_crop_audit(tmp_path: Path) -> None:
    pred = [{"objects": [{"class": "part", "bbox": [10, 10, 100, 100]}]}]
    gt = [{"objects": [{"class": "part", "bbox": [12, 12, 102, 102]}]}]
    assert compute_label_error_rate(pred, gt) == 0.0

    needs_more = audit_crop_counts({"4471-B": [tmp_path / "a.jpg"] * 12, "8820-K": [tmp_path / "b.jpg"] * 25})
    assert needs_more == ["4471-B"]


def test_mother_escalation_listener_persists_record(tmp_path: Path) -> None:
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    svc = MotherEscalationService(bus, db, use_ollama=False)

    env = make_envelope(
        trace_id=str(uuid.uuid4()),
        producer="orchestrator",
        model_version="orch-1.0",
        payload={
            "stage": "child2",
            "reason": "Similarity below threshold",
            "crop_refs": [str(tmp_path / "crop.jpg")],
            "trace": {"c1": {"detections": []}},
            "mother_description": None,
            "status": "open",
        },
        payload_schema="escalation",
    )
    bus.publish("swarm/escalations", env, role="orchestrator")
    assert svc.processed_count == 1
    rows = db.list_escalations("open")
    assert len(rows) == 1
    assert "Similarity below threshold" in rows[0]["reason"]
