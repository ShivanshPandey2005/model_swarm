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


def test_mother_http_health_endpoint() -> None:
    import io

    from swarm_common.http_health import start_health_server

    class _ClosingBytesIO(io.BytesIO):
        def close(self) -> None:
            # Keep buffer readable after StreamRequestHandler.finish() closes wfile.
            self.flush()

    class _FakeSocket:
        def __init__(self, req_bytes: bytes) -> None:
            self._rfile = io.BytesIO(req_bytes)
            self.response = _ClosingBytesIO()

        def makefile(self, mode: str, *_args, **_kwargs):
            return self._rfile if "r" in mode else self.response

        def sendall(self, data: bytes) -> None:
            self.response.write(data)

        def close(self) -> None:
            return None

    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    svc = MotherEscalationService(bus, db, use_ollama=False)
    server = start_health_server(0, svc.health_status, host="127.0.0.1")
    try:
        sock_ok = _FakeSocket(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        server.RequestHandlerClass(sock_ok, ("127.0.0.1", 10001), server)
        raw_ok = sock_ok.response.getvalue().decode("utf-8")
        headers_ok, body_ok = raw_ok.split("\r\n\r\n", 1)
        assert "200 OK" in headers_ok
        assert "Content-Type: application/json" in headers_ok
        payload = json.loads(body_ok)
        assert payload["service"] == "mother"
        assert payload["status"] == "ok"
        assert payload["processed_count"] == 0

        sock_404 = _FakeSocket(b"GET /unknown HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        server.RequestHandlerClass(sock_404, ("127.0.0.1", 10002), server)
        assert "404" in sock_404.response.getvalue().decode("utf-8")
        assert svc.publish_health()["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        bus.close()
        db.close()


def test_mother_enriches_orchestrator_escalation_by_trace_id(tmp_path: Path) -> None:
    bus = InMemorySwarmBus()
    db = SwarmDatabase(":memory:")
    crop = tmp_path / "esc_crop.jpg"
    crop.write_bytes(b"fake-crop")
    tid = str(uuid.uuid4())

    # Simulate Orchestrator persisting an open escalation first while Mother was momentarily absent.
    orig_id = db.record_escalation(
        trace_id=tid,
        stage="child2",
        reason="Unknown item",
        crop_refs=[str(crop)],
        trace={"c1": {"detections": []}},
        mother_description=None,
    )

    svc = MotherEscalationService(bus, db, use_ollama=False)
    env = make_envelope(
        trace_id=tid,
        producer="orchestrator",
        model_version="orch-1.0",
        payload={
            "stage": "child2",
            "reason": "Unknown item",
            "crop_refs": [str(crop)],
            "trace": {"c1": {"detections": []}},
            "mother_description": None,
            "status": "open",
        },
        payload_schema="escalation",
    )
    bus.publish("swarm/escalations", env, role="orchestrator")

    rows = db.list_escalations("open")
    assert len(rows) == 1
    assert rows[0]["escalation_id"] == orig_id
    assert svc.processed_count == 1
    assert "esc_crop.jpg" in (rows[0]["mother_description"] or "")


def test_mother_ingest_feedback_validates_stages_and_preserves_models(tmp_path: Path) -> None:
    import hashlib

    import cv2
    import numpy as np
    import pytest
    from mother.ingest_feedback import ingest_feedback
    from swarm_common.config import REPO_ROOT

    fb_dir = tmp_path / "feedback"
    fb_dir.mkdir()
    staged_dir = tmp_path / "staged"

    img = np.full((32, 32, 3), 120, dtype=np.uint8)
    crop_a = fb_dir / "t1_crop0.jpg"
    cv2.imwrite(str(crop_a), img)

    valid_rec = {
        "trace_id": "t-valid-1",
        "stage": "child2",
        "reason": "Unknown similarity",
        "resolved_catalog_id": "4471-B",
        "expected_action": "log",
        "notes": "Verified blue collar coupling",
        "crops": [str(crop_a)],
        "resolved_at": "2026-12-17T10:00:00+00:00",
    }
    (fb_dir / "t-valid-1.json").write_text(json.dumps(valid_rec), encoding="utf-8")

    # Duplicate trace_id must be skipped.
    (fb_dir / "t-valid-1-dup.json").write_text(json.dumps(valid_rec), encoding="utf-8")

    # Explicitly unreviewed feedback must be rejected.
    unreviewed = {**valid_rec, "trace_id": "t-unreviewed", "review_status": "unreviewed"}
    (fb_dir / "t-unreviewed.json").write_text(json.dumps(unreviewed), encoding="utf-8")

    # Unknown catalog ID not in parts_catalog.json and bad JSON must be rejected.
    bad_cat = {**valid_rec, "trace_id": "t-badcat", "resolved_catalog_id": "NOPE-999"}
    (fb_dir / "t-badcat.json").write_text(json.dumps(bad_cat), encoding="utf-8")
    (fb_dir / "broken.json").write_text("{not-json", encoding="utf-8")

    prod_enc = REPO_ROOT / "models" / "child2" / "child2-dinov2s-v1" / "encoder.onnx"
    before_sha = hashlib.sha256(prod_enc.read_bytes()).hexdigest()

    summary = ingest_feedback(feedback_dir=fb_dir, out_dir=staged_dir)
    assert summary["scanned"] == 5
    assert summary["accepted"] == 1
    assert summary["rejected"] == 4
    assert summary["by_catalog_id"] == {"4471-B": 1}
    assert summary["production_models_modified"] is False
    assert (staged_dir / "crops" / "4471-B" / "t-valid-1_crop0.jpg").exists()
    manifest = json.loads((staged_dir / "staged_feedback.json").read_text(encoding="utf-8"))
    assert manifest["auto_train_triggered"] is False
    assert hashlib.sha256(prod_enc.read_bytes()).hexdigest() == before_sha

    with pytest.raises(ValueError, match="production models"):
        ingest_feedback(feedback_dir=fb_dir, out_dir=REPO_ROOT / "models" / "illegal_stage")
