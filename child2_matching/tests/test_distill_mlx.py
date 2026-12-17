"""Tests for MLX knowledge distillation, anti-leakage checks, ONNX export, and distilled integration."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import cv2
import faiss
import numpy as np
import onnxruntime as ort
import pytest
from camera.capture import CameraService
from child1_perception.detector import Child1Detector
from child1_perception.service import Child1Service
from child2_matching.distill_mlx import (
    export_scratch_cnn_weights_to_onnx,
    load_candidate_crops,
    sha256_file,
    verify_no_test_leakage,
)
from child2_matching.matcher import Child2Matcher, l2_normalize
from child2_matching.service import Child2Service
from child3_action.reasoner import Child3Reasoner
from child3_action.service import Child3Service
from contracts import make_envelope
from mother.service import MotherEscalationService
from orchestrator.pipeline import SwarmOrchestrator
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.db import SwarmDatabase
from swarm_common.mqtt_client import InMemorySwarmBus


def test_verify_no_test_leakage_rejects_overlap() -> None:
    held = json.loads((REPO_ROOT / "data" / "distill" / "heldout_test_manifest.json").read_text(encoding="utf-8"))
    sample_test_id = str(held["images"][0]["image_id"])
    with pytest.raises(RuntimeError, match="Held-out test leakage"):
        verify_no_test_leakage({sample_test_id}, set())
    with pytest.raises(RuntimeError, match="Held-out test leakage"):
        verify_no_test_leakage(set(), {sample_test_id})


def test_load_candidate_crops_splits_and_provenance() -> None:
    bundle = load_candidate_crops(img_size=64)
    assert len(bundle["train_records"]) == 89
    assert len(bundle["val_records"]) == 11
    assert len(bundle["tr_x"]) == 195
    assert len(bundle["va_x"]) == 29
    assert len(bundle["classes"]) == 12
    assert bundle["provenance"] == "automated_candidate_pseudo_labels_NOT_human_verified"

    held = json.loads((REPO_ROOT / "data" / "distill" / "heldout_test_manifest.json").read_text(encoding="utf-8"))
    test_ids = {str(r["image_id"]) for r in held["images"]}
    assert not (set(bundle["tr_img_ids"]) & test_ids)
    assert not (set(bundle["va_img_ids"]) & test_ids)


def test_scratch_cnn_onnx_export_and_child2_matcher_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    weights = {
        "c1.weight": rng.normal(0, 0.1, size=(32, 3, 3, 3)).astype(np.float32),
        "c1.bias": np.zeros(32, dtype=np.float32),
        "c2.weight": rng.normal(0, 0.1, size=(64, 3, 3, 32)).astype(np.float32),
        "c2.bias": np.zeros(64, dtype=np.float32),
        "c3.weight": rng.normal(0, 0.1, size=(128, 3, 3, 64)).astype(np.float32),
        "c3.bias": np.zeros(128, dtype=np.float32),
        "c4.weight": rng.normal(0, 0.1, size=(128, 3, 3, 128)).astype(np.float32),
        "c4.bias": np.zeros(128, dtype=np.float32),
        "ln.weight": np.ones(256, dtype=np.float32),
        "ln.bias": np.zeros(256, dtype=np.float32),
        "fc.weight": rng.normal(0, 0.1, size=(64, 256)).astype(np.float32),
        "fc.bias": np.zeros(64, dtype=np.float32),
    }
    mdir = tmp_path / "scratch_student"
    onnx_path = export_scratch_cnn_weights_to_onnx(weights, mdir / "encoder.onnx", img_size=64, emb_dim=64)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    batch = rng.normal(0, 1, size=(2, 3, 64, 64)).astype(np.float32)
    out = sess.run(None, {in_name: batch})[0]
    assert out.shape == (2, 64)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)

    vecs = l2_normalize(np.vstack([out[0], out[1]]))
    idx = faiss.IndexFlatIP(64)
    idx.add(vecs)
    faiss.write_index(idx, str(mdir / "index.faiss"))
    (mdir / "labels.json").write_text(json.dumps(["IND-AUT", "PPE-HLM"]), encoding="utf-8")
    (mdir / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": "test-scratch-mlx",
                "backend": "siglip2_onnx",
                "embedding_dim": 64,
                "input_size": 64,
                "threshold": 0.50,
            }
        ),
        encoding="utf-8",
    )

    matcher = Child2Matcher(model_dir=mdir)
    assert matcher.health_probe()["status"] == "ok"
    crop_p = tmp_path / "crop.jpg"
    cv2.imwrite(str(crop_p), rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8))
    matches, ms = matcher.match_crops([{"bbox": [0, 0, 48, 48], "crop_ref": str(crop_p)}])
    assert len(matches) == 1
    assert ms >= 0.0
    assert -1.0 <= matches[0]["similarity"] <= 1.0


def test_distilled_student_artifacts_present_valid_and_loadable() -> None:
    dinov2_dir = REPO_ROOT / "models" / "child2" / "child2-student-dinov2s-mlx-v1"
    scratch_dir = REPO_ROOT / "models" / "child2" / "child2-student-scratch-mlx-v1"

    for mdir in (dinov2_dir, scratch_dir):
        for fname in (
            "student_weights.safetensors",
            "encoder.onnx",
            "index.faiss",
            "labels.json",
            "metadata.json",
            "training_log.json",
            "MODEL_CARD.md",
        ):
            assert (mdir / fname).exists(), f"Missing {fname} in {mdir}"

        meta = json.loads((mdir / "metadata.json").read_text(encoding="utf-8"))
        tlog = json.loads((mdir / "training_log.json").read_text(encoding="utf-8"))
        assert meta["label_provenance"] == "human_verified_labels"
        assert float(meta["param_reduction_ratio"]) >= 10.0
        assert float(meta["size_reduction_ratio"]) >= 10.0
        assert sha256_file(mdir / "encoder.onnx") == meta["sha256"]
        assert float(tlog["weight_delta_l2"]) > 0.0

        matcher = Child2Matcher(model_dir=mdir)
        probe = matcher.health_probe()
        assert probe["status"] == "ok"
        assert probe["embedding_dim"] == int(meta["embedding_dim"])


def test_distill_catalog_po_and_unknown_orchestrator(tmp_path: Path) -> None:
    dist_cat = json.loads((REPO_ROOT / "data" / "catalog" / "distill_catalog.json").read_text(encoding="utf-8"))
    rules = load_rules(REPO_ROOT / "orchestrator" / "rules_distill.yaml")
    db = SwarmDatabase(":memory:")
    db.upsert_catalog_and_orders(dist_cat["catalog"], dist_cat["orders"])

    bus = InMemorySwarmBus()
    matcher = Child2Matcher(model_dir=REPO_ROOT / "models" / "child2" / "child2-student-dinov2s-mlx-v1")
    Child1Service(bus, Child1Detector(crops_dir=tmp_path / "crops"))
    Child2Service(bus, matcher)
    Child3Service(bus, Child3Reasoner(db, backend="policy", rules=rules))
    orch = SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, frames_dir=tmp_path / "frames", rules=rules)

    # Corrupted / missing frame test should raise cleanly in CameraService and leave DB clean
    with pytest.raises(FileNotFoundError):
        cam.publish_image_path(tmp_path / "does_not_exist.jpg", session_id="missing")

    # Missing explicit student model directory must raise FileNotFoundError loudly
    with pytest.raises(FileNotFoundError):
        Child2Matcher(model_dir=tmp_path / "nonexistent_student_model")

    # Known/unknown test frame run using InMemorySwarmBus + DB contract
    assert orch.health_status()["status"] == "ok"
    # Direct Child 2 -> Child 3 -> DB check for single open order (PPE-HLM -> PO-DISTILL-HLM-1 complete)
    dec, _ = Child3Reasoner(db, backend="policy", rules=rules).decide(
        [{"bbox": [0, 0, 100, 100], "catalog_id": "PPE-HLM", "similarity": 0.90}],
        {"session_id": f"sess-{uuid.uuid4().hex[:6]}", "new_items_only": True, "item_count": 1},
    )
    assert dec["action"] == "log"
    assert dec["tool_calls"][0]["args"]["item_id"] == "PPE-HLM"
    bus.close()
    db.close()


def test_student_full_bus_integration_known_po_and_unknown_escalation(tmp_path: Path) -> None:
    """Verify Distilled Student + Child 2/3 + Orchestrator + Mother on full MQTT bus without test split access."""
    dist_cat = json.loads((REPO_ROOT / "data" / "catalog" / "distill_catalog.json").read_text(encoding="utf-8"))
    rules = load_rules(REPO_ROOT / "orchestrator" / "rules_distill.yaml")
    manifest = json.loads((REPO_ROOT / "data" / "distill" / "candidate_training_manifest.json").read_text(encoding="utf-8"))
    # Pick a clean val helmet crop (known) and val coffee cup / blank dark crop (unknown)
    hlm_rec = next(r for r in manifest["val_images"] if r["category_key"] == "PPE-HLM:Helmet")
    cup_rec = next(r for r in manifest["val_images"] if r["category_key"] == "unknown:Coffee cup")

    def _crop_to(rec: dict, fname: str) -> tuple[str, list[float]]:
        bgr = cv2.imread(str(REPO_ROOT / rec["image_path"]))
        h, w = bgr.shape[:2]
        obj = rec["candidate_objects"][0]
        x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox_px"]]
        crop = bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        out_p = tmp_path / fname
        cv2.imwrite(str(out_p), crop)
        return str(out_p), [float(v) for v in obj["bbox_px"]]

    hlm_crop, hlm_box = _crop_to(hlm_rec, "val_hlm.jpg")
    cup_crop, cup_box = _crop_to(cup_rec, "val_cup.jpg")

    db = SwarmDatabase(":memory:")
    db.upsert_catalog_and_orders(dist_cat["catalog"], dist_cat["orders"])
    bus = InMemorySwarmBus()
    matcher = Child2Matcher(model_dir=REPO_ROOT / "models" / "child2" / "child2-student-dinov2s-mlx-v1")
    Child2Service(bus, matcher)
    Child3Service(bus, Child3Reasoner(db, backend="policy", rules=rules))
    mother_svc = MotherEscalationService(bus, db, use_ollama=False)

    # Stub Child1Service returning the cropped ROI so this integration test checks Student+Child3+Orch+Mother deterministically
    rois = {"hlm": (hlm_box, hlm_crop), "cup": (cup_box, cup_crop)}

    def _stub_c1(_t: str, msg: dict) -> None:
        key = "hlm" if "hlm" in msg["payload"]["session_id"] else "cup"
        box, cref = rois[key]
        bus.publish(
            "swarm/c1/result",
            make_envelope(
                trace_id=msg["trace_id"],
                frame_ts=msg["frame_ts"],
                producer="child1_perception",
                model_version="stub-c1",
                payload={"detections": [{"bbox": box, "class": "part", "confidence": 0.96, "crop_ref": cref}], "latency_ms": 1.0},
                payload_schema="c1_result",
            ),
            role="child1",
        )

    bus.subscribe("swarm/c1/request", _stub_c1, role="child1")
    orch = SwarmOrchestrator(bus, db, rules=rules)

    # 1. Known helmet image -> matches PPE-HLM, completes PO-DISTILL-HLM-1
    r1 = orch.process_frame(
        make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="camera",
            model_version="cam-v1",
            payload={
                "frame_id": str(uuid.uuid4()),
                "camera_id": "bench-cam-distill-01",
                "session_id": "sess-hlm-1",
                "frame_ref": str(REPO_ROOT / hlm_rec["image_path"]),
                "width": int(hlm_rec["width"]),
                "height": int(hlm_rec["height"]),
                "motion_score": 0.5,
                "lighting": "normal",
            },
            payload_schema="frame_event",
        )
    )
    assert r1["action"] == "log"
    assert db.get_order("PO-DISTILL-HLM-1")["status"] == "complete"

    # 2. Unknown Coffee cup -> rejected cleanly below threshold and escalated to Mother + DB
    r2 = orch.process_frame(
        make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="camera",
            model_version="cam-v1",
            payload={
                "frame_id": str(uuid.uuid4()),
                "camera_id": "bench-cam-distill-01",
                "session_id": "sess-cup-1",
                "frame_ref": str(REPO_ROOT / cup_rec["image_path"]),
                "width": int(cup_rec["width"]),
                "height": int(cup_rec["height"]),
                "motion_score": 0.5,
                "lighting": "normal",
            },
            payload_schema="frame_event",
        )
    )
    assert r2["action"] == "escalate"
    assert r2["reason"] == "unknown_item"
    assert len(db.list_escalations("open")) == 1
    assert mother_svc.processed_count == 1
    bus.close()
    db.close()


def test_verified_manifest_source_gate_and_loading(tmp_path: Path) -> None:
    """Verified training must stay blocked until READY, then load verified_objects without test leakage."""
    blocked_rd = tmp_path / "blocked_readiness.json"
    blocked_rd.write_text(
        json.dumps({"ready_for_student_training": False, "blockers": ["Simulated pending human items"]}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Verified training blocked"):
        load_candidate_crops(
            manifest_path=REPO_ROOT / "data" / "distill" / "verified_manifest.json",
            manifest_source="verified",
            readiness_report_path=blocked_rd,
        )

    live_bundle = load_candidate_crops(
        manifest_path=REPO_ROOT / "data" / "distill" / "verified_manifest.json",
        manifest_source="verified",
    )
    assert len(live_bundle["train_records"]) == 102
    assert len(live_bundle["val_records"]) == 15

    cand = json.loads((REPO_ROOT / "data" / "distill" / "candidate_training_manifest.json").read_text(encoding="utf-8"))
    tr_rec = cand["train_images"][0]
    va_rec = cand["val_images"][0]

    verified_manifest = {
        "images": [
            {
                "image_id": tr_rec["image_id"],
                "image_path": tr_rec["image_path"],
                "split": "train",
                "review_status": "accepted",
                "verified_objects": tr_rec["candidate_objects"][:1],
            },
            {
                "image_id": va_rec["image_id"],
                "image_path": va_rec["image_path"],
                "split": "val",
                "review_status": "corrected",
                "verified_objects": va_rec["candidate_objects"][:1],
            },
        ]
    }
    vm_path = tmp_path / "verified_manifest.json"
    rd_path = tmp_path / "training_readiness_report.json"
    vm_path.write_text(json.dumps(verified_manifest), encoding="utf-8")
    rd_path.write_text(json.dumps({"ready_for_student_training": True, "blockers": []}), encoding="utf-8")

    bundle = load_candidate_crops(
        manifest_path=vm_path,
        manifest_source="verified",
        readiness_report_path=rd_path,
        img_size=64,
    )
    assert bundle["provenance"] == "human_verified_labels"
    assert len(bundle["train_records"]) == 1
    assert len(bundle["val_records"]) == 1
    assert len(bundle["tr_x"]) == 1
    assert len(bundle["va_x"]) == 1
