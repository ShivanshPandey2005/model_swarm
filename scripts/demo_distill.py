"""Reproducible offline demo scenarios for the MLX-distilled Child 2 student in model_swarm."""

from __future__ import annotations

import json
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from camera.capture import CameraService  # noqa: E402
from child1_perception.detector import Child1Detector  # noqa: E402
from child2_matching.matcher import Child2Matcher  # noqa: E402
from child2_matching.service import Child2Service  # noqa: E402
from child3_action.reasoner import Child3Reasoner  # noqa: E402
from child3_action.service import Child3Service  # noqa: E402
from child3_action.tools import RuleViolationError, validate_tool_call  # noqa: E402
from contracts import make_envelope  # noqa: E402
from mother.service import MotherEscalationService  # noqa: E402
from orchestrator.pipeline import SwarmOrchestrator  # noqa: E402
from swarm_common.config import REPO_ROOT, load_rules  # noqa: E402
from swarm_common.db import SwarmDatabase  # noqa: E402
from swarm_common.mqtt_client import InMemorySwarmBus  # noqa: E402


def run_demo_scenarios(*, seed: int = 42) -> dict[str, Any]:
    """Execute all 4 offline verification scenarios using the trained distilled student."""
    _ = seed
    student_dir = REPO_ROOT / "models" / "child2" / "child2-student-dinov2s-mlx-v1"
    rules = load_rules(REPO_ROOT / "orchestrator" / "rules_distill.yaml")
    dist_cat = json.loads((REPO_ROOT / "data" / "catalog" / "distill_catalog.json").read_text(encoding="utf-8"))
    ds_manifest = json.loads((REPO_ROOT / "data" / "distill" / "dataset_manifest.json").read_text(encoding="utf-8"))

    test_recs = [r for r in ds_manifest["images"] if r["split"] == "test"]
    # Pick 1 unseen known image (PPE-HLM:Helmet or IND-WHL:Wheel) and 1 unseen unknown image (Coffee cup)
    known_rec = next(r for r in test_recs if r["catalog_id"] == "PPE-HLM")
    unk_rec = next(r for r in test_recs if r["class_name"] == "Coffee cup")

    matcher = Child2Matcher(model_dir=student_dir)
    results: dict[str, Any] = {
        "student_version": matcher.model_version,
        "calibrated_threshold": rules["child2"]["similarity_threshold"],
        "scenarios": {},
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        db = SwarmDatabase(":memory:")
        db.upsert_catalog_and_orders(dist_cat["catalog"], dist_cat["orders"])
        bus = InMemorySwarmBus()
        Child2Service(bus, matcher)
        Child3Service(bus, Child3Reasoner(db, backend="policy", rules=rules))
        mother = MotherEscalationService(bus, db, use_ollama=False)

        active_crop: dict[str, Any] = {}

        def _c1_handler(_topic: str, msg: dict[str, Any]) -> None:
            bus.publish(
                "swarm/c1/result",
                make_envelope(
                    trace_id=msg["trace_id"],
                    frame_ts=msg["frame_ts"],
                    producer="child1_perception",
                    model_version="demo-roi-localizer",
                    payload={"detections": [active_crop["det"]], "latency_ms": 1.0},
                    payload_schema="c1_result",
                ),
                role="child1",
            )

        bus.subscribe("swarm/c1/request", _c1_handler, role="child1")
        orch = SwarmOrchestrator(bus, db, rules=rules)

        def _run_one(rec: dict[str, Any], tag: str) -> dict[str, Any]:
            img = cv2.imread(str(REPO_ROOT / rec["image_path"]))
            h, w = img.shape[:2]
            box = max(rec["reference_boxes_px"], key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            crop = img[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
            cp = tmp / f"{tag}.jpg"
            cv2.imwrite(str(cp), crop)
            active_crop["det"] = {
                "bbox": [float(v) for v in box],
                "class": "part",
                "confidence": 0.96,
                "crop_ref": str(cp),
            }
            return orch.process_frame(
                make_envelope(
                    trace_id=str(uuid.uuid4()),
                    producer="camera",
                    model_version="cam-v1",
                    payload={
                        "frame_id": str(uuid.uuid4()),
                        "camera_id": rules["camera_id"],
                        "session_id": f"demo-{tag}",
                        "frame_ref": str(REPO_ROOT / rec["image_path"]),
                        "width": int(rec["width"]),
                        "height": int(rec["height"]),
                        "motion_score": 0.5,
                        "lighting": "normal",
                    },
                    payload_schema="frame_event",
                )
            )

        # Scenario 1: Normal Known Part
        res_known = _run_one(known_rec, "known_hlm")
        order_hlm = db.get_order("PO-DISTILL-HLM-1")
        results["scenarios"]["1_normal_known_part"] = {
            "image_id": known_rec["image_id"],
            "gt_catalog_id": known_rec["catalog_id"],
            "orchestrator_action": res_known["action"],
            "matches": res_known.get("matches"),
            "order_after": {"order_id": order_hlm["order_id"], "status": order_hlm["status"], "received_qty": order_hlm["received_qty"]}
            if order_hlm
            else None,
        }

        # Scenario 2: Unknown Part Rejection & Mother Escalation
        res_unk = _run_one(unk_rec, "unknown_cup")
        esc_rows = db.list_escalations("open")
        results["scenarios"]["2_unknown_part"] = {
            "image_id": unk_rec["image_id"],
            "gt_category": unk_rec["class_name"],
            "orchestrator_action": res_unk["action"],
            "reason": res_unk.get("reason"),
            "open_escalations": len(esc_rows),
            "mother_descriptions": mother.processed_count,
        }

        # Scenario 3: Low-Confidence Fallback (blank ambiguous texture crop < threshold)
        low_p = tmp / "low_conf.jpg"
        cv2.imwrite(str(low_p), np.full((64, 64, 3), 127, dtype=np.uint8))
        active_crop["det"] = {"bbox": [0.0, 0.0, 64.0, 64.0], "class": "part", "confidence": 0.96, "crop_ref": str(low_p)}
        res_low = orch.process_frame(
            make_envelope(
                trace_id=str(uuid.uuid4()),
                producer="camera",
                model_version="cam-v1",
                payload={
                    "frame_id": str(uuid.uuid4()),
                    "camera_id": rules["camera_id"],
                    "session_id": "demo-lowconf",
                    "frame_ref": str(low_p),
                    "width": 64,
                    "height": 64,
                    "motion_score": 0.5,
                    "lighting": "low_light",
                },
                payload_schema="frame_event",
            )
        )
        results["scenarios"]["3_low_confidence_fallback"] = {
            "orchestrator_action": res_low["action"],
            "reason": res_low.get("reason"),
            "escalations_total": len(db.list_escalations("open")),
        }

        # Scenario 4: Failure Cases (corrupt 0-byte image, missing model, invalid tool prediction)
        corrupt_p = tmp / "corrupt.jpg"
        corrupt_p.write_bytes(b"")
        cam = CameraService(bus, frames_dir=tmp / "cam", rules=rules)
        det = Child1Detector(model_dir=REPO_ROOT / "models" / "child1" / "child1-yolo26n-oi-v1", crops_dir=tmp / "c1")
        corrupt_err = ""
        try:
            det.detect_and_crop(str(corrupt_p), "demo-corrupt")
        except FileNotFoundError as exc:
            corrupt_err = f"{type(exc).__name__}: {exc}"

        missing_err = ""
        try:
            Child2Matcher(model_dir=tmp / "missing_student")
        except FileNotFoundError as exc:
            missing_err = f"{type(exc).__name__}"

        bad_tool_err = ""
        try:
            validate_tool_call({"tool": "exec_sql", "args": {"q": "DROP TABLE orders"}}, rules)
        except RuleViolationError as exc:
            bad_tool_err = str(exc)

        cam.close() if hasattr(cam, "close") else None
        results["scenarios"]["4_failure_cases"] = {
            "corrupted_image_handled": bool(corrupt_err),
            "corrupted_detail": corrupt_err,
            "missing_model_handled": bool(missing_err),
            "invalid_tool_rejected": bool(bad_tool_err),
            "invalid_tool_detail": bad_tool_err,
        }
        bus.close()
        db.close()
    return results


def main() -> None:  # pragma: no cover
    out = run_demo_scenarios()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
