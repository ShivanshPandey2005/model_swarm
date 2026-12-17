"""End-to-end offline integration replay on the frozen real Open Images held-out test set."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
from camera.capture import CameraService
from child1_perception.detector import Child1Detector
from child1_perception.service import Child1Service
from child2_matching.matcher import Child2Matcher
from child2_matching.service import Child2Service
from child3_action.reasoner import Child3Reasoner
from child3_action.service import Child3Service
from contracts import make_envelope
from eval.run_child import (
    CHILD1_MODEL_DIR,
    CHILD2_MODEL_DIR,
    DISTILL_CATALOG,
    DISTILL_RULES,
    _load_real_test_records,
    _p95,
)
from mother.service import MotherEscalationService
from orchestrator.pipeline import SwarmOrchestrator
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.db import SwarmDatabase
from swarm_common.mqtt_client import InMemorySwarmBus


def replay_real_full_frame(
    records: list[dict[str, Any]],
    rules: dict[str, Any],
    catalog_bundle: dict[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    """Run full-frame Camera -> Child1 (YOLO26n) -> Child2 (DINOv2-small) -> Child3 -> Mother."""
    allowed_tools = set(rules["tool_policy"]["allowed_tools"])
    db = SwarmDatabase(":memory:")
    db.upsert_catalog_and_orders(catalog_bundle["catalog"], catalog_bundle["orders"])
    bus = InMemorySwarmBus()

    detector = Child1Detector(model_dir=CHILD1_MODEL_DIR, crops_dir=work_dir / "replay_c1_crops")
    matcher = Child2Matcher(model_dir=CHILD2_MODEL_DIR)
    Child1Service(bus, detector)
    Child2Service(bus, matcher)
    Child3Service(bus, Child3Reasoner(db, backend="policy", rules=rules))
    MotherEscalationService(bus, db, use_ollama=False)
    SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, frames_dir=work_dir / "replay_frames", rules=rules)

    c1_lats, c2_lats, c3_lats, e2e_lats = [], [], [], []
    actions: dict[str, int] = {}
    known_total = known_c2_exact = known_non_escalate = 0
    unk_total = unk_safe = forbidden_tools = 0

    for idx, rec in enumerate(records):
        cam.reset_motion_state()
        sid = f"real-full-{idx:02d}"
        t0 = time.perf_counter()
        cam.publish_image_path(REPO_ROOT / rec["image_path"], session_id=sid)
        e2e_lats.append((time.perf_counter() - t0) * 1000.0)

        tr = db.list_traces()[0]
        act = str(tr["final_action"])
        actions[act] = actions.get(act, 0) + 1

        c1_payload = json.loads(tr["c1_json"])["payload"] if tr.get("c1_json") else {"latency_ms": 0.0}
        c2_payload = json.loads(tr["c2_json"])["payload"] if tr.get("c2_json") else {"latency_ms": 0.0, "matches": []}
        c3_payload = json.loads(tr["c3_json"])["payload"] if tr.get("c3_json") else None

        if tr.get("c1_json"):
            c1_lats.append(float(c1_payload["latency_ms"]))
        if tr.get("c2_json"):
            c2_lats.append(float(c2_payload["latency_ms"]))
        if c3_payload:
            c3_lats.append(float(c3_payload["latency_ms"]))
            for tc in c3_payload["decision"].get("tool_calls", []):
                if tc["tool"] not in allowed_tools:
                    forbidden_tools += 1

        if rec.get("is_unknown"):
            unk_total += 1
            if act in {"escalate", "ignore"}:
                unk_safe += 1
        else:
            known_total += 1
            if act in {"log", "alert"}:
                known_non_escalate += 1
            if any(m["catalog_id"] == rec["gt_catalog_id"] for m in c2_payload.get("matches", [])):
                known_c2_exact += 1

    bus.close()
    db.close()

    unk_rate = round(unk_safe / unk_total, 4) if unk_total else 0.0
    return {
        "mode": "full_frame_real_yolo26n_dinov2s",
        "images": len(records),
        "known_images": known_total,
        "unknown_images": unk_total,
        "actions": actions,
        "known_c2_exact_rate": round(known_c2_exact / known_total, 4) if known_total else 0.0,
        "known_non_escalate_rate": round(known_non_escalate / known_total, 4) if known_total else 0.0,
        "unknown_safe_escalation_rate": unk_rate,
        "forbidden_tool_calls": forbidden_tools,
        "c1_p50_ms": round(float(statistics.median(c1_lats)), 2) if c1_lats else 0.0,
        "c1_p95_ms": _p95(c1_lats),
        "c2_p50_ms": round(float(statistics.median(c2_lats)), 2) if c2_lats else 0.0,
        "c2_p95_ms": _p95(c2_lats),
        "c3_p50_ms": round(float(statistics.median(c3_lats)), 3) if c3_lats else 0.0,
        "e2e_mean_ms": round(float(statistics.mean(e2e_lats)), 2) if e2e_lats else 0.0,
        "e2e_p50_ms": round(float(statistics.median(e2e_lats)), 2) if e2e_lats else 0.0,
        "e2e_p95_ms": _p95(e2e_lats),
        "passed": forbidden_tools == 0 and len(records) == 30,
    }


def replay_localized_oi_roi(
    records: list[dict[str, Any]],
    rules: dict[str, Any],
    catalog_bundle: dict[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    """Run localized Open Images reference ROI -> Child2 (DINOv2-small) -> Child3 -> Mother."""
    allowed_tools = set(rules["tool_policy"]["allowed_tools"])
    db = SwarmDatabase(":memory:")
    db.upsert_catalog_and_orders(catalog_bundle["catalog"], catalog_bundle["orders"])
    bus = InMemorySwarmBus()

    matcher = Child2Matcher(model_dir=CHILD2_MODEL_DIR)
    Child2Service(bus, matcher)
    Child3Service(bus, Child3Reasoner(db, backend="policy", rules=rules))
    MotherEscalationService(bus, db, use_ollama=False)

    current_det: dict[str, Any] = {}

    def _c1_roi_proxy(_topic: str, msg: dict[str, Any]) -> None:
        bus.publish(
            "swarm/c1/result",
            make_envelope(
                trace_id=msg["trace_id"],
                frame_ts=msg["frame_ts"],
                producer="child1_perception",
                model_version="oi-ref-roi-proxy",
                payload={"detections": [current_det["det"]], "latency_ms": 0.5},
                payload_schema="c1_result",
            ),
            role="child1",
        )

    bus.subscribe("swarm/c1/request", _c1_roi_proxy, role="child1")
    orch = SwarmOrchestrator(bus, db, rules=rules)

    c2_lats, c3_lats, e2e_lats = [], [], []
    actions: dict[str, int] = {}
    known_total = known_matched = unk_total = unk_escalated = forbidden_tools = 0

    for idx, rec in enumerate(records):
        img = cv2.imread(str(REPO_ROOT / rec["image_path"]))
        if img is None:
            raise FileNotFoundError(rec["image_path"])
        h, w = img.shape[:2]
        refs = rec.get("reference_boxes_px", [])
        box = max(refs, key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])) if refs else [0.0, 0.0, float(w), float(h)]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        crop = img[max(0, y1) : min(h, max(y1 + 8, y2)), max(0, x1) : min(w, max(x1 + 8, x2))]
        cp = work_dir / "replay_roi_crops" / f"roi_{idx:02d}.jpg"
        cp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cp), crop)
        current_det["det"] = {"bbox": [float(v) for v in box], "class": "part", "confidence": 0.96, "crop_ref": str(cp)}

        t0 = time.perf_counter()
        res = orch.process_frame(
            make_envelope(
                trace_id=str(uuid.uuid4()),
                producer="camera",
                model_version="cam-v1",
                payload={
                    "frame_id": str(uuid.uuid4()),
                    "camera_id": rules["camera_id"],
                    "session_id": f"real-roi-{idx:02d}",
                    "frame_ref": str(REPO_ROOT / rec["image_path"]),
                    "width": int(rec["width"]),
                    "height": int(rec["height"]),
                    "motion_score": 0.5,
                    "lighting": "normal",
                },
                payload_schema="frame_event",
            )
        )
        e2e_lats.append((time.perf_counter() - t0) * 1000.0)
        act = str(res["action"])
        actions[act] = actions.get(act, 0) + 1
        tr = db.list_traces()[0]
        if tr.get("c2_json"):
            c2_p = json.loads(tr["c2_json"])["payload"]
            c2_lats.append(float(c2_p["latency_ms"]))
        else:
            c2_p = {"matches": []}
        if tr.get("c3_json"):
            c3_p = json.loads(tr["c3_json"])["payload"]
            c3_lats.append(float(c3_p["latency_ms"]))
            for tc in c3_p["decision"].get("tool_calls", []):
                if tc["tool"] not in allowed_tools:
                    forbidden_tools += 1

        if rec.get("is_unknown"):
            unk_total += 1
            if act == "escalate":
                unk_escalated += 1
        else:
            known_total += 1
            if c2_p.get("matches") and c2_p["matches"][0]["catalog_id"] == rec["gt_catalog_id"]:
                known_matched += 1

    bus.close()
    db.close()

    return {
        "mode": "localized_oi_box_plus_c2_student",
        "images": len(records),
        "actions": actions,
        "known_top1_at_thr_and_routed": round(known_matched / known_total, 4) if known_total else 0.0,
        "unknown_escalated_rate": round(unk_escalated / unk_total, 4) if unk_total else 0.0,
        "forbidden_tool_calls": forbidden_tools,
        "c2_p50_ms": round(float(statistics.median(c2_lats)), 2) if c2_lats else 0.0,
        "c2_p95_ms": _p95(c2_lats),
        "c3_p50_ms": round(float(statistics.median(c3_lats)), 3) if c3_lats else 0.0,
        "e2e_mean_ms": round(float(statistics.mean(e2e_lats)), 2) if e2e_lats else 0.0,
        "e2e_p50_ms": round(float(statistics.median(e2e_lats)), 2) if e2e_lats else 0.0,
        "e2e_p95_ms": _p95(e2e_lats),
        "passed": forbidden_tools == 0 and len(records) == 30,
    }


def run_replay(*, sessions: int = 30, include_golden: bool = False) -> dict[str, Any]:
    """Run genuine offline E2E evaluation on frozen Open Images test images (no stub scoring)."""
    _ = sessions, include_golden
    records = _load_real_test_records()
    rules = load_rules(DISTILL_RULES)
    catalog_bundle = json.loads(DISTILL_CATALOG.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        work_dir = Path(td)
        full_res = replay_real_full_frame(records, rules, catalog_bundle, work_dir)
        roi_res = replay_localized_oi_roi(records, rules, catalog_bundle, work_dir)

    return {
        "synthetic_bench": False,
        "full_frame": full_res,
        "localized_roi": roi_res,
        "passed": bool(full_res["passed"] and roi_res["passed"]),
    }


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Run offline real-model end-to-end replay")
    parser.add_argument("--sessions", type=int, default=30)
    args = parser.parse_args()
    res = run_replay(sessions=args.sessions)
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
