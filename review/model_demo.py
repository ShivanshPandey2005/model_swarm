"""Model Demo: run one held-out photo through the trained swarm and explain every stage."""

from __future__ import annotations

import atexit
import json
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from swarm_common.config import REPO_ROOT

CHILD3_BACKENDS = {"policy": "Policy (default)", "mlx_lora": "LoRA (SmolLM2-135M)"}

_STOP_REASONS = {
    "no_detection": "Child 1 found nothing at or above the minimum confidence, so the frame is ignored.",
    "unknown_item": "Every match was below the Child 2 similarity threshold, so the part is treated as unknown "
    "and sent to a human instead of guessing.",
    "duplicate_scene_item": "This part was already handled in this session, so Child 3 is not asked again.",
    "no_motion": "Nothing moved in front of the camera, so the frame is skipped.",
}


class LoraWorker:
    """Persistent review.lora_worker subprocess; FAISS and the LoRA stack cannot share a process."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def generate(
        self, base_model: str, adapter_path: str | None, messages: list[dict[str, str]]
    ) -> str:
        from review.lora_worker import REPLY_PREFIX

        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = subprocess.Popen(
                    [sys.executable, "-m", "review.lora_worker"],
                    cwd=REPO_ROOT,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
            assert self._proc.stdin is not None and self._proc.stdout is not None
            req = {"base_model": base_model, "adapter_path": adapter_path, "messages": messages}
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            for line in self._proc.stdout:
                if line.startswith(REPLY_PREFIX):
                    reply = json.loads(line[len(REPLY_PREFIX) :])
                    if "error" in reply:
                        raise RuntimeError(f"LoRA worker: {reply['error']}")
                    return reply["raw"]
            raise RuntimeError("LoRA worker exited without replying")

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()


_LORA_WORKER = LoraWorker()
atexit.register(_LORA_WORKER.close)


# A known part that goes all the way through Child 3 and is logged against its order.
DEFAULT_FRAME_ID = "14be91e9e9170798"


def load_demo_records() -> list[dict[str, Any]]:
    from eval.run_child import _load_real_test_records

    return _load_real_test_records()


def webcam_record(image_bytes: bytes, work_dir: Path) -> dict[str, Any]:
    """Save one webcam snapshot (JPEG/PNG bytes from st.camera_input) and describe it like a test record.

    A webcam frame has no ground truth, so `gt_catalog_id` is None and the UI shows it as not labelled.
    """
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("webcam snapshot could not be decoded as an image")
    frame_id = f"webcam-{uuid.uuid4().hex[:12]}"
    out_dir = work_dir / "webcam"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{frame_id}.jpg"
    cv2.imwrite(str(path), img)
    return {
        "frame_id": frame_id,
        "image_path": str(path.resolve()),
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "is_unknown": False,
        "gt_catalog_id": None,
        "category_key": "webcam",
        "source": "webcam",
    }


def record_label(rec: dict[str, Any]) -> str:
    if rec.get("source") == "webcam":
        return f"{rec['frame_id']} · webcam snapshot, no ground truth"
    truth = (
        f"unknown ({rec['category_key'].split(':', 1)[-1]})"
        if rec["is_unknown"]
        else rec["category_key"]
    )
    return f"{rec['frame_id']} · ground truth: {truth}"


def explain_reason(reason: str) -> str:
    if reason.startswith("persistence_wait"):
        return (
            "Child 1's best box is in the uncertain confidence band, so the orchestrator waits for the part "
            "to be seen in several consecutive frames before trusting it."
        )
    return _STOP_REASONS.get(reason, reason)


def run_demo_frame(
    rec: dict[str, Any],
    *,
    backend: str = "policy",
    work_dir: Path,
    still_frames: int | None = None,
) -> dict[str, Any]:
    """Run one held-out photo through Child 1 -> Child 2 -> Child 3 exactly as eval/replay.py wires them.

    A fresh in-memory DB with the distill catalog and orders is used per run, so runs never affect each other.
    `still_frames` repeats the same frame (a part resting on the bench) up to the persistence requirement.
    """
    from child1_perception.detector import Child1Detector
    from child1_perception.service import Child1Service
    from child2_matching.matcher import Child2Matcher
    from child2_matching.service import Child2Service
    from child3_action.reasoner import Child3Reasoner
    from child3_action.service import Child3Service
    from contracts import make_envelope
    from eval.run_child import CHILD1_MODEL_DIR, CHILD2_MODEL_DIR, DISTILL_CATALOG, DISTILL_RULES
    from mother.service import MotherEscalationService
    from orchestrator.pipeline import SwarmOrchestrator
    from swarm_common.config import load_rules
    from swarm_common.db import SwarmDatabase
    from swarm_common.mqtt_client import InMemorySwarmBus

    rules = load_rules(DISTILL_RULES)
    catalog = json.loads(DISTILL_CATALOG.read_text(encoding="utf-8"))
    frames_needed = int(rules["child1"].get("persistence_frames", 3))
    max_frames = frames_needed if still_frames is None else max(1, still_frames)

    db = SwarmDatabase(":memory:")
    db.upsert_catalog_and_orders(catalog["catalog"], catalog["orders"])
    orders_before = {o["order_id"]: dict(o) for o in db.list_orders()}
    bus = InMemorySwarmBus()
    try:
        Child1Service(bus, Child1Detector(model_dir=CHILD1_MODEL_DIR, crops_dir=work_dir / "crops"))
        Child2Service(bus, Child2Matcher(model_dir=CHILD2_MODEL_DIR))
        reasoner = Child3Reasoner(db, backend=backend, rules=rules)
        if backend == "mlx_lora":
            # Only text generation leaves the process; lookups, routing and validation stay in the reasoner.
            reasoner._mlx_lora_generate = lambda messages: _LORA_WORKER.generate(  # type: ignore[method-assign]
                reasoner.lora_base_model, reasoner.lora_adapter_path, messages
            )
        Child3Service(bus, reasoner)
        MotherEscalationService(bus, db, use_ollama=False)
        orch = SwarmOrchestrator(bus, db, rules=rules)

        c3_requests: list[dict[str, Any]] = []
        bus.subscribe(
            "swarm/c3/request", lambda _t, msg: c3_requests.append(msg["payload"]), role="child3"
        )

        session_id = f"demo-{rec['frame_id']}"
        frames: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for _ in range(max_frames):
            frame_env = make_envelope(
                trace_id=str(uuid.uuid4()),
                producer="camera",
                model_version="camera-demo",
                payload={
                    "frame_id": str(uuid.uuid4()),
                    "camera_id": rules["camera_id"],
                    "session_id": session_id,
                    "frame_ref": str(REPO_ROOT / rec["image_path"]),
                    "width": int(rec["width"]),
                    "height": int(rec["height"]),
                    "motion_score": 1.0,
                    "lighting": rec.get("lighting", "normal"),
                },
                payload_schema="frame_event",
            )
            frames.append(orch.process_frame(frame_env))
            if not str(frames[-1].get("reason", "")).startswith("persistence_wait"):
                break
        total_ms = (time.perf_counter() - t0) * 1000.0

        final = frames[-1]
        trace = next(t for t in db.list_traces() if t["trace_id"] == final["trace_id"])

        def _payload(key: str) -> dict[str, Any] | None:
            raw = trace.get(key)
            return json.loads(raw)["payload"] if raw else None

        orders_after = [
            {"order_id": oid, "before": orders_before[oid], "after": o}
            for oid, o in ((o["order_id"], o) for o in db.list_orders())
            if (o["status"], o["received_qty"])
            != (orders_before[oid]["status"], orders_before[oid]["received_qty"])
        ]
        return {
            "record": rec,
            "backend": backend,
            "frames_used": len(frames),
            "frames_needed": frames_needed,
            "action": final["action"],
            "reason": final.get("reason", ""),
            "c1": _payload("c1_json"),
            "c2": _payload("c2_json"),
            "c3": _payload("c3_json"),
            "c3_request": c3_requests[-1] if c3_requests else None,
            "orders_changed": orders_after,
            "events": db.list_events(),
            "alerts": db.list_alerts(),
            "escalations": db.list_escalations(status="open"),
            "rules": {
                "c1_min_confidence": float(rules["child1"]["min_confidence"]),
                "c1_uncertain_band_max": float(rules["child1"]["uncertain_band_max"]),
                "c2_similarity_threshold": float(rules["child2"]["similarity_threshold"]),
                "c3_request_timeout_s": float(rules["child3"]["request_timeout_s"]),
            },
            "total_ms": round(total_ms, 1),
        }
    finally:
        bus.close()
        db.close()


def detection_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Join Child 1 boxes with the Child 2 match for the same box, with a plain-English verdict."""
    rules = result["rules"]
    matches = {tuple(m["bbox"]): m for m in (result["c2"] or {}).get("matches", [])}
    rows = []
    for idx, det in enumerate((result["c1"] or {}).get("detections", []), start=1):
        conf = float(det["confidence"])
        match = matches.get(tuple(det["bbox"]))
        if conf < rules["c1_min_confidence"]:
            verdict = f"dropped: confidence below {rules['c1_min_confidence']:.2f}"
        elif match is None:
            verdict = "kept, not sent to Child 2 (pipeline stopped earlier)"
        elif (
            match["catalog_id"] == "unknown"
            or float(match["similarity"]) < rules["c2_similarity_threshold"]
        ):
            verdict = "unknown: similarity below threshold"
        else:
            verdict = f"known: {match['catalog_id']}"
        rows.append(
            {
                "box": idx,
                "bbox": [round(v) for v in det["bbox"]],
                "c1_confidence": round(conf, 3),
                "c2_match": match["catalog_id"] if match else "—",
                "c2_similarity": round(float(match["similarity"]), 4) if match else None,
                "verdict": verdict,
                "crop_ref": det.get("crop_ref"),
            }
        )
    return rows


def annotate_image(result: dict[str, Any]) -> Any:
    """Return an RGB array of the photo with each Child 1 box coloured by its outcome."""
    import cv2

    img = cv2.imread(str(REPO_ROOT / result["record"]["image_path"]))
    colours = {
        "known": (40, 160, 40),
        "unknown": (40, 40, 220),
        "dropped": (150, 150, 150),
        "kept,": (200, 140, 30),
    }
    thickness = max(2, round(max(img.shape[:2]) / 300))
    for row in detection_rows(result):
        colour = colours[row["verdict"].split(":")[0].split(" ")[0]]
        x1, y1, x2, y2 = row["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)
        label = f"#{row['box']} {row['c1_confidence']:.2f}"
        cv2.putText(
            img,
            label,
            (x1 + 4, max(y1 + 18, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            colour,
            2,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def lora_available() -> bool:
    from importlib.util import find_spec

    return find_spec("mlx_lm") is not None and (REPO_ROOT / "models" / "child3").exists()


def load_scorecard() -> dict[str, Any]:
    report = json.loads(
        (REPO_ROOT / "eval" / "reports" / "2026-12-17.json").read_text(encoding="utf-8")
    )
    children = {c["child"]: c for c in report["children"]}
    lora_path = REPO_ROOT / "eval" / "reports" / "child3_lora_eval.json"
    lora = json.loads(lora_path.read_text(encoding="utf-8")) if lora_path.exists() else None
    return {
        "child1": children["child1_perception"],
        "child2": children["child2_matching"],
        "child3_lora": lora,
    }


def render_model_demo(st: Any, work_dir: Path) -> None:
    st.subheader("Model Demo: one held-out photo through the trained swarm")
    st.caption(
        "Uses the trained models (Child 1 YOLO26n, Child 2 distilled DINOv2-small) on the 30 held-out Open Images "
        "test photos the models never saw in training, with the same rules and catalog as eval/replay.py. "
        "Each run starts from a fresh in-memory database."
    )

    source = st.radio(
        "Input", ["Held-out test photo", "Webcam snapshot"], horizontal=True, key="demo_source"
    )
    if source == "Webcam snapshot":
        st.caption(
            "The browser asks for camera permission. The models were trained on 102 Open Images photos, not on "
            "webcam images, so expect more unknowns and wrong boxes than on the test photos. There is no ground "
            "truth for a snapshot."
        )
        snap = st.camera_input("Hold a part in front of the camera and take a snapshot", key="demo_cam")
        if snap is None:
            return
        snap_bytes = snap.getvalue()
        digest = hash(snap_bytes)
        if st.session_state.get("demo_cam_digest") != digest:
            st.session_state["demo_cam_digest"] = digest
            st.session_state["demo_cam_rec"] = webcam_record(snap_bytes, work_dir)
        rec = st.session_state["demo_cam_rec"]
    else:
        records = load_demo_records()
        idx = st.selectbox(
            "Held-out test photo",
            range(len(records)),
            index=next((i for i, r in enumerate(records) if r["frame_id"] == DEFAULT_FRAME_ID), 0),
            format_func=lambda i: record_label(records[i]),
            key="demo_idx",
        )
        rec = records[idx]

    has_lora = lora_available()
    options = ["policy", "mlx_lora", "compare"] if has_lora else ["policy"]
    labels = {**CHILD3_BACKENDS, "compare": "Compare both"}
    mode = st.radio(
        "Child 3 backend", options, format_func=labels.get, horizontal=True, key="demo_backend"
    )
    if not has_lora:
        st.caption(
            "LoRA backend needs mlx-lm on Apple Silicon; only the policy backend is available here."
        )
    still = st.checkbox(
        "Part rests on the bench (repeat the frame until the persistence rule is satisfied)",
        value=True,
        key="demo_still",
    )

    if st.button("Run through swarm", type="primary", key="demo_run"):
        backends = ["policy", "mlx_lora"] if mode == "compare" else [mode]
        with st.spinner("Running Child 1 → Child 2 → Child 3 …"):
            st.session_state["demo_results"] = [
                run_demo_frame(rec, backend=b, work_dir=work_dir, still_frames=None if still else 1)
                for b in backends
            ]
            st.session_state["demo_results_for"] = rec["frame_id"]

    results = st.session_state.get("demo_results")
    if results and st.session_state.get("demo_results_for") == rec["frame_id"]:
        _render_result(st, results)
    else:
        st.image(str(REPO_ROOT / rec["image_path"]), caption=record_label(rec), width=520)

    with st.expander("Model scorecard (held-out evaluation)"):
        _render_scorecard(st)


def _render_result(st: Any, results: list[dict[str, Any]]) -> None:
    first = results[0]
    rec, rules = first["record"], first["rules"]

    cols = st.columns(len(results) + 2)
    if rec.get("source") == "webcam":
        truth = "not labelled (webcam)"
    else:
        truth = "unknown" if rec["is_unknown"] else rec["gt_catalog_id"]
    cols[0].metric("Ground truth", truth)
    cols[1].metric(
        "Frames used",
        f"{first['frames_used']} of {first['frames_needed']}",
        help="Detections in the uncertain confidence band must persist for this many frames.",
    )
    for col, res in zip(cols[2:], results, strict=True):
        col.metric(
            f"Final action · {CHILD3_BACKENDS[res['backend']]}",
            res["action"].upper(),
            f"{res['total_ms']} ms",
        )

    if first["c3"] is None:
        st.info(
            f"Pipeline stopped before Child 3 (`{first['reason']}`): {explain_reason(first['reason'])}"
        )

    st.markdown("#### 1. Child 1, perception (YOLO26n): where are the parts?")
    left, right = st.columns([3, 2])
    left.image(
        annotate_image(first),
        caption="green = known part · red = unknown · grey = dropped (low confidence)",
    )
    rows = detection_rows(first)
    right.dataframe(
        [
            {k: r[k] for k in ("box", "verdict", "c1_confidence", "c2_match", "c2_similarity", "bbox")}
            for r in rows
        ]
        or [{"result": "no boxes"}],
        hide_index=True,
        use_container_width=True,
    )
    right.caption(
        f"Boxes below {rules['c1_min_confidence']:.2f} are dropped; up to {rules['c1_uncertain_band_max']:.2f} "
        f"counts as uncertain. Child 1 latency: {(first['c1'] or {}).get('latency_ms', '—')} ms."
    )

    if first["c2"] is not None:
        st.markdown("#### 2. Child 2, matching (DINOv2-small + FAISS): which catalog part is it?")
        st.caption(
            f"A crop counts as a known part only if its similarity is at least "
            f"{rules['c2_similarity_threshold']}; otherwise it is unknown and escalated. "
            f"Child 2 latency: {first['c2']['latency_ms']} ms."
        )
        crop_rows = [r for r in rows if r["c2_similarity"] is not None]
        crop_cols = st.columns(max(1, min(4, len(crop_rows))))
        for col, row in zip(crop_cols, crop_rows, strict=False):
            if row["crop_ref"] and Path(row["crop_ref"]).exists():
                col.image(row["crop_ref"], width=150)
            col.markdown(
                f"**Box #{row['box']}** → `{row['c2_match']}`  \nsimilarity {row['c2_similarity']}  \n{row['verdict']}"
            )

    if first["c3_request"] is not None:
        st.markdown("#### 3. Child 3, decision: what should happen?")
        st.caption(
            "Child 3 receives only the matches (below-threshold ones already turned into unknown), looks up the "
            "catalog and open orders read-only, and proposes one action using allow-listed tools."
        )
        st.json(first["c3_request"], expanded=False)
        dec_cols = st.columns(len(results))
        for col, res in zip(dec_cols, results, strict=True):
            col.markdown(f"**{CHILD3_BACKENDS[res['backend']]}**")
            if res["c3"] is not None:
                col.json(res["c3"]["decision"])
                col.caption(f"Child 3 latency: {res['c3']['latency_ms']} ms")
            else:
                col.write(f"No Child 3 result (`{res['reason']}`)")
        if any(r["backend"] == "mlx_lora" for r in results):
            st.warning(
                "The LoRA model was trained on the synthetic bench catalog, where matches below 0.90 similarity "
                f"escalate. This pipeline's threshold is {rules['c2_similarity_threshold']} and the model never sees "
                "it in its prompt, so here it often escalates matches the policy logs (on these 30 photos it agrees "
                "with the policy on 8 of the 18 that reach Child 3; every disagreement is an escalation, never a wrong "
                "log). It also takes ~3 s per decision: this demo calls Child 3 synchronously, but a real MQTT "
                f"deployment allows {rules['c3_request_timeout_s']} s, so it would time out and escalate there."
            )

    st.markdown("#### 4. Result: what changed in the database?")
    for res in results:
        st.markdown(
            f"**{CHILD3_BACKENDS[res['backend']]}** → `{res['action']}`"
            + (f" ({res['reason']})" if res["reason"] else "")
        )
        changed = [
            {
                "order": o["order_id"],
                "status": f"{o['before']['status']} → {o['after']['status']}",
                "received": f"{o['before']['received_qty']} → {o['after']['received_qty']}",
            }
            for o in res["orders_changed"]
        ]
        c_orders, c_events, c_alerts, c_esc = st.columns(4)
        c_orders.caption("Orders updated")
        c_orders.dataframe(changed or [{"orders": "none"}], hide_index=True)
        c_events.caption("Events logged")
        c_events.dataframe(
            [{k: e[k] for k in ("item_id", "event_type", "note") if k in e} for e in res["events"]]
            or [{"events": "none"}],
            hide_index=True,
        )
        c_alerts.caption("Alerts")
        c_alerts.dataframe(
            [{k: a[k] for k in ("level", "message") if k in a} for a in res["alerts"]]
            or [{"alerts": "none"}],
            hide_index=True,
        )
        c_esc.caption("Sent to human review")
        c_esc.dataframe(
            [{k: e[k] for k in ("stage", "reason") if k in e} for e in res["escalations"]]
            or [{"escalations": "none"}],
            hide_index=True,
        )


def _render_scorecard(st: Any) -> None:
    card = load_scorecard()
    c1, c2, lora = card["child1"], card["child2"], card["child3_lora"]
    a, b, c = st.columns(3)
    a.markdown("**Child 1 (YOLO26n)**")
    a.metric("mAP@0.5 vs Open Images boxes", c1["mAP50_oi_ref"])
    a.metric("CPU latency p50", f"{c1['p50_ms']} ms")
    b.markdown("**Child 2 (DINOv2-small student)**")
    b.metric("Raw known top-1", c2["raw_known_top1_acc"])
    b.metric(
        "Unknown rejection (FPR)",
        f"{c2['unknown_reject_acc']} ({c2['unknown_false_positive_rate']})",
    )
    c.markdown("**Child 3**")
    c.metric("Policy: valid JSON / whitelist", "100% / 100%")
    if lora:
        c.metric(
            "LoRA action accuracy (model / deployed)",
            f"{lora['model_only']['action_accuracy']:.2%} / {lora['as_deployed']['action_accuracy']:.0%}",
        )
    st.caption(
        "Child 1/2: 30 held-out Open Images photos (eval/reports/2026-12-17.json). Child 3 LoRA: 464 held-out "
        "synthetic cases (eval/reports/child3_lora_eval.json)."
    )
