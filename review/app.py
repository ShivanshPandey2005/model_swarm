"""Streamlit escalation review dashboard closing the Rule 5 feedback loop."""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from swarm_common.config import REPO_ROOT
from swarm_common.db import SwarmDatabase

NAV_OPTIONS = [
    "Escalation Review",
    "Resolved & Trace Inspector",
    "Events, Alerts & Orders",
    "Live Swarm Runner",
    "Model Demo",
]


def _feedback_dir() -> Path:
    raw = os.environ.get("SWARM_FEEDBACK_DIR")
    return Path(raw) if raw else (REPO_ROOT / "data" / "feedback")


def _safe_json_loads(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return raw


def save_feedback_example(
    *,
    escalation: dict,
    catalog_id: str,
    expected_action: str,
    notes: str = "",
    feedback_dir: Path | None = None,
) -> Path:
    """Persist a resolved escalation into data/feedback/ for fortnightly retraining."""
    target_dir = feedback_dir or _feedback_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    trace_id = escalation["trace_id"]
    crops = json.loads(escalation["crop_refs_json"])
    copied_crops: list[str] = []

    for idx, src_str in enumerate(crops):
        src = Path(src_str)
        if not src.is_absolute():
            rel_candidate = REPO_ROOT / src
            if rel_candidate.exists():
                src = rel_candidate
        if src.exists():
            dest = target_dir / f"{trace_id}_crop{idx}{src.suffix or '.jpg'}"
            shutil.copy2(src, dest)
            copied_crops.append(str(dest.relative_to(REPO_ROOT)) if dest.is_relative_to(REPO_ROOT) else str(dest))

    record = {
        "trace_id": trace_id,
        "stage": escalation["stage"],
        "reason": escalation["reason"],
        "resolved_catalog_id": catalog_id,
        "expected_action": expected_action,
        "notes": notes,
        "crops": copied_crops,
        "resolved_at": datetime.now(UTC).isoformat(),
    }
    out_file = target_dir / f"{trace_id}.json"
    out_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return out_file


def run_sample_frame_through_swarm(image_path: Path, session_id: str = "localhost-demo") -> dict:
    """Run one frame end-to-end through Camera -> Children 1-3 -> Orchestrator into runtime DB."""
    from camera.capture import CameraService
    from child1_perception.detector import Child1Detector
    from child1_perception.service import Child1Service
    from child2_matching.matcher import Child2Matcher
    from child2_matching.service import Child2Service
    from child3_action.reasoner import Child3Reasoner
    from child3_action.service import Child3Service
    from mother.service import MotherEscalationService
    from orchestrator.pipeline import SwarmOrchestrator
    from swarm_common.config import load_rules
    from swarm_common.mqtt_client import InMemorySwarmBus

    db = SwarmDatabase()
    bus = InMemorySwarmBus()
    rules = load_rules()
    Child1Service(bus, Child1Detector())
    Child2Service(bus, Child2Matcher())
    Child3Service(bus, Child3Reasoner(db, backend="policy"))
    MotherEscalationService(bus, db, use_ollama=False)
    SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, rules=rules)
    try:
        cam.publish_image_path(image_path, session_id=session_id)
        traces = db.list_traces()
        return traces[0] if traces else {}
    finally:
        bus.close()
        db.close()


def render_dashboard(
    *,
    db: SwarmDatabase | None = None,
    feedback_dir: Path | None = None,
) -> None:
    import streamlit as st

    st.set_page_config(page_title="Model Swarm Escalation Review", layout="wide")
    st.title("Smart Camera Swarm — Localhost Dashboard")

    own_db = db is None
    active_db = db or SwarmDatabase()
    fb_dir = feedback_dir or _feedback_dir()

    try:
        open_rows = active_db.list_escalations(status="open")
        resolved_rows = active_db.list_escalations(status="resolved")
        events = active_db.list_events()
        alerts = active_db.list_alerts()
        traces = active_db.list_traces()
        orders = active_db.list_orders()
        catalog_ids = [
            c["catalog_id"]
            for c in json.loads((REPO_ROOT / "data" / "catalog" / "parts_catalog.json").read_text(encoding="utf-8"))
        ]
        catalog_choices = [*catalog_ids, "unknown"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Open Escalations", len(open_rows))
        c2.metric("Resolved Escalations", len(resolved_rows))
        c3.metric("Logged Events", len(events))
        c4.metric("Alerts", len(alerts))
        c5.metric("Total Traces", len(traces))

        st.session_state.setdefault("active_view", NAV_OPTIONS[0])
        if st.session_state["active_view"] not in NAV_OPTIONS:
            st.session_state["active_view"] = NAV_OPTIONS[0]

        active_view = st.radio(
            "Dashboard Section",
            NAV_OPTIONS,
            key="active_view",
            horizontal=True,
        )

        if active_view == "Escalation Review":
            if not open_rows:
                st.success("No open escalations waiting for review.")
            for row in open_rows:
                esc_id = row["escalation_id"]
                with st.expander(
                    f"Escalation #{esc_id} | stage={row['stage']} | trace={row['trace_id']}",
                    expanded=True,
                ):
                    st.write("**Reason:**", row["reason"])
                    if row.get("mother_description"):
                        st.info(f"Mother description: {row['mother_description']}")

                    crop_refs = _safe_json_loads(row.get("crop_refs_json")) or []
                    for c_ref in crop_refs:
                        c_path = Path(c_ref)
                        if not c_path.is_absolute():
                            c_path = REPO_ROOT / c_path
                        if c_path.exists():
                            st.image(str(c_path), caption=c_path.name, width=220)

                    st.json(_safe_json_loads(row.get("trace_json")) or {})
                    sel_cat = st.selectbox("Confirmed catalog ID", catalog_choices, key=f"cat_{esc_id}")
                    sel_act = st.selectbox("Correct action", ["log", "alert", "escalate", "ignore"], key=f"act_{esc_id}")
                    notes = st.text_input("Reviewer note", key=f"note_{esc_id}")
                    if st.button("Resolve & Save to data/feedback/", key=f"btn_{esc_id}"):
                        save_feedback_example(
                            escalation=row,
                            catalog_id=sel_cat,
                            expected_action=sel_act,
                            notes=notes,
                            feedback_dir=fb_dir,
                        )
                        active_db.resolve_escalation(
                            esc_id,
                            catalog_id=sel_cat,
                            action=sel_act,
                            mother_description=None,
                        )
                        st.rerun()

        elif active_view == "Resolved & Trace Inspector":
            st.subheader("Resolved Escalations")
            if not resolved_rows:
                st.info("No resolved escalations recorded yet.")
            for row in resolved_rows:
                esc_id = row["escalation_id"]
                with st.expander(
                    f"Resolved #{esc_id} | catalog={row.get('resolved_catalog_id')} | "
                    f"action={row.get('resolved_action')} | trace={row['trace_id']}",
                    expanded=len(resolved_rows) <= 3,
                ):
                    st.write("**Reason:**", row["reason"])
                    st.write("**Stage:**", row["stage"], "| **Resolved at:**", row.get("resolved_at"))
                    if row.get("mother_description"):
                        st.info(f"Mother description: {row['mother_description']}")

                    fb_file = fb_dir / f"{row['trace_id']}.json"
                    if fb_file.exists():
                        st.caption(f"Saved feedback: {fb_file.name}")
                        st.json(_safe_json_loads(fb_file.read_text(encoding="utf-8")))

                    crop_refs = _safe_json_loads(row.get("crop_refs_json")) or []
                    for c_ref in crop_refs:
                        c_path = Path(c_ref)
                        if not c_path.is_absolute():
                            c_path = REPO_ROOT / c_path
                        if c_path.exists():
                            st.image(str(c_path), caption=c_path.name, width=200)

                    st.caption("Escalation trace snapshot")
                    st.json(_safe_json_loads(row.get("trace_json")) or {})

            st.subheader("Trace JSON Inspector")
            if not traces:
                st.info("No traces recorded yet.")
            else:
                trace_ids = [t["trace_id"] for t in traces]
                trace_labels = {
                    t["trace_id"]: f"{t['trace_id']} | session={t['session_id']} | action={t['final_action']}"
                    for t in traces
                }
                if (
                    "inspected_trace_id" not in st.session_state
                    or st.session_state["inspected_trace_id"] not in trace_ids
                ):
                    st.session_state["inspected_trace_id"] = trace_ids[0]

                selected_tid = st.selectbox(
                    "Inspect trace",
                    trace_ids,
                    key="inspected_trace_id",
                    format_func=lambda tid: trace_labels[tid],
                )
                trace_row = next(t for t in traces if t["trace_id"] == selected_tid)
                t_c1, t_c2, t_c3, t_c4 = st.columns(4)
                t_c1.metric("Session", str(trace_row["session_id"]))
                t_c2.metric("Final Action", str(trace_row["final_action"]))
                t_c3.metric("Latency (ms)", str(trace_row["latency_ms"]))
                t_c4.metric("Shadow Mode", str(bool(trace_row.get("shadow_mode", 0))))

                corr_esc = active_db.get_escalation_by_trace(selected_tid)
                if corr_esc is not None:
                    st.write(
                        f"**Linked Escalation #{corr_esc['escalation_id']}** "
                        f"(status={corr_esc['status']}, stage={corr_esc['stage']}): {corr_esc['reason']}"
                    )

                full_trace_doc = {
                    "trace_id": trace_row["trace_id"],
                    "frame_ts": trace_row["frame_ts"],
                    "session_id": trace_row["session_id"],
                    "final_action": trace_row["final_action"],
                    "latency_ms": trace_row["latency_ms"],
                    "shadow_mode": bool(trace_row.get("shadow_mode", 0)),
                    "created_at": trace_row.get("created_at"),
                    "c1": _safe_json_loads(trace_row.get("c1_json")),
                    "c2": _safe_json_loads(trace_row.get("c2_json")),
                    "c3": _safe_json_loads(trace_row.get("c3_json")),
                }
                st.json(full_trace_doc)

        elif active_view == "Events, Alerts & Orders":
            st.subheader("Purchase Orders")
            st.dataframe(orders or [{"status": "empty"}], width="stretch")
            st.subheader("Logged Events")
            st.dataframe(events or [{"status": "empty"}], width="stretch")
            st.subheader("Alerts")
            st.dataframe(alerts or [{"status": "empty"}], width="stretch")
            st.subheader("Recent Traces")
            compact_traces = [
                {
                    "trace_id": t["trace_id"],
                    "session_id": t["session_id"],
                    "final_action": t["final_action"],
                    "latency_ms": t["latency_ms"],
                    "created_at": t["created_at"],
                }
                for t in traces[:25]
            ]
            st.dataframe(compact_traces or [{"status": "empty"}], width="stretch")

        elif active_view == "Live Swarm Runner":
            st.subheader("Run a Test Frame Through the Swarm")
            st.caption(
                "Uses the unit-test fixture models on synthetic bench frames. "
                "For the trained models on real held-out photos, open the Model Demo tab."
            )
            test_split = REPO_ROOT / "data" / "splits" / "test.json"
            if test_split.exists():
                samples = json.loads(test_split.read_text(encoding="utf-8"))
                labels = [
                    (
                        f"{rec['frame_id']} | "
                        f"{', '.join(a['catalog_id'] for a in rec['annotations']) or 'empty'} | "
                        f"expected={rec['expected_action']}"
                    )
                    for rec in samples
                ]
                choice = st.selectbox(
                    "Select test frame",
                    range(len(samples)),
                    key="live_sample_idx",
                    format_func=lambda idx: labels[idx],
                )
                selected = samples[choice]
                img_path = REPO_ROOT / selected["image_path"]
                if img_path.exists():
                    st.image(str(img_path), caption=selected["frame_id"], width=420)
                if st.button("Run Frame Through Swarm", key="btn_run_live"):
                    trace = run_sample_frame_through_swarm(
                        img_path,
                        session_id=f"live-{datetime.now(UTC).strftime('%H%M%S')}",
                    )
                    st.session_state["last_live_trace"] = trace
                last_trace = st.session_state.get("last_live_trace")
                if last_trace:
                    st.success(
                        f"Completed trace {last_trace.get('trace_id')} -> action={last_trace.get('final_action')}"
                    )
                    st.json(last_trace)
            else:
                st.info("No test split found at data/splits/test.json.")

        elif active_view == "Model Demo":
            from review.model_demo import render_model_demo

            render_model_demo(st, work_dir=REPO_ROOT / "runtime" / "model_demo")
    finally:
        if own_db:
            active_db.close()


if __name__ == "__main__":  # pragma: no cover
    render_dashboard()
